// Pictures made on this Mac: metalmoe_image --json (FLUX.2 [klein] 4B), what is asked of it and what it answers.
import AppKit
import SwiftUI

/// What to draw.
nonisolated struct Drawing: Equatable, Sendable {
    enum Shape: String, CaseIterable, Sendable {
        case square = "Square", landscape = "Landscape 4:3", portrait = "Portrait 3:4", wide = "Wide 16:9", tall = "Tall 9:16"
        var ratio: Double { switch self { case .square: 1; case .landscape: 4.0 / 3; case .portrait: 3.0 / 4; case .wide: 16.0 / 9; case .tall: 9.0 / 16 } }
    }
    enum Size: String, CaseIterable, Sendable {
        case small = "Small", standard = "Standard", large = "Large"
        var pixels: Double { switch self { case .small: 512 * 512; case .standard: 1024 * 1024; case .large: 1.9 * 1024 * 1024 } }   // the model stops at 2 megapixels
    }
    enum Style: String, CaseIterable, Sendable {
        case none = "Any", photo = "Photograph", water = "Watercolor", oil = "Oil Painting", ink = "Ink Drawing", three = "3D Render", flat = "Flat Illustration", pixel = "Pixel Art"
        var words: String { switch self { case .none: ""; case .photo: ", photograph, natural light"; case .water: ", watercolor painting on paper"; case .oil: ", oil painting, visible brush strokes"; case .ink: ", black ink line drawing"
            case .three: ", 3D render, soft studio light"; case .flat: ", flat vector illustration, simple shapes"; case .pixel: ", pixel art" } }
    }
    var prompt = "", style = Style.none, shape = Shape.square, size = Size.standard
    var count = 1
    var seed: Int?              // nil: another one each time
    var images: [URL] = []      // the first is changed, the others are looked at
    var mask: URL?
    var sameShape = false       // the first picture's own proportions
    var text: String { prompt.trimmingCharacters(in: .whitespacesAndNewlines) + style.words }
    var side: (w: Int, h: Int) {
        func snap(_ v: Double) -> Int { max(64, Int(v / 16) * 16) }
        return (snap((size.pixels * shape.ratio).squareRoot()), snap((size.pixels / shape.ratio).squareRoot()))
    }
    func request(seed: Int, out: URL) -> JSON {
        var j: JSON = ["op": "draw", "prompt": text, "seed": seed, "out": out.path]
        if !images.isEmpty { j["images"] = images.prefix(4).map(\.path) }
        if let mask { j["mask"] = mask.path }
        if !sameShape { j["width"] = side.w; j["height"] = side.h }
        return j
    }
}

/// Keeps the model loaded between pictures and lets it go after a while: it takes the memory that the engine needs.
@Observable final class Painter {
    var draft = Drawing()                 // on the Pictures page
    private(set) var working = false
    private(set) var stopping = false
    private(set) var stage = ""
    private(set) var fraction = 0.0
    private(set) var made: [URL] = []     // by the last request
    private(set) var pid: pid_t = 0
    private(set) var seconds = 0.0        // of the last picture
    var problem: String?
    static let idle = 180.0
    private var process: Process?
    private(set) var launched: [String] = []
    private var input: FileHandle?
    private var lines = Lines()
    private var errors = ""
    private var waiting: [JSON] = []
    private var total = 1
    private var ready = false
    private var after: (URL) -> Void = { _ in }
    private var rest: Task<Void, Never>?
    private var run = 0

    /// `outs`: a file for each picture; `then`: after each
    func draw(_ d: Drawing, to outs: [URL], program: String = Paths.build("metalmoe_image"), arguments: [String] = ["--json"], then: @escaping (URL) -> Void) {
        guard !working, !outs.isEmpty else { return }
        rest?.cancel(); problem = nil; made = []; after = then; total = outs.count
        let first = d.seed ?? Int.random(in: 1...999_999_999)
        waiting = outs.enumerated().map { d.request(seed: first + $0, out: $1) }
        working = true; stopping = false; fraction = 0; stage = "Opening the picture model"
        if process == nil { launch(program, arguments) } else if ready { next() }
    }
    func stop() { guard working, !stopping else { return }; waiting = []; stopping = true; stage = "Stopping"; if ready { send(["op": "stop"]) } else { finish(nil) } }
    /// ends the process and waits for its memory
    func unload() async {
        rest?.cancel(); guard let p = process else { return }
        waiting = []; send(["op": "quit"]); try? input?.close(); input = nil
        for i in 0..<100 where p.isRunning { if i == 50 { p.terminate() }; try? await Task.sleep(for: .milliseconds(100)) }
        ended(p.isRunning ? "The picture model does not stop." : nil)
    }

    private func launch(_ program: String, _ arguments: [String]) {
        let p = Process(), i = Pipe(), o = Pipe(), e = Pipe()
        p.executableURL = URL(fileURLWithPath: program); p.arguments = arguments; p.environment = cleanEnvironment()
        p.standardInput = i; p.standardOutput = o; p.standardError = e
        _ = fcntl(i.fileHandleForWriting.fileDescriptor, F_SETNOSIGPIPE, 1)
        launched = arguments
        run += 1; let now = run; lines = Lines(); errors = ""; ready = false
        o.fileHandleForReading.readabilityHandler = { h in
            let d = h.availableData; if d.isEmpty { h.readabilityHandler = nil }
            DispatchQueue.main.async { if self.run == now { if d.isEmpty { self.ended(self.errors.isEmpty ? "The picture model has ended." : self.errors) } else { self.lines.add(d).forEach(self.event) } } }
        }
        e.fileHandleForReading.readabilityHandler = { h in
            let d = h.availableData; if d.isEmpty { h.readabilityHandler = nil; return }
            DispatchQueue.main.async { if self.run == now { self.errors = String((self.errors + String(decoding: d, as: UTF8.self)).suffix(1000)) } }
        }
        do { try p.run(); process = p; input = i.fileHandleForWriting; pid = p.processIdentifier } catch { ended(error.localizedDescription) }
    }
    func event(_ j: JSON) {
        switch j["ev"] as? String {
        case "ready": ready = true; if working { next() }
        case "stage" where !stopping:
            let i = j["i"] as? Int ?? 0, n = max(1, j["n"] as? Int ?? 1), one: Double
            switch j["name"] as? String {
            case "text": stage = "Reading the description"; one = 0.02
            case "read": stage = "Looking at the pictures"; one = 0.06
            case "load": stage = "Loading the model"; one = 0.1
            case "step": stage = "Drawing, step \(i + 1) of \(n)"; one = 0.15 + 0.75 * Double(i) / Double(n)
            default: stage = "Finishing"; one = 0.92
            }
            fraction = (Double(total - waiting.count - 1) + one) / Double(total)
            if total > 1 { stage = "Picture \(total - waiting.count) of \(total): " + stage.prefix(1).lowercased() + stage.dropFirst() }
        case "done":
            seconds = j["seconds"] as? Double ?? 0
            if let o = j["out"] as? String { let u = URL(fileURLWithPath: o); made.append(u); after(u) }
            if waiting.isEmpty { finish(nil) } else { next() }
        case "error": let t = j["text"] as? String ?? "The picture could not be drawn."; if ready { waiting = []; finish(stopping || t == "stopped" ? nil : t) } else { errors = t }
        default: break
        }
    }
    private func next() { guard !waiting.isEmpty else { finish(nil); return }; let j = waiting.removeFirst(); send(j) }
    private func finish(_ p: String?) {
        working = false; stopping = false; fraction = 0; stage = ""; if let p { problem = p }
        rest?.cancel(); rest = Task { try? await Task.sleep(for: .seconds(Painter.idle)); if !Task.isCancelled, !working { await unload() } }
    }
    private func ended(_ p: String?) {
        run += 1; process = nil; input = nil; pid = 0; ready = false; waiting = []
        if working { finish(stopping ? nil : p) }
        rest?.cancel()
    }
    private func send(_ op: JSON) { if let d = try? JSONSerialization.data(withJSONObject: op) { try? input?.write(contentsOf: d + Data([10])) } }   // short lines, read at once by a thread of its own
}

/// What is painted over a picture to say where it may change; places and widths as parts of the picture's sides.
nonisolated struct Stroke: Equatable, Sendable {
    var points: [CGPoint], width: Double, erase = false     // width: of the long side
    static func path(_ s: Stroke, _ z: CGSize) -> CGPath {
        let p = CGMutablePath(), q = s.points.map { CGPoint(x: $0.x * z.width, y: $0.y * z.height) }
        guard let a = q.first else { return p }
        p.move(to: a); for b in q.dropFirst() { p.addLine(to: b) }; if q.count == 1 { p.addLine(to: CGPoint(x: a.x + 0.01, y: a.y)) }
        return p
    }
    /// white where it was painted; nil when nothing is
    static func mask(_ all: [Stroke], width w: Int, height h: Int) -> CIImage? {
        guard all.contains(where: { !$0.erase }), let c = CGContext(data: nil, width: w, height: h, bitsPerComponent: 8, bytesPerRow: 0, space: CGColorSpaceCreateDeviceGray(), bitmapInfo: CGImageAlphaInfo.none.rawValue) else { return nil }
        c.translateBy(x: 0, y: CGFloat(h)); c.scaleBy(x: 1, y: -1); c.setLineCap(.round); c.setLineJoin(.round)
        for s in all { c.addPath(path(s, CGSize(width: w, height: h))); c.setLineWidth(s.width * Double(max(w, h))); c.setStrokeColor(gray: s.erase ? 0 : 1, alpha: 1); c.strokePath() }
        return c.makeImage().map { CIImage(cgImage: $0) }
    }
}
struct BrushLayer: View {
    @Binding var strokes: [Stroke]
    let width: Double, erase: Bool
    @State private var down = false
    var body: some View {
        GeometryReader { g in
            Canvas { c, z in
                for s in strokes { c.blendMode = s.erase ? .destinationOut : .normal; c.stroke(Path(Stroke.path(s, z)), with: .color(.pink), style: StrokeStyle(lineWidth: s.width * max(z.width, z.height), lineCap: .round, lineJoin: .round)) }
            }.opacity(0.5).contentShape(.rect)
            .gesture(DragGesture(minimumDistance: 0).onChanged { v in
                let p = CGPoint(x: v.location.x / g.size.width, y: v.location.y / g.size.height)
                if down { strokes[strokes.count - 1].points.append(p) } else { down = true; strokes.append(Stroke(points: [p], width: width, erase: erase)) }
            }.onEnded { _ in down = false })
        }.accessibilityLabel("Paint where the picture may change")
    }
}

/// While it draws: how far it is, and a way out. Otherwise what went wrong.
struct PainterStatus: View {
    @Environment(Store.self) private var store
    var body: some View {
        let p = store.painter
        if p.working {
            HStack(spacing: 12) { VStack(alignment: .leading, spacing: 4) { Text(p.stage).font(.callout).monospacedDigit(); ProgressView(value: p.fraction) }; Button("Stop") { p.stop() }.disabled(p.stopping) }
        } else if let t = p.problem { Label(t, systemImage: "exclamationmark.triangle.fill").foregroundStyle(.red).font(.callout).textSelection(.enabled) }
    }
}
/// The three files of the picture model, when they are missing.
struct PainterFiles: View {
    @Environment(Store.self) private var store
    var body: some View {
        let lib = store.library, need = lib.missing(pictureModel), d = need.compactMap { lib.downloads[$0.local] }.filter(\.active)
        HStack(spacing: 12) {
            Image(systemName: "arrow.down.circle.fill").font(.title2).foregroundStyle(.purple)
            VStack(alignment: .leading, spacing: 3) {
                Text("\(pictureModel.name) draws and changes pictures on this Mac.").font(.callout)
                if d.isEmpty { Text("\(gb(need.map(\.bytes).reduce(0, +))) to download, once.").font(.caption).foregroundStyle(.secondary) }
                else { ProgressView(value: Double(d.map(\.done).reduce(0, +)), total: Double(max(1, d.map(\.total).reduce(0, +)))) }
            }
            Spacer()
            if d.isEmpty { Button("Download") { need.forEach(lib.download) } } else { Button("Show") { store.page = .models } }
        }
    }
}
