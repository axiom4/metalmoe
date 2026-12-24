// The pictures page: creation from a description, the gallery, the photo editor and its changes by description.
import ImagePlayground
import SwiftUI
import UniformTypeIdentifiers

struct PicturesPage: View {
    @Environment(Store.self) private var store
    @Environment(\.supportsImagePlayground) private var canCreate
    @State private var playing = false     // Image Playground
    @State private var trashing: URL?
    var body: some View {
        if let u = store.picture { PhotoEditor(url: u).id(u) } else { gallery }
    }
    var gallery: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 22) {
                create
                HStack { Text("Pictures").font(.title3.bold()); Text("\(store.shelf.pictures.count)").foregroundStyle(.secondary); Spacer(); Button("Add Photos…", systemImage: "plus") { pickFiles("Add", many: true).forEach { store.shelf.add(picture: $0) } } }
                if store.shelf.pictures.isEmpty { ContentUnavailableView("No Pictures Yet", systemImage: "photo.on.rectangle.angled", description: Text("Create one, or drop your photos here.")).frame(minHeight: 260) }
                LazyVGrid(columns: [GridItem(.adaptive(minimum: 170), spacing: 14)], spacing: 14) { ForEach(store.shelf.pictures) { p in tile(p) } }
            }.padding(24).frame(maxWidth: 1100).frame(maxWidth: .infinity)
        }
        .dropDestination(for: URL.self) { u, _ in u.filter(\.isFileURL).forEach { store.shelf.add(picture: $0) }; return true }
        .navigationTitle("Pictures").onAppear { store.shelf.refresh() }
        .imagePlaygroundSheet(isPresented: $playing, concept: store.painter.draft.prompt, onCompletion: { u in store.picture = store.shelf.add(picture: u, name: store.painter.draft.prompt) })
        .confirmationDialog("Move this picture to the Trash?", isPresented: Binding { trashing != nil } set: { if !$0 { trashing = nil } }, presenting: trashing) { u in Button("Move to Trash", role: .destructive) { store.shelf.trash(u) } }
    }
    var create: some View {
        @Bindable var painter = store.painter
        let d = painter.draft, ok = store.library.ready(pictureModel)
        return VStack(alignment: .leading, spacing: 12) {
            Text("Create a picture").font(.title2.bold())
            HStack {
                TextField("Description", text: $painter.draft.prompt, prompt: Text("A lighthouse on a cliff at sunset, waves breaking"), axis: .vertical).textFieldStyle(.plain).font(.title3).lineLimit(1...6).onSubmit(draw)
                Button("Create", systemImage: "sparkles", action: draw).buttonStyle(.borderedProminent).controlSize(.large).disabled(!ok || painter.working || d.prompt.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
            }.padding(14).background(.background, in: .rect(cornerRadius: 14)).overlay { RoundedRectangle(cornerRadius: 14).strokeBorder(.quaternary) }
            if ok {
                ViewThatFits(in: .horizontal) { HStack(spacing: 14) { choices }; VStack(alignment: .leading) { choices } }
                References(images: $painter.draft.images, most: 4, note: "The description can name them: \u{201C}the cat of picture 1 in the garden of picture 2\u{201D}.")
                PainterStatus()
                if !painter.working, !painter.made.isEmpty { Text("\(painter.made.count == 1 ? "Made" : "The last one made") in \(painter.seconds, specifier: "%.0f") seconds").font(.caption).foregroundStyle(.secondary) }
            } else { PainterFiles() }
            if canCreate { Button("Use Apple's Image Playground Instead…") { playing = true }.buttonStyle(.link).font(.callout) }
        }.padding(20).background(Look.wash(.purple), in: .rect(cornerRadius: 20))
    }
    @ViewBuilder var choices: some View {
        @Bindable var painter = store.painter
        Picker("Style", selection: $painter.draft.style) { ForEach(Drawing.Style.allCases, id: \.self) { Text($0.rawValue) } }.fixedSize()
        Picker("Shape", selection: $painter.draft.shape) { ForEach(Drawing.Shape.allCases, id: \.self) { Text($0.rawValue) } }.fixedSize()
        Picker("Size", selection: $painter.draft.size) { ForEach(Drawing.Size.allCases, id: \.self) { Text($0.rawValue) } }.fixedSize().help("\(painter.draft.side.w) × \(painter.draft.side.h) pixels")
        Picker("Pictures", selection: $painter.draft.count) { ForEach(1...4, id: \.self) { Text("\($0)").tag($0) } }.fixedSize()
        HStack(spacing: 4) { Text("Seed"); TextField("Seed", value: $painter.draft.seed, format: .number.grouping(.never), prompt: Text("Random")).labelsHidden().frame(width: 90) }.help("The same description, size and seed make the same picture")
    }
    func draw() {
        let d = store.painter.draft; guard !d.prompt.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else { return }
        store.draw(d, name: String(d.prompt.prefix(60)))
    }
    func tile(_ p: Shelf.Item) -> some View {
        Button { store.picture = p.url } label: {
            VStack(alignment: .leading, spacing: 6) {
                Thumbnail(url: p.url, date: p.date).aspectRatio(1, contentMode: .fit).clipShape(.rect(cornerRadius: 12))
                Text(p.name).lineLimit(1).font(.callout); Text(p.date, format: .relative(presentation: .named)).font(.caption).foregroundStyle(.secondary)
            }
        }.buttonStyle(.plain).accessibilityLabel("Edit \(p.name)")
        .draggable(p.url)
        .contextMenu {
            Button("Edit") { store.picture = p.url }
            Button("Use in a New Picture") { let i = store.painter.draft.images; if i.count < 4, !i.contains(p.url) { store.painter.draft.images.append(p.url) } }
            Button("Ask the Model About It") { store.ask(about: p.url) }
            Button("Show in Finder") { NSWorkspace.shared.activateFileViewerSelecting([p.url]) }
            ShareLink(item: p.url)
            Divider(); Button("Move to Trash…", role: .destructive) { trashing = p.url }
        }
    }
}
/// Pictures that a description may refer to, in their order.
struct References: View {
    @Binding var images: [URL]
    let most: Int, note: String; var first = 1
    var body: some View {
        HStack(spacing: 8) {
            ForEach(Array(images.enumerated()), id: \.element) { i, u in
                Thumbnail(url: u, date: .distantPast).frame(width: 46, height: 46).clipShape(.rect(cornerRadius: 8))
                    .overlay(alignment: .bottomLeading) { Text("\(i + first)").font(.caption2.bold()).padding(.horizontal, 4).background(.regularMaterial, in: .capsule).padding(2) }
                    .overlay(alignment: .topTrailing) { Button("Remove Picture \(i + first)", systemImage: "xmark.circle.fill") { images.removeAll { $0 == u } }.labelStyle(.iconOnly).buttonStyle(.plain).padding(1) }.help(u.lastPathComponent)
            }
            if images.count < most { Button("Add Pictures…", systemImage: "photo.badge.plus") { for u in pickFiles("Add", many: true) where images.count < most && !images.contains(u) { images.append(u) } } }
            if !images.isEmpty { Text(note).font(.caption).foregroundStyle(.secondary) }
        }
    }
}
struct Thumbnail: View {
    let url: URL, date: Date
    @State private var image: CGImage?
    var body: some View {
        Rectangle().fill(.quaternary).overlay { if let image { Image(decorative: image, scale: 1).resizable().scaledToFill() } else { ProgressView().controlSize(.small) } }.clipped()
            .task(id: date) { image = await Photo.thumbnail(url, 400) }
    }
}

struct PhotoEditor: View {
    @Environment(Store.self) private var store
    @Environment(\.supportsImagePlayground) private var canCreate
    let url: URL
    @State private var original: CIImage?
    @State private var mask: CIImage?
    @State private var shown: CGImage?
    @State private var edit = PhotoEdit()
    @State private var past: [PhotoEdit] = []
    @State private var cropping = false
    @State private var comparing = false
    @State private var working: String?
    @State private var note: String?
    @State private var format = PhotoFormat.png
    @State private var quality = 0.9
    @State private var playground: URL?
    @State private var leaving = false
    @State private var saved = PhotoEdit()
    @State private var last: URL?   // the copy that holds the saved changes
    @State private var wish = ""     // the change, in words
    @State private var others: [URL] = []
    @State private var painting = false
    @State private var strokes: [Stroke] = []
    @State private var brush = 0.08
    @State private var erasing = false
    @State private var origin: (made: Bool, prompt: String?, seed: Int?) = (false, nil, nil)
    var body: some View {
        HStack(spacing: 0) {
            ZStack {
                Color(nsColor: .underPageBackgroundColor)
                if let shown {
                    Image(decorative: shown, scale: 1).resizable().scaledToFit().background { if edit.background == .remove { Checker() } }
                        .overlay { if cropping { CropBox(crop: $edit.crop) } else if painting || !strokes.isEmpty { BrushLayer(strokes: $strokes, width: brush, erase: erasing).allowsHitTesting(painting && !store.painter.working) } }.padding(28).shadow(color: .black.opacity(0.2), radius: 12, y: 4).accessibilityLabel("The picture being edited")
                }
                if let working { Label(working, systemImage: "sparkles").padding(12).background(.regularMaterial, in: .capsule) }
            }.frame(minWidth: 340, maxWidth: .infinity, maxHeight: .infinity)
            Divider()
            controls.frame(width: 290)
        }
        .navigationTitle(url.deletingPathExtension().lastPathComponent)
        .toolbar {
            ToolbarItem(placement: .navigation) { Button("All Pictures", systemImage: "chevron.left") { if edit != saved { leaving = true } else { store.picture = nil } } }
            ToolbarItemGroup(placement: .primaryAction) {
                Button("Undo", systemImage: "arrow.uturn.backward") { if let p = past.popLast() { edit = p } }.disabled(past.isEmpty).keyboardShortcut("z")
                Button(comparing ? "Show the Edited Picture" : "Show the Original", systemImage: comparing ? "eye.slash" : "eye") { comparing.toggle() }.help("Compare with the original")
            }
        }
        .task { do { original = try Photo.load(url); format = .of(url); origin = Photo.origin(url); if let e = store.edits[url] { edit = e; if e.background != .keep { await findSubject() } } } catch { note = error.localizedDescription } }
        .task(id: Draw(edit: edit, cropping: cropping, comparing: comparing, ready: original != nil, masked: mask != nil)) { await draw() }
        .onChange(of: [Double(edit.turns), edit.mirrored ? 1 : 0, edit.straighten, edit.crop.minX, edit.crop.minY, edit.crop.width, edit.crop.height]) { strokes = [] }   // painted on another shape
        .onChange(of: cropping) { _, c in if c { painting = false; strokes = [] } }
        .onChange(of: edit) { store.edits[url] = edit == saved ? nil : edit }   // another page may be opened meanwhile
        .onChange(of: edit.background) { _, b in if b != .keep, mask == nil { Task { await findSubject() } } }
        .imagePlaygroundSheet(isPresented: Binding { playground != nil } set: { if !$0 { playground = nil } }, concept: "", sourceImageURL: playground ?? url, onCompletion: { u in store.picture = store.shelf.add(picture: u, name: url.deletingPathExtension().lastPathComponent + " changed") })
        .confirmationDialog("Leave without saving your changes?", isPresented: $leaving) { Button("Save a Copy") { saveCopy { store.picture = nil } }; Button("Discard Changes", role: .destructive) { store.edits[url] = nil; store.picture = nil } }
    }
    struct Draw: Equatable { let edit: PhotoEdit, cropping: Bool, comparing: Bool, ready: Bool, masked: Bool }
    var controls: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 18) {
                if let note { Label(note, systemImage: "info.circle").foregroundStyle(.secondary) }
                group("Change by description") {
                    if store.library.ready(pictureModel) {
                        TextField("Change", text: $wish, prompt: Text(painting || !strokes.isEmpty ? "What to put where you painted" : "Make it night, with a starry sky"), axis: .vertical).lineLimit(2...6).textFieldStyle(.roundedBorder).onSubmit(change)
                        HStack {
                            Toggle("Only Where I Paint", systemImage: "paintbrush.pointed", isOn: $painting).toggleStyle(.button).disabled(cropping)
                            if !strokes.isEmpty { Button("Clear") { strokes = [] } }
                        }
                        if painting { HStack { Text("Brush"); Slider(value: $brush, in: 0.01...0.25).accessibilityLabel("Brush size"); Toggle("Erase", systemImage: "eraser", isOn: $erasing).toggleStyle(.button).labelStyle(.iconOnly).help("Take away what you painted") } }
                        References(images: $others, most: 3, note: "", first: 2).help("The picture you are editing is picture 1")
                        Button("Change", systemImage: "sparkles", action: change).buttonStyle(.borderedProminent).disabled(store.painter.working || original == nil || wish.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty || (painting && strokes.isEmpty))
                        PainterStatus()
                    } else { PainterFiles() }
                    if let p = origin.prompt { DisclosureGroup("How it was made") { VStack(alignment: .leading, spacing: 6) { Text(p).textSelection(.enabled); if let n = origin.seed { Text("Seed \(String(n))").foregroundStyle(.secondary) }
                        Button("Use This Description Again") { store.painter.draft.prompt = p; store.painter.draft.style = .none; store.painter.draft.seed = nil; store.picture = nil } }.font(.callout).frame(maxWidth: .infinity, alignment: .leading) } }
                }
                group("Quick") {
                    Toggle("Enhance automatically", isOn: undoable(\.auto))
                    Picker("Background", selection: undoable(\.background)) { ForEach(PhotoEdit.Background.allCases, id: \.self) { Text($0.rawValue) } }
                    if canCreate { Button("Open in Image Playground…") { Task { await openPlayground() } }.disabled(original == nil) }
                }
                group("Style") {
                    LazyVGrid(columns: Array(repeating: GridItem(.flexible()), count: 4), spacing: 6) { ForEach(PhotoEdit.Look.allCases, id: \.self) { l in
                        Button(l.rawValue) { remember(); edit.look = l }.buttonStyle(.plain).font(.caption).frame(maxWidth: .infinity).padding(.vertical, 7).background(edit.look == l ? AnyShapeStyle(.tint.opacity(0.25)) : AnyShapeStyle(.quaternary), in: .rect(cornerRadius: 7)).accessibilityAddTraits(edit.look == l ? .isSelected : [])
                    } }
                }
                group("Light and color") {
                    slider("Exposure", \.exposure); slider("Contrast", \.contrast); slider("Shadows", \.shadows); slider("Saturation", \.saturation); slider("Warmth", \.warmth); slider("Sharpness", \.sharpness, 0...1); slider("Vignette", \.vignette, 0...1)
                }
                group("Shape") {
                    HStack {
                        icon("Rotate Left", "rotate.left") { edit.turns -= 1; edit.crop = PhotoEdit().crop }; icon("Rotate Right", "rotate.right") { edit.turns += 1; edit.crop = PhotoEdit().crop }; icon("Flip", "arrow.left.and.right.righttriangle.left.righttriangle.right") { edit.mirrored.toggle(); edit.crop = PhotoEdit().crop }
                        Toggle("Crop", systemImage: "crop", isOn: Binding { cropping } set: { if $0 { remember() }; cropping = $0 }).toggleStyle(.button)
                    }
                    if cropping { HStack { ForEach([("Free", 0.0), ("1:1", 1), ("4:3", 4.0 / 3), ("16:9", 16.0 / 9)], id: \.0) { n, r in Button(n) { aspect(r) }.controlSize(.small) } } }
                    slider("Straighten", \.straighten, -15...15)
                    Picker("Long side", selection: undoable(\.side)) { Text("As it is").tag(0); ForEach([512, 1024, 2048, 4096], id: \.self) { Text("\(String($0)) px").tag($0) } }
                }
            }.padding(16)
        }
        .safeAreaInset(edge: .bottom, spacing: 0) {
            VStack(alignment: .leading, spacing: 9) {
                Divider()
                Group {
                    Picker("Format", selection: $format) { ForEach(PhotoFormat.allCases, id: \.self) { Text($0.rawValue) } }
                    if format == .jpeg || format == .heic { HStack { Text("Quality"); Slider(value: $quality, in: 0.3...1) } }
                    HStack { Button("Save a Copy") { saveCopy {} }.buttonStyle(.borderedProminent).keyboardShortcut("s"); Button("Export…", action: export) }.disabled(original == nil || working != nil)
                    HStack { Button("Copy") { copy() }; Button("Ask the Model") { if edit == saved { store.ask(about: last ?? url) } else { saveCopy { store.ask(about: last ?? url) } } }; Button("Reset") { remember(); edit = PhotoEdit() }.disabled(edit == PhotoEdit()) }
                }
            }.padding([.horizontal, .bottom], 16).background(.background)
        }
    }
    func group(_ t: String, @ViewBuilder _ c: () -> some View) -> some View { VStack(alignment: .leading, spacing: 9) { Text(t).font(.headline); c() } }
    func icon(_ t: String, _ i: String, _ a: @escaping () -> Void) -> some View { Button(t, systemImage: i) { remember(); a() }.labelStyle(.iconOnly).help(t) }
    func remember() { if past.last != edit { past.append(edit); if past.count > 60 { past.removeFirst() } } }
    func undoable<T: Equatable>(_ k: WritableKeyPath<PhotoEdit, T>) -> Binding<T> { Binding { edit[keyPath: k] } set: { if $0 != edit[keyPath: k] { remember(); edit[keyPath: k] = $0 } } }
    func slider(_ t: String, _ k: WritableKeyPath<PhotoEdit, Double>, _ r: ClosedRange<Double> = -1...1) -> some View {
        VStack(alignment: .leading, spacing: 2) {
            HStack { Text(t).font(.callout); Spacer(); Text(edit[keyPath: k], format: .number.precision(.fractionLength(r.upperBound > 1 ? 1 : 2))).font(.caption).monospacedDigit().foregroundStyle(.secondary) }
            Slider(value: Binding { edit[keyPath: k] } set: { edit[keyPath: k] = $0 }, in: r) { if $0 { remember() } }.controlSize(.small).accessibilityLabel(t)
        }
    }
    func aspect(_ r: Double) {
        guard r > 0, let s = shown else { edit.crop = PhotoEdit().crop; return }
        let a = Double(s.width) / Double(s.height), w = min(1, r / a), h = min(1, a / r); edit.crop = CGRect(x: (1 - w) / 2, y: (1 - h) / 2, width: w, height: h)
    }
    func result(cropped: Bool = true) -> CIImage? { original.map { edit.apply($0, mask: mask, cropping: cropped) } }
    func draw() async {
        guard let o = original else { return }
        try? await Task.sleep(for: .milliseconds(20)); if Task.isCancelled { return }   // while a slider moves only the last place counts
        // drawn from a smaller copy: a 48-megapixel photo must follow the slider
        let k = min(1, 1600 / max(o.extent.width, o.extent.height)), t = CGAffineTransform(scaleX: k, y: k); var e = edit; e.side = 0
        let i = comparing ? o.transformed(by: t) : e.apply(o.transformed(by: t), mask: mask?.transformed(by: t), cropping: !cropping)
        if let c = await Photo.preview(i), !Task.isCancelled { shown = c }
    }
    func findSubject() async {
        guard let o = original, working == nil else { return }
        working = "Finding the subject…"; defer { working = nil }
        do { mask = try await Photo.subject(o); if mask == nil { note = "No subject stands out in this picture."; edit.background = .keep } } catch { note = error.localizedDescription; edit.background = .keep }
    }
    /// the picture as it is now, with the other pictures and what was painted; the result is a new picture
    func change() {
        guard let i = result(), !store.painter.working, !wish.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else { return }
        let from = url, name = url.deletingPathExtension().lastPathComponent, tmp = FileManager.default.temporaryDirectory.appending(path: "metalmoe-change"), e = i.extent.integral
        Task { working = "Preparing the picture…"; defer { working = nil }
            do {
                try? FileManager.default.removeItem(at: tmp); try FileManager.default.createDirectory(at: tmp, withIntermediateDirectories: true)   // of the change before
                var d = Drawing(prompt: wish, images: [tmp.appending(path: "picture.png")] + others, sameShape: true)
                try await Photo.export(i.composited(over: CIImage(color: .white).cropped(to: e)), .png, quality: 1, to: d.images[0])   // the model knows no transparency
                if let m = Stroke.mask(strokes, width: Int(e.width), height: Int(e.height)) { d.mask = tmp.appending(path: "mask.png"); try await Photo.export(m, .png, quality: 1, to: d.mask!) }
                store.draw(d, name: name.hasSuffix(" changed") ? name : name + " changed") { u in if store.picture == from { store.picture = u } }
            } catch { note = error.localizedDescription }
        }
    }
    func openPlayground() async {   // from the picture as it is now
        guard let i = result() else { return }
        let u = FileManager.default.temporaryDirectory.appending(path: "playground-\(UUID().uuidString).png")
        do { try await Photo.export(i, .png, quality: 1, to: u); playground = u } catch { note = error.localizedDescription }
    }
    func saveCopy(_ then: @escaping () -> Void) {
        guard let i = result() else { return }
        Task { working = "Saving…"; defer { working = nil }
            do { let e = edit, u = try store.shelf.free(url.deletingPathExtension().lastPathComponent + " edited", format.type.preferredFilenameExtension ?? "png", .pictures); try await Photo.export(i, format, quality: quality, to: u, made: origin.made); saved = e; store.edits[url] = nil; last = u; note = "Saved as \(u.lastPathComponent)"; store.shelf.refresh(); then() } catch { note = error.localizedDescription }
        }
    }
    func export() {
        guard let i = result() else { return }
        let p = NSSavePanel(); p.allowedContentTypes = [format.type]; p.nameFieldStringValue = url.deletingPathExtension().lastPathComponent
        guard p.runModal() == .OK, let u = p.url else { return }
        Task { working = "Saving…"; defer { working = nil }; do { let e = edit; try await Photo.export(i, format, quality: quality, to: u, made: origin.made); saved = e; store.edits[url] = nil; last = u; note = "Exported as \(u.lastPathComponent)" } catch { note = error.localizedDescription } }
    }
    func copy() { guard let i = result(), let d = try? Photo.data(i, .png, quality: 1, made: origin.made) else { return }; NSPasteboard.general.clearContents(); NSPasteboard.general.setData(d, forType: .png); note = "Copied" }
}
struct Checker: View { var body: some View { Canvas { c, s in for y in 0...Int(s.height / 10) { for x in 0...Int(s.width / 10) where (x + y) % 2 == 0 { c.fill(Path(CGRect(x: x * 10, y: y * 10, width: 10, height: 10)), with: .color(.gray.opacity(0.25))) } } } } }
struct CropBox: View {
    @Binding var crop: CGRect
    @State private var from: CGRect?
    var body: some View {
        GeometryReader { g in
            let r = CGRect(x: crop.minX * g.size.width, y: crop.minY * g.size.height, width: crop.width * g.size.width, height: crop.height * g.size.height)
            ZStack(alignment: .topLeading) {
                Path { $0.addRect(CGRect(origin: .zero, size: g.size)); $0.addRect(r) }.fill(.black.opacity(0.5), style: FillStyle(eoFill: true))
                Rectangle().strokeBorder(.white, lineWidth: 2).contentShape(.rect).frame(width: r.width, height: r.height).offset(x: r.minX, y: r.minY).gesture(drag(g.size) { c, dx, dy in c.offsetBy(dx: min(max(dx, -c.minX), 1 - c.maxX), dy: min(max(dy, -c.minY), 1 - c.maxY)) })
                ForEach(0..<4) { i in let right = i % 2 == 1, low = i > 1
                    Circle().fill(.white).frame(width: 14, height: 14).contentShape(.rect.inset(by: -8)).position(x: right ? r.maxX : r.minX, y: low ? r.maxY : r.minY).accessibilityLabel("Crop corner").gesture(drag(g.size) { c, dx, dy in
                        let x0 = right ? c.minX : min(max(0, c.minX + dx), c.maxX - 0.05), x1 = right ? max(min(1, c.maxX + dx), c.minX + 0.05) : c.maxX
                        let y0 = low ? c.minY : min(max(0, c.minY + dy), c.maxY - 0.05), y1 = low ? max(min(1, c.maxY + dy), c.minY + 0.05) : c.maxY
                        return CGRect(x: x0, y: y0, width: x1 - x0, height: y1 - y0) })
                }
            }
        }
    }
    func drag(_ s: CGSize, _ f: @escaping (CGRect, Double, Double) -> CGRect) -> some Gesture { DragGesture(coordinateSpace: .global).onChanged { v in let c = from ?? crop; from = c; crop = f(c, v.translation.width / s.width, v.translation.height / s.height) }.onEnded { _ in from = nil } }
}
