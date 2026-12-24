// Pictures: the folder where they are kept, the editor's adjustments (Core Image, Vision), their formats.
import AppKit
import CoreImage
import CoreImage.CIFilterBuiltins
import SwiftUI
import UniformTypeIdentifiers
import Vision

/// Everything the editor does, kept as numbers: the original stays as it is until the result is saved.
nonisolated struct PhotoEdit: Equatable, Sendable {
    enum Look: String, CaseIterable, Sendable { case none = "Original", vivid = "Vivid", warm = "Warm", cool = "Cool", mono = "Mono", noir = "Noir", fade = "Fade", sepia = "Sepia" }
    enum Background: String, CaseIterable, Sendable { case keep = "Keep", remove = "Remove", blur = "Blur", white = "White" }
    var auto = false, exposure = 0.0, contrast = 0.0, saturation = 0.0, warmth = 0.0, shadows = 0.0, sharpness = 0.0, vignette = 0.0   // -1...1, the last two 0...1
    var look = Look.none, background = Background.keep
    var turns = 0, mirrored = false, straighten = 0.0        // quarter turns to the right; degrees
    var crop = CGRect(x: 0, y: 0, width: 1, height: 1)       // of the turned picture, from its top left
    var side = 0                                             // pixels of the long side; 0: as it is

    func turned(_ i: CIImage) -> CIImage {
        var o = i
        if turns % 4 != 0 { o = o.oriented([.up, .right, .down, .left][((turns % 4) + 4) % 4]) }
        if mirrored { o = o.oriented(.upMirrored) }
        if straighten != 0 {   // turned about its centre, then the largest upright rectangle of the same shape inside
            let r = o.extent, a = abs(straighten) * .pi / 180, w = r.width, h = r.height
            let k = min(w / (w * cos(a) + h * sin(a)), h / (w * sin(a) + h * cos(a)))
            let t = CGAffineTransform(translationX: r.midX, y: r.midY).rotated(by: -straighten * .pi / 180).translatedBy(x: -r.midX, y: -r.midY)
            o = o.transformed(by: t).cropped(to: CGRect(x: r.midX - w * k / 2, y: r.midY - h * k / 2, width: w * k, height: h * k).integral.insetBy(dx: 1, dy: 1))
        }
        return o.transformed(by: CGAffineTransform(translationX: -o.extent.minX, y: -o.extent.minY))
    }
    /// mask: the subject in white, of the size of the original
    func apply(_ original: CIImage, mask: CIImage? = nil, cropping: Bool = true) -> CIImage {
        var i = original
        if auto { for f in i.autoAdjustmentFilters(options: [.redEye: false]) { f.setValue(i, forKey: kCIInputImageKey); i = f.outputImage ?? i } }
        if exposure != 0 { let f = CIFilter.exposureAdjust(); f.inputImage = i; f.ev = Float(exposure * 2); i = f.outputImage ?? i }
        if shadows != 0 { let f = CIFilter.highlightShadowAdjust(); f.inputImage = i; f.shadowAmount = Float(shadows); f.highlightAmount = 1; i = f.outputImage ?? i }
        if contrast != 0 || saturation != 0 { let f = CIFilter.colorControls(); f.inputImage = i; f.contrast = Float(1 + contrast * 0.5); f.saturation = Float(1 + saturation); f.brightness = 0; i = f.outputImage ?? i }
        let w = warmth + (look == .warm ? 0.5 : look == .cool ? -0.5 : 0)
        if w != 0 { let f = CIFilter.temperatureAndTint(); f.inputImage = i; f.neutral = CIVector(x: 6500 + w * 2500, y: 0); f.targetNeutral = CIVector(x: 6500, y: 0); i = f.outputImage ?? i }
        switch look {
        case .vivid: let f = CIFilter.photoEffectChrome(); f.inputImage = i; i = f.outputImage ?? i
        case .mono: let f = CIFilter.photoEffectMono(); f.inputImage = i; i = f.outputImage ?? i
        case .noir: let f = CIFilter.photoEffectNoir(); f.inputImage = i; i = f.outputImage ?? i
        case .fade: let f = CIFilter.photoEffectFade(); f.inputImage = i; i = f.outputImage ?? i
        case .sepia: let f = CIFilter.sepiaTone(); f.inputImage = i; f.intensity = 0.8; i = f.outputImage ?? i
        case .none, .warm, .cool: break
        }
        if sharpness > 0 { let f = CIFilter.sharpenLuminance(); f.inputImage = i; f.sharpness = Float(sharpness * 1.5); i = f.outputImage ?? i }
        i = i.cropped(to: original.extent)
        if background != .keep, let mask {
            let behind: CIImage = switch background {
            case .blur: i.clampedToExtent().applyingGaussianBlur(sigma: Double(max(i.extent.width, i.extent.height)) / 80).cropped(to: i.extent)
            case .white: CIImage(color: .white).cropped(to: i.extent)
            default: CIImage(color: .clear).cropped(to: i.extent)
            }
            let f = CIFilter.blendWithMask(); f.inputImage = i; f.backgroundImage = behind; f.maskImage = mask; i = (f.outputImage ?? i).cropped(to: original.extent)
        }
        i = turned(i)
        if cropping, crop != CGRect(x: 0, y: 0, width: 1, height: 1) {
            let e = i.extent, r = CGRect(x: crop.minX * e.width, y: (1 - crop.maxY) * e.height, width: crop.width * e.width, height: crop.height * e.height).integral.intersection(e)
            if r.width >= 1, r.height >= 1 { i = i.cropped(to: r).transformed(by: CGAffineTransform(translationX: -r.minX, y: -r.minY)) }
        }
        if vignette > 0 { let f = CIFilter.vignetteEffect(), e = i.extent; f.inputImage = i; f.center = CGPoint(x: e.midX, y: e.midY); f.radius = Float(max(e.width, e.height) / 2); f.intensity = Float(vignette); f.falloff = 0.5; i = (f.outputImage ?? i).cropped(to: e) }
        let long = max(i.extent.width, i.extent.height)
        if cropping, side > 0, long > 0, Int(long) != side { let f = CIFilter.lanczosScaleTransform(); f.inputImage = i; f.scale = Float(Double(side) / long); f.aspectRatio = 1; i = f.outputImage ?? i }
        return i
    }
}

nonisolated enum PhotoFormat: String, CaseIterable, Sendable {
    case png = "PNG", jpeg = "JPEG", heic = "HEIC", tiff = "TIFF"
    var type: UTType { switch self { case .png: .png; case .jpeg: .jpeg; case .heic: .heic; case .tiff: .tiff } }
    static func of(_ u: URL) -> PhotoFormat { let t = UTType(filenameExtension: u.pathExtension); return allCases.first { $0.type == t } ?? .png }
}

nonisolated enum Photo {
    static let context = CIContext()
    static func load(_ u: URL) throws -> CIImage {
        guard let i = CIImage(contentsOf: u, options: [.applyOrientationProperty: true]), !i.extent.isInfinite, !i.extent.isEmpty else { throw Failure("\(u.lastPathComponent) is not a picture that this Mac can read.") }
        return i.transformed(by: CGAffineTransform(translationX: -i.extent.minX, y: -i.extent.minY))
    }
    /// JPEG has no transparency: white takes its place. The place where a photo was taken is not carried over.
    static func data(_ i: CIImage, _ f: PhotoFormat, quality: Double, made: Bool = false) throws -> Data {
        let e = i.extent.integral, flat = f == .jpeg ? i.composited(over: CIImage(color: .white).cropped(to: e)) : i
        guard let c = context.createCGImage(flat, from: e, format: .RGBA8, colorSpace: i.colorSpace?.model == .rgb ? i.colorSpace! : CGColorSpace(name: CGColorSpace.sRGB)!) else { throw Failure("The picture could not be drawn.") }
        let d = NSMutableData()
        guard let to = CGImageDestinationCreateWithData(d, f.type.identifier as CFString, 1, nil) else { throw Failure("This Mac cannot write \(f.rawValue).") }
        CGImageDestinationAddImage(to, c, [kCGImageDestinationLossyCompressionQuality: quality].merging(made ? [kCGImagePropertyIPTCDictionary: [kCGImagePropertyIPTCExtDigitalSourceType: aiMade]] : [:]) { $1 } as CFDictionary)
        guard CGImageDestinationFinalize(to) else { throw Failure("The picture could not be written.") }
        return d as Data
    }
    static let aiMade = "http://cv.iptc.org/newscodes/digitalsourcetype/trainedAlgorithmicMedia"
    /// how a model made it: the description and the seed that metalmoe_image wrote, and the mark that a changed copy keeps
    static func origin(_ u: URL) -> (made: Bool, prompt: String?, seed: Int?) {
        guard let s = CGImageSourceCreateWithURL(u as CFURL, nil), let p = CGImageSourceCopyPropertiesAtIndex(s, 0, nil) as? [CFString: Any] else { return (false, nil, nil) }
        let type = (p[kCGImagePropertyIPTCDictionary] as? [CFString: Any])?[kCGImagePropertyIPTCExtDigitalSourceType] as? String, png = p[kCGImagePropertyPNGDictionary] as? [CFString: Any]
        guard let by = png?[kCGImagePropertyPNGSoftware] as? String, by.hasPrefix("MetalMoE"), let m = by.firstMatch(of: /seed (\d+)/) else { return (type == aiMade, nil, nil) }
        return (type == aiMade, png?[kCGImagePropertyPNGDescription] as? String, Int(m.1))
    }
    @concurrent static func export(_ i: CIImage, _ f: PhotoFormat, quality: Double, to u: URL, made: Bool = false) async throws { try data(i, f, quality: quality, made: made).write(to: u, options: .atomic) }
    @concurrent static func preview(_ i: CIImage) async -> CGImage? { context.createCGImage(i, from: i.extent.integral) }
    /// the subject in white; nil: none was found
    @concurrent static func subject(_ i: CIImage) async throws -> CIImage? {
        let r = VNGenerateForegroundInstanceMaskRequest(), h = VNImageRequestHandler(ciImage: i)
        try h.perform([r])
        guard let o = r.results?.first else { return nil }
        return CIImage(cvPixelBuffer: try o.generateScaledMaskForImage(forInstances: o.allInstances, from: h))
    }
    @concurrent static func thumbnail(_ u: URL, _ side: Int) async -> CGImage? {
        guard let s = CGImageSourceCreateWithURL(u as CFURL, nil) else { return nil }
        return CGImageSourceCreateThumbnailAtIndex(s, 0, [kCGImageSourceCreateThumbnailFromImageAlways: true, kCGImageSourceCreateThumbnailWithTransform: true, kCGImageSourceThumbnailMaxPixelSize: side] as CFDictionary)
    }
}

/// The folder of what the app makes: pictures and documents.
@Observable final class Shelf {
    struct Item: Identifiable, Equatable { let url: URL, date: Date, bytes: Int64; var id: URL { url }; var name: String { url.deletingPathExtension().lastPathComponent } }
    private(set) var pictures: [Item] = []
    private(set) var documents: [Item] = []
    var error: String?
    private let fixed: URL?
    init(root: URL? = nil) { fixed = root }
    var root: URL { fixed ?? UserDefaults.standard.string(forKey: "shelf").map { URL(fileURLWithPath: $0) } ?? Paths.home.appending(path: "Documents/MetalMoE") }
    enum Kind: String { case pictures = "Pictures", documents = "Documents" }
    func folder(_ k: Kind) -> URL { root.appending(path: k.rawValue) }

    func refresh() {
        func list(_ k: Kind, _ ok: (UTType) -> Bool) -> [Item] {
            ((try? FileManager.default.contentsOfDirectory(at: folder(k), includingPropertiesForKeys: [.contentModificationDateKey, .fileSizeKey], options: .skipsHiddenFiles)) ?? []).compactMap { u in
                guard let t = UTType(filenameExtension: u.pathExtension), ok(t) else { return nil }
                let v = try? u.resourceValues(forKeys: [.contentModificationDateKey, .fileSizeKey])
                return Item(url: u, date: v?.contentModificationDate ?? .distantPast, bytes: Int64(v?.fileSize ?? 0))
            }.sorted { $0.date > $1.date }
        }
        pictures = list(.pictures) { $0.conforms(to: .image) }
        documents = list(.documents) { $0.conforms(to: .text) }   // Markdown, what the editor writes
    }
    /// a name that no file has: "Name", "Name 2"…
    func free(_ name: String, _ ext: String, _ k: Kind, taken: [URL] = []) throws -> URL {
        let d = folder(k); try FileManager.default.createDirectory(at: d, withIntermediateDirectories: true)
        let clean = String(name.map { "/:\n\\".contains($0) ? "-" : $0 }.prefix(80)).trimmingCharacters(in: CharacterSet(charactersIn: ". ")), base = clean.isEmpty ? "Untitled" : clean
        var u = d.appending(path: "\(base).\(ext)"), n = 2
        while FileManager.default.fileExists(atPath: u.path) || taken.contains(u) { u = d.appending(path: "\(base) \(n).\(ext)"); n += 1 }
        return u
    }
    @discardableResult func add(picture from: URL, name: String? = nil) -> URL? {
        do {
            _ = try Photo.load(from)
            let u = try free(name ?? from.deletingPathExtension().lastPathComponent, from.pathExtension.isEmpty ? "png" : from.pathExtension, .pictures)
            try FileManager.default.copyItem(at: from, to: u); try? FileManager.default.setAttributes([.modificationDate: Date()], ofItemAtPath: u.path); refresh(); return u
        } catch { self.error = error.localizedDescription; return nil }
    }
    func trash(_ u: URL) { do { try FileManager.default.trashItem(at: u, resultingItemURL: nil) } catch { self.error = error.localizedDescription }; refresh() }
}
