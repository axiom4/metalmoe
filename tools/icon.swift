// The app's icon, drawn: a grid of experts, the few that are awake spell an M. Writes an .iconset for iconutil.
import AppKit

let out = URL(fileURLWithPath: CommandLine.arguments[1])
try! FileManager.default.createDirectory(at: out, withIntermediateDirectories: true)

func png(_ pixels: Int) -> Data {
    let rep = NSBitmapImageRep(bitmapDataPlanes: nil, pixelsWide: pixels, pixelsHigh: pixels, bitsPerSample: 8, samplesPerPixel: 4, hasAlpha: true, isPlanar: false, colorSpaceName: .deviceRGB, bytesPerRow: 0, bitsPerPixel: 0)!
    NSGraphicsContext.current = NSGraphicsContext(bitmapImageRep: rep)
    let s = CGFloat(pixels) / 1024; NSGraphicsContext.current!.cgContext.scaleBy(x: s, y: s)
    // Apple's grid for Mac icons: an 824 point rounded square inside 1024
    let back = NSBezierPath(roundedRect: NSRect(x: 100, y: 100, width: 824, height: 824), xRadius: 185, yRadius: 185)
    NSGradient(starting: NSColor(srgbRed: 0.09, green: 0.07, blue: 0.22, alpha: 1), ending: NSColor(srgbRed: 0.33, green: 0.24, blue: 0.68, alpha: 1))!.draw(in: back, angle: 90)
    for (row, line) in ["#...#", "##.##", "#.#.#", "#...#", "#...#"].enumerated() {
        for (col, c) in line.enumerated() {
            (c == "#" ? NSColor(srgbRed: 0.45, green: 0.90, blue: 1.0, alpha: 1) : NSColor(white: 1, alpha: 0.10)).setFill()
            NSBezierPath(roundedRect: NSRect(x: 202 + col * 128, y: 714 - row * 128, width: 108, height: 108), xRadius: 30, yRadius: 30).fill()
        }
    }
    return rep.representation(using: .png, properties: [:])!
}

for size in [16, 32, 128, 256, 512] {
    for scale in [1, 2] { try! png(size * scale).write(to: out.appendingPathComponent("icon_\(size)x\(size)\(scale == 2 ? "@2x" : "").png")) }
}
