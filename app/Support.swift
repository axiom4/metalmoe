// Paths, programs run by the app, files, formatting.
import AppKit
import SwiftUI

typealias JSON = [String: Any]

nonisolated enum Paths {
    static let home = ProcessInfo.processInfo.environment["HOME"].map { URL(fileURLWithPath: $0) } ?? FileManager.default.homeDirectoryForCurrentUser
    /// the repository: chosen by the user, else where the app was built, else the working directory
    static var repo: URL {
        if let p = UserDefaults.standard.string(forKey: "repo") { return URL(fileURLWithPath: p) }
        if let p = Bundle.main.object(forInfoDictionaryKey: "MetalMoERepo") as? String { return URL(fileURLWithPath: p) }
        return URL(fileURLWithPath: FileManager.default.currentDirectoryPath)
    }
    static var models: URL { repo.appending(path: "models") }
    static func build(_ name: String) -> String { repo.appending(path: "build/\(name)").path }
    static let cache = home.appending(path: ".cache")
    static let agent = home.appending(path: ".metalmoe")
    static let pidFile = cache.appending(path: "metalmoe-server.pid")   // "<pid> <mode>", shared with tools/cc.sh
    static func log(_ mode: String) -> URL { cache.appending(path: "metalmoe-\(mode).log") }
    static let key = home.appending(path: ".config/metalmoe/key")
}

/// The key that the server asks for: the one of tools/cc.sh, made here at the first use.
func serverKey() throws -> String {
    if let k = try? String(contentsOf: Paths.key, encoding: .utf8).trimmingCharacters(in: .whitespacesAndNewlines), !k.isEmpty { return k }
    var b = [UInt8](repeating: 0, count: 16)
    guard SecRandomCopyBytes(kSecRandomDefault, b.count, &b) == errSecSuccess else { throw Failure("no random bytes for the server's key") }
    let k = b.map { String(format: "%02x", $0) }.joined()
    try FileManager.default.createDirectory(at: Paths.key.deletingLastPathComponent(), withIntermediateDirectories: true)
    guard FileManager.default.createFile(atPath: Paths.key.path, contents: Data((k + "\n").utf8), attributes: [.posixPermissions: 0o600]) else { throw Failure("cannot write \(Paths.key.path)") }
    return k
}

nonisolated struct Failure: LocalizedError {
    let text: String
    init(_ t: String) { text = t }
    var errorDescription: String? { text }
}

/// This process's environment without the variables that would change an engine or an agent behind the user's back.
/// An app started from Finder has a minimal PATH: the usual places of Homebrew, Docker and Claude Code are added.
nonisolated func cleanEnvironment() -> [String: String] {
    var e = ProcessInfo.processInfo.environment.filter { k, _ in !["METALMOE_", "ANTHROPIC_", "CLAUDE", "INK2_"].contains { k.hasPrefix($0) } }
    let have = (e["PATH"] ?? "/usr/bin:/bin:/usr/sbin:/sbin").split(separator: ":").map(String.init)
    let more = [Paths.home.appending(path: ".local/bin").path, "/opt/homebrew/bin", "/usr/local/bin"].filter { !have.contains($0) }
    e["PATH"] = (more + have).joined(separator: ":")
    return e
}

/// Runs a program to its end, off the main thread; both outputs together, or without its errors. Status -1: it could not start.
@concurrent nonisolated func run(_ args: [String], in dir: URL? = nil, timeout: Double = 20, errors: Bool = true) async -> (status: Int32, text: String) {
    let p = Process(), pipe = Pipe()
    p.executableURL = URL(fileURLWithPath: "/usr/bin/env"); p.arguments = args
    p.environment = cleanEnvironment(); p.currentDirectoryURL = dir
    p.standardOutput = pipe; p.standardError = errors ? pipe : FileHandle.nullDevice; p.standardInput = FileHandle.nullDevice
    do { try p.run() } catch { return (-1, error.localizedDescription) }
    let stop = DispatchWorkItem { p.terminate() }
    DispatchQueue.global().asyncAfter(deadline: .now() + timeout, execute: stop)
    let d = (try? pipe.fileHandleForReading.readToEnd()) ?? Data()
    p.waitUntilExit(); stop.cancel()
    return (p.terminationStatus, String(decoding: d, as: UTF8.self))
}

/// A program whose output is shown while it runs.
@Observable final class Job {
    var title = ""
    var output = ""
    var running = false
    private var process: Process?
    func start(_ title: String, _ args: [String], in dir: URL = Paths.repo, env: [String: String] = [:], then done: @escaping @MainActor (Int32) -> Void = { _ in }) {
        guard !running else { return }
        let p = Process(), pipe = Pipe()
        p.executableURL = URL(fileURLWithPath: "/usr/bin/env"); p.arguments = args; p.currentDirectoryURL = dir
        p.environment = cleanEnvironment().merging(env) { $1 }
        p.standardOutput = pipe; p.standardError = pipe; p.standardInput = FileHandle.nullDevice
        self.title = title; output = "$ " + args.map(shellQuoted).joined(separator: " ") + "\n"
        pipe.fileHandleForReading.readabilityHandler = { h in
            let d = h.availableData
            if d.isEmpty { h.readabilityHandler = nil; return }
            let s = String(decoding: d, as: UTF8.self)
            DispatchQueue.main.async { self.output += s; if self.output.utf8.count > 400_000 { self.output = String(self.output.suffix(200_000)) } }
        }
        p.terminationHandler = { p in
            let st = p.terminationStatus
            DispatchQueue.main.async { self.output += st == 0 ? "\n[done]\n" : "\n[ended with status \(st)]\n"; self.running = false; self.process = nil; done(st) }
        }
        do { try p.run(); process = p; running = true } catch { output += error.localizedDescription + "\n" }
    }
    func stop() { process?.terminate() }
}

/// Follows a log file from where it is told to start.
final class Tail {
    private let url: URL; private var at: UInt64; private var rest = Data()
    init(_ url: URL, last: UInt64 = 0) { self.url = url; let n = Tail.size(url); at = n > last ? n - last : 0 }
    static func size(_ u: URL) -> UInt64 { ((try? FileManager.default.attributesOfItem(atPath: u.path))?[.size] as? UInt64) ?? 0 }
    func lines() -> [String] {
        guard Tail.size(url) != at, let h = try? FileHandle(forReadingFrom: url) else { return [] }
        defer { try? h.close() }
        if Tail.size(url) < at { at = 0; rest = Data() }   // it was emptied
        try? h.seek(toOffset: at)
        guard let d = try? h.readToEnd(), !d.isEmpty else { return [] }
        at += UInt64(d.count); rest.append(d)
        guard let nl = rest.lastIndex(of: 10) else { return [] }
        let s = String(decoding: rest[rest.startIndex..<nl], as: UTF8.self); rest = Data(rest[(nl + 1)...])
        return s.components(separatedBy: "\n")
    }
}

nonisolated func shellQuoted(_ s: String) -> String {
    !s.isEmpty && s.allSatisfy { $0.isASCII && ($0.isLetter || $0.isNumber || "-_./:=,+@%".contains($0)) } ? s : "'" + s.replacingOccurrences(of: "'", with: "'\\''") + "'"
}
nonisolated func gb(_ n: Int64) -> String { ByteCountFormatter.string(fromByteCount: n, countStyle: .file) }
nonisolated func fileSize(_ u: URL) -> Int64? {   // of the file behind a link
    ((try? FileManager.default.attributesOfItem(atPath: u.resolvingSymlinksInPath().path))?[.size] as? NSNumber)?.int64Value
}
nonisolated func freeDisk(_ u: URL) -> Int64 { (try? u.resolvingSymlinksInPath().resourceValues(forKeys: [.volumeAvailableCapacityForImportantUsageKey]))?.volumeAvailableCapacityForImportantUsage ?? 0 }
func parseJSON(_ d: Data) -> JSON? { (try? JSONSerialization.jsonObject(with: d)) as? JSON }

func openInTerminal(_ script: String, name: String) throws {   // a .command file needs no permission to control Terminal
    let d = FileManager.default.temporaryDirectory.appending(path: "MetalMoE"); try FileManager.default.createDirectory(at: d, withIntermediateDirectories: true)
    let f = d.appending(path: name + ".command")
    try ("#!/bin/bash\n" + script + "\n").write(to: f, atomically: true, encoding: .utf8)
    try FileManager.default.setAttributes([.posixPermissions: 0o700], ofItemAtPath: f.path)
    NSWorkspace.shared.open(f)
}
func pickFolder(_ prompt: String) -> URL? {
    let p = NSOpenPanel(); p.canChooseDirectories = true; p.canChooseFiles = false; p.canCreateDirectories = true; p.prompt = prompt
    return p.runModal() == .OK ? p.url : nil
}
func pickFiles(_ prompt: String, many: Bool = false, folders: Bool = false, at: URL? = nil) -> [URL] {
    let p = NSOpenPanel(); p.allowsMultipleSelection = many; p.prompt = prompt
    if folders { p.canChooseDirectories = true; p.showsHiddenFiles = true; p.resolvesAliases = false }   // hf's cache: hidden, and links named after the files
    if let at { p.directoryURL = at }
    return p.runModal() == .OK ? p.urls : []
}
