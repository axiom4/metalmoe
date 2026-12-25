// The model server: options, start and stop, its log. One model at a time: two do not fit in memory.
import AppKit
import Darwin
import SwiftUI

/// What the user sets for a family; the defaults are those of tools/cc.sh.
struct Options: Codable, Equatable {
    var context = 131072             // 0: auto, the server picks it from the free memory
    var effort = "high"              // off, low, high, xhigh
    var temperature: Double? = nil   // nil: the model's own
    var drafter = true, encoder = true, snapshots = true, edit = false
    var cache = "auto"               // expert cache (Qwen4, Mistral): auto, off, or GB
    var smallKV = false, workers = 1
    var extra = ""                   // more environment variables, NAME=value a line
}
/// A model that can be started: a family's published file, or another GGUF of the same architecture.
struct Launch: Equatable { let family: Family; var file: String; var options: Options; var port = 8090; var searxng = "" }

extension Launch {
    var own: Bool { family.file(.model)?.local != file }
    /// what tools/cc.sh calls it; it names the log too
    var mode: String { own ? URL(fileURLWithPath: file).deletingPathExtension().lastPathComponent : family.id + (options.edit ? "-ablated" : "") }
    static func editFile(_ f: Family) -> String? { f.id == "qwen" ? "uncensored-edit.safetensors" : f.id == "inkling" ? "inkling-uncensored-edit.safetensors" : nil }
    var hasExpertCache: Bool { family.id == "qwen" || family.id == "mistral" }
    var hasWorkers: Bool { family.id == "qwen" || family.id == "inkling" }

    func arguments(exists: (String) -> Bool) -> [String] {
        var a = ["models/" + file]
        if options.drafter, let d = family.file(.drafter)?.local, exists(d) { a.append("models/" + d) }
        if options.snapshots { a += ["-s", Paths.cache.appending(path: family.cacheFolder).path] }
        if options.encoder, let v = family.file(.encoder)?.local, exists(v) { a += ["-v", "models/" + v] }
        a += ["-p", "\(port)", "-c", options.context == 0 ? "auto" : "\(options.context)", "-e", options.effort]
        if let t = options.temperature { a += ["-t", String(format: "%.2f", locale: nil, t)] }
        if !searxng.isEmpty { a += ["-w", searxng] }
        if hasWorkers, options.workers > 1 { a += ["-n", "\(options.workers)"] }
        return a
    }
    var environment: [String: String] {
        var e: [String: String] = [:]
        if hasExpertCache, options.cache != "off" { e["METALMOE_EXPERT_CACHE_GB"] = options.cache }
        if options.edit, let f = Launch.editFile(family) { e["METALMOE_ABLATE"] = "models/" + f }
        if options.smallKV { e["METALMOE_KV"] = "q8" }
        for l in options.extra.split(separator: "\n") {
            let p = l.split(separator: "=", maxSplits: 1).map { $0.trimmingCharacters(in: .whitespaces) }
            if p.count == 2, !p[0].isEmpty { e[p[0]] = p[1] }
        }
        return e
    }
    /// GB, a rough figure from the README's measurements
    var memory: Double { family.memory + family.perContext * Double(options.context == 0 ? 131072 : options.context) / 131072 * Double(max(1, hasWorkers ? options.workers : 1)) }
}

/// One line of the log: the end of a request.
struct Request: Identifiable, Equatable {
    let id: Int, prompt: Int, cached: Int, prefill: Double, tokens: Int, speed: Double, end: String, at = Date()
    init?(_ line: String, id: Int) {
        guard let m = line.firstMatch(of: /^(\d+) prompt tokens \((\d+) cached\), prefill ([\d.]+) s.*?, (\d+) tokens at ([\d.]+) tok\/s, (\w+)/) else { return nil }
        self.id = id; prompt = Int(m.1) ?? 0; cached = Int(m.2) ?? 0; prefill = Double(m.3) ?? 0
        tokens = Int(m.4) ?? 0; speed = Double(m.5) ?? 0; end = String(m.6)
    }
}

nonisolated struct ModelProcess: Identifiable, Equatable, Sendable {
    let pid: pid_t, name: String, args: String
    var id: pid_t { pid }
    static let names: Set = ["metalmoe_server", "metalmoe_agent", "metalmoe_image", "gpu_bench", "ppl", "expert_stats", "llama-server", "llama-cli", "llama-bench"]
    /// from `ps -axo pid=,args=`; workers belong to their server, an agent with --url loads no model, nor do self-tests
    static func parse(_ ps: String) -> [ModelProcess] {
        ps.split(separator: "\n").compactMap { l in
            let t = l.drop { $0 == " " }
            guard let sp = t.firstIndex(of: " "), let pid = pid_t(t[..<sp]) else { return nil }
            let args = String(t[t.index(after: sp)...])
            // the path may hold blanks: the program's name is what ends at a blank or at the end, after a slash or at the start
            guard let n = names.first(where: { n in args == n || args.hasPrefix(n + " ") || args.firstRange(of: "/" + n).map { r in
                r.upperBound == args.endIndex || args[r.upperBound] == " " } == true && !args.hasPrefix("/bin/") && !args.hasPrefix("/usr/bin/") }) else { return nil }
            if args.contains(" --worker") || args.contains(" --selftest") || (n == "metalmoe_agent" && args.contains(" --url")) { return nil }
            return ModelProcess(pid: pid, name: n, args: args)
        }
    }
    func value(_ flag: String) -> String? {
        let w = args.split(separator: " "); guard let i = w.lastIndex(of: Substring(flag)), i + 1 < w.count else { return nil }
        return String(w[i + 1])
    }
}

@Observable final class Engine {
    enum State: Equatable { case stopped, starting, running, stopping, failed(String) }
    private(set) var state = State.stopped
    private(set) var mode = ""
    private(set) var pid: pid_t = 0
    private(set) var port = 8090
    private(set) var context = 65536
    private(set) var outside = false              // started by tools/cc.sh, a terminal or an earlier run of the app
    private(set) var launched: Launch?
    private(set) var log: [String] = []
    private(set) var requests: [Request] = []
    private(set) var others: [ModelProcess] = []  // other programs with a model in memory
    private(set) var available = 0.0              // GB of memory that a model can take
    var family: Family? { families.first { mode == $0.id || mode == $0.id + "-ablated" } ?? launched?.family }
    var active: Bool { state == .starting || state == .running || state == .stopping }
    var title: String {
        switch state {
        case .stopped: "Engine off"
        case .starting: "Loading \(family?.name ?? mode)…"
        case .running: (family?.name ?? mode) + (mode.hasSuffix("-ablated") ? " (edited)" : "")
        case .stopping: "Stopping…"
        case .failed: "Engine stopped"
        }
    }
    var color: Color { switch state { case .running: .green; case .starting, .stopping: .orange; case .failed: .red; case .stopped: .secondary } }

    private var process: Process?
    private var tail: Tail?
    private var timer: Timer?
    private var scanning = false
    private var count = 0

    func watch() {
        guard timer == nil else { return }
        timer = Timer.scheduledTimer(withTimeInterval: 1, repeats: true) { _ in MainActor.assumeIsolated { self.tick() } }
        tick()
    }
    private func tick() {
        for l in tail?.lines() ?? [] { read(l) }
        count += 1
        guard !scanning, count % 3 == 1 else { return }
        scanning = true
        Task { await scan(); scanning = false }
    }
    func read(_ l: String) {
        log.append(l); if log.count > 2000 { log.removeFirst(500) }
        if let r = Request(l, id: (requests.last?.id ?? 0) + 1) { requests.append(r); if requests.count > 200 { requests.removeFirst(50) } }
        if state == .starting, l.hasPrefix("listening on") { if let m = l.firstMatch(of: /n_ctx (\d+)/), let n = Int(m.1) { context = n }; state = .running }
    }
    func scan() async {
        let before = pid, ps = await run(["ps", "-axo", "pid=,args="])
        available = freeMemory()
        guard ps.status == 0, before == pid else { return }   // it changed meanwhile: next time
        let all = ModelProcess.parse(ps.text)
        others = all.filter { $0.pid != pid }
        if process != nil { return }                          // ours: its end is told by the process itself
        if outside, !all.contains(where: { $0.pid == pid }) { ended(nil) }
        if !active, let s = all.first(where: { $0.name == "metalmoe_server" }) { attach(s) }
        if outside, state == .starting, await answers(port) { if let n = await serverContext(port) { context = n }; state = .running }
    }
    private func attach(_ s: ModelProcess) {
        let f = (try? String(contentsOf: Paths.pidFile, encoding: .utf8))?.split(whereSeparator: \.isWhitespace) ?? []
        pid = s.pid; outside = true; launched = nil; log = []; requests = []; tail = nil
        port = s.value("-p").flatMap { Int($0) } ?? 8090; context = s.value("-c").flatMap { Int($0) } ?? 65536
        others.removeAll { $0.pid == pid }
        if f.count == 2, pid_t(f[0]) == pid { mode = String(f[1]); tail = Tail(Paths.log(mode), last: 60_000) }
        else { mode = families.first { f in f.file(.model).map { s.args.contains($0.local) } ?? false }?.id ?? "a model" }
        state = .starting
    }
    func missing(_ l: Launch) -> String? {
        let fm = FileManager.default
        if !fm.isExecutableFile(atPath: Paths.build("metalmoe_server")) { return "The engine is not built yet: open Tools and choose Build." }
        let parts = l.own ? [l.file] : l.family.files.filter { $0.role == .model }.map(\.local)
        if let f = parts.first(where: { !fm.fileExists(atPath: Paths.models.appending(path: $0).path) }) { return "\(f) is not in the models folder: download it in Models." }
        if l.options.edit, let f = Launch.editFile(l.family), !fm.fileExists(atPath: Paths.models.appending(path: f).path) { return "The edit file \(f) is missing: download it in Models." }
        return nil
    }
    func start(_ l: Launch) async {
        guard !active else { return }
        if let m = missing(l) { state = .failed(m); return }
        state = .starting; mode = l.mode; launched = l; port = l.port; context = l.options.context; outside = false; log = []; requests = []
        // not from the last look: a model started in a terminal a second ago counts
        let ps = await run(["ps", "-axo", "pid=,args="])
        guard state == .starting else { return }
        if ps.status != 0 { state = .failed("Cannot list the running programs, so another model could be in memory: \(ps.text)"); return }
        if let o = ModelProcess.parse(ps.text).first { state = .failed("\(o.name) (process \(o.pid)) already has a model in memory. Two do not fit: stop it first."); return }
        do {
            try FileManager.default.createDirectory(at: Paths.cache, withIntermediateDirectories: true)
            let p = Process(), url = Paths.log(mode)
            p.executableURL = URL(fileURLWithPath: Paths.build("metalmoe_server")); p.currentDirectoryURL = Paths.repo
            p.arguments = l.arguments { FileManager.default.fileExists(atPath: Paths.models.appending(path: $0).path) }
            p.environment = try cleanEnvironment().merging(l.environment) { $1 }.merging(["METALMOE_KEY": serverKey()]) { $1 }
            let fd = open(url.path, O_WRONLY | O_CREAT | O_APPEND | O_CLOEXEC, 0o600)
            guard fd >= 0 else { throw Failure("cannot write \(url.path)") }
            let h = FileHandle(fileDescriptor: fd, closeOnDealloc: true)
            p.standardOutput = h; p.standardError = h; p.standardInput = FileHandle.nullDevice
            tail = Tail(url)
            p.terminationHandler = { p in
                let st = p.terminationStatus, id = p.processIdentifier
                DispatchQueue.main.async { if self.pid == id { self.ended(st) } }
            }
            try p.run()
            process = p; pid = p.processIdentifier
            try? "\(pid) \(mode)\n".write(to: Paths.pidFile, atomically: true, encoding: .utf8)
        } catch { state = .failed(error.localizedDescription) }
    }
    private func ended(_ status: Int32?) {
        for l in tail?.lines() ?? [] { read(l) }
        let asked = state == .stopping
        process = nil; pid = 0; outside = false; tail = nil
        state = asked || status == nil ? .stopped : .failed((["The server ended (status \(status!))."] + log.suffix(3)).joined(separator: "\n"))
    }
    func stop() {
        guard active, pid > 0 else { return }
        state = .stopping; kill(pid, SIGTERM)
    }
    /// for quitting: true when it has ended
    func stopAndWait(_ seconds: Double) async -> Bool {
        stop()
        for _ in 0..<Int(seconds * 10) where pid > 0 {
            if kill(pid, 0) != 0 { return true }
            try? await Task.sleep(for: .milliseconds(100))
        }
        return pid == 0
    }
}

@concurrent nonisolated func answers(_ port: Int) async -> Bool {   // the server opens its port after the model has loaded
    let s = socket(AF_INET, SOCK_STREAM, 0); guard s >= 0 else { return false }
    defer { close(s) }
    var a = sockaddr_in(); a.sin_family = sa_family_t(AF_INET); a.sin_port = in_port_t(truncatingIfNeeded: port).bigEndian; a.sin_addr.s_addr = inet_addr("127.0.0.1")
    return withUnsafePointer(to: &a) { $0.withMemoryRebound(to: sockaddr.self, capacity: 1) { connect(s, $0, socklen_t(MemoryLayout<sockaddr_in>.size)) } } == 0
}
/// the context the server runs with; nil from a server that does not say
@concurrent nonisolated func serverContext(_ port: Int) async -> Int? {
    var r = URLRequest(url: URL(string: "http://127.0.0.1:\(port)/")!, timeoutInterval: 10)
    guard let key = try? String(contentsOf: Paths.key, encoding: .utf8) else { return nil }
    r.setValue(key.trimmingCharacters(in: .whitespacesAndNewlines), forHTTPHeaderField: "x-api-key")
    guard let (d, _) = try? await URLSession.shared.data(for: r), let j = try? JSONSerialization.jsonObject(with: d) as? [String: Any] else { return nil }
    return j["n_ctx"] as? Int
}
/// free, file and purgeable pages, as the engine counts them for its expert cache
nonisolated func freeMemory() -> Double {
    var v = vm_statistics64(), n = mach_msg_type_number_t(MemoryLayout<vm_statistics64>.size / MemoryLayout<integer_t>.size)
    let r = withUnsafeMutablePointer(to: &v) { $0.withMemoryRebound(to: integer_t.self, capacity: Int(n)) { host_statistics64(mach_host_self(), HOST_VM_INFO64, $0, &n) } }
    return r == KERN_SUCCESS ? Double(UInt64(v.free_count) + UInt64(v.external_page_count) + UInt64(v.purgeable_count)) * Double(getpagesize()) / 1e9 : 0
}
