// The models folder: what is there, downloads that resume, checksums, removal.
import AppKit
import CryptoKit
import SwiftUI

/// Another GGUF of the models folder that the engine can run.
nonisolated struct LocalModel: Identifiable, Equatable, Sendable { let file: String, family: String?, arch: String, bytes: Int64; var id: String { file } }

@Observable final class Library {
    enum Check: Equatable { case running, good(extra: Int64), bad, failed(String) }
    private(set) var sizes: [String: Int64] = [:]
    private(set) var others: [LocalModel] = []
    private(set) var free: Int64 = 0
    private(set) var downloads: [String: Download] = [:]
    var checks: [String: Check] = [:]
    var error: String?
    var root: URL { fixedRoot ?? Paths.models }
    private let fixedRoot: URL?, hub: URL?   // hf's own folder; nil: not looked at
    init(root: URL? = nil, hub: URL? = nil) { fixedRoot = root; self.hub = hub }
    /// where hf download puts what it fetches without --local-dir
    nonisolated static var defaultHub: URL {
        let e = ProcessInfo.processInfo.environment
        if let p = e["HF_HUB_CACHE"] { return URL(fileURLWithPath: p) }
        return (e["HF_HOME"].map { URL(fileURLWithPath: $0) } ?? FileManager.default.homeDirectoryForCurrentUser.appending(path: ".cache/huggingface")).appending(path: "hub")
    }
    /// names taken away in Models: they stay away although hf still has them
    private var ignoredFile: URL { root.appending(path: ".ignored") }
    private var ignored: Set<String> {
        get { Set(((try? String(contentsOf: ignoredFile, encoding: .utf8)) ?? "").split(separator: "\n").map(String.init)) }
        set { try? newValue.sorted().joined(separator: "\n").write(to: ignoredFile, atomically: true, encoding: .utf8) }
    }

    func has(_ f: ModelFile) -> Bool { sizes[f.local] != nil }
    var drawing: [ModelFile] { (pictureVersions + [flux3]).filter { sizes[$0.local] == $0.bytes } }
    func missing(_ f: Family) -> [ModelFile] { f.files.filter { !has($0) && !(f.id == pictureModel.id && $0.role == .model && !drawing.isEmpty) } }
    func ready(_ f: Family) -> Bool { f.id == pictureModel.id ? missing(f).isEmpty && !drawing.isEmpty : f.files.allSatisfy { $0.role != .model || has($0) } }

    func refresh() async {
        if let hub { do { try link(await Library.scan(hub).filter { !ignored.contains($0.1) }) } catch { self.error = error.localizedDescription } }
        let names = ((try? FileManager.default.contentsOfDirectory(atPath: root.path)) ?? []).filter { !$0.hasPrefix(".") && !$0.hasSuffix(".part") }
        var s: [String: Int64] = [:]
        for n in names { if let b = fileSize(root.appending(path: n)) { s[n] = b } }
        if flux3Words.allSatisfy({ fileSize(root.appending(path: $0.0)) == $0.1 }), let b = fileSize(root.appending(path: flux3.local)) { s[flux3.local] = b }
        sizes = s; free = freeDisk(root)
        let known = Set(catalogue.flatMap(\.files).map(\.local))
        var o: [LocalModel] = []
        for n in names.sorted() where n.hasSuffix(".gguf") && !known.contains(n) && s[n] != nil {
            if let old = others.first(where: { $0.file == n && $0.bytes == s[n] }) { o.append(old); continue }
            let d = await run([Paths.build("gguf_dump"), root.appending(path: n).path]).text
            let arch = Library.architecture(d)
            // drafters have their family's architecture, shadow experts are no model: told by their names
            let part = ["mtp-", "dflash-", "shadow-"].contains { n.hasPrefix($0) }
            o.append(LocalModel(file: n, family: part ? nil : families.first { $0.arch == arch }?.id, arch: part ? "part of a model" : arch ?? "not recognized", bytes: s[n]!))
        }
        others = o
    }
    nonisolated static func architecture(_ dump: String) -> String? {
        dump.firstMatch(of: /general\.architecture\W+(?:str(?:ing)?\W+)?([a-z0-9_\-]+)/).map { String($0.1) }
    }

    // ---- downloads
    /// "https://huggingface.co/owner/repo/resolve/main/file.gguf" (or blob/), or owner/repo/file.gguf
    nonisolated static func parse(_ s: String) -> ModelFile? {
        var t = s.trimmingCharacters(in: .whitespacesAndNewlines)
        for p in ["https://", "http://", "huggingface.co/"] where t.hasPrefix(p) { t.removeFirst(p.count) }
        var w = t.split(separator: "?")[0..<min(1, t.split(separator: "?").count)].first?.split(separator: "/").map(String.init) ?? []
        if w.count > 4, ["resolve", "blob"].contains(w[2]), w[3] == "main" { w.removeSubrange(2...3) }
        let ok = CharacterSet.alphanumerics.union(CharacterSet(charactersIn: "-_."))
        guard w.count >= 3, w.allSatisfy({ !$0.hasPrefix(".") && $0.unicodeScalars.allSatisfy(ok.contains) }), let n = w.last, n.hasSuffix(".gguf") || n.hasSuffix(".safetensors") else { return nil }
        return ModelFile(role: .model, repo: w[0] + "/" + w[1], path: w[2...].joined(separator: "/"), local: n, bytes: 0, sha: "")
    }
    func download(_ f: ModelFile) {
        guard downloads[f.local]?.active != true, !has(f) else { return }
        let part = root.appending(path: f.local + ".part"), have = fileSize(part) ?? 0
        guard freeDisk(root) > f.bytes - have + 2_000_000_000 else { error = "\(f.local) needs \(gb(f.bytes - have)), and the disk has \(gb(freeDisk(root))) free."; return }
        do { try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true) } catch { self.error = error.localizedDescription; return }
        let d = Download(f, part: part)
        downloads[f.local] = d
        d.start { [weak self] in
            guard let self else { return }
            do {
                try FileManager.default.moveItem(at: part, to: root.appending(path: f.local))
                downloads[f.local] = nil
                if f.local.hasSuffix(".pt") {   // Inkling's edit is published for PyTorch
                    let out = root.appending(path: "inkling-uncensored-edit.safetensors")
                    if !FileManager.default.fileExists(atPath: out.path) {
                        let r = await run(["python3", Paths.repo.appending(path: "tools/ink2_edit.py").path, root.appending(path: f.local).path, out.path], timeout: 60)
                        if r.status != 0 { error = "The edit was downloaded but not converted: \(r.text)" }
                    }
                }
            } catch { self.error = error.localizedDescription }
            await refresh()
        }
    }
    func pause(_ f: String) { downloads[f]?.pause() }
    func discard(_ f: String) {   // the app's own unfinished file
        downloads[f]?.pause(); downloads[f] = nil
        try? FileManager.default.removeItem(at: root.appending(path: f + ".part"))
    }
    /// unfinished files of an earlier run of the app
    func unfinished(_ f: ModelFile) -> Int64? { downloads[f.local] == nil ? fileSize(root.appending(path: f.local + ".part")) : nil }
    var downloading: Bool { downloads.values.contains { $0.active } }

    // ---- files
    /// a file, or a folder as hf download leaves it: what the engine can use is linked, a model of tens of GB is not copied
    func add(_ u: URL) async {
        do {
            let found = Library.usable(u)
            guard !found.isEmpty else { throw Failure("Nothing the engine can run is there: it needs GGUF files, or the files of the picture model.") }
            ignored.subtract(found.map(\.1))
            try link(found)
        } catch { self.error = error.localizedDescription }
        await refresh()
    }
    private func link(_ found: [(URL, String)]) throws {
        for (file, name) in found {
            let to = root.appending(path: name)
            if FileManager.default.fileExists(atPath: to.path) { continue }   // follows a link
            try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
            if (try? FileManager.default.destinationOfSymbolicLink(atPath: to.path)) != nil { try FileManager.default.removeItem(at: to) }   // a link to what is gone, such as an older revision
            try FileManager.default.createSymbolicLink(at: to, withDestinationURL: file)
        }
    }
    @concurrent nonisolated static func scan(_ u: URL) async -> [(URL, String)] { usable(u) }
    /// the files to link and the names they take: GGUF files, and the catalogue's under the name they have where published
    nonisolated static func usable(_ u: URL) -> [(URL, String)] {
        var folder: ObjCBool = false
        _ = FileManager.default.fileExists(atPath: u.path, isDirectory: &folder)
        // shortcut: walked on the main thread; move it off if someone picks a folder of very many files
        let all = folder.boolValue ? (FileManager.default.enumerator(at: u, includingPropertiesForKeys: nil, options: .skipsHiddenFiles)?.allObjects as? [URL] ?? []) : [u]
        return all.compactMap { f in
            if let k = catalogue.flatMap(\.files).first(where: { (f.path.hasSuffix("/" + $0.path) || f.lastPathComponent == $0.local) && fileSize(f) == $0.bytes }) { return (f, k.local) }
            return f.pathExtension == "gguf" ? (f, f.lastPathComponent) : nil
        }
    }
    func trash(_ names: [String]) async {
        for n in names where sizes[n] != nil {
            if hub != nil, (try? FileManager.default.destinationOfSymbolicLink(atPath: root.appending(path: n).path)) != nil { ignored.insert(n) }
            do { try FileManager.default.trashItem(at: root.appending(path: n), resultingItemURL: nil) } catch { self.error = error.localizedDescription }
            checks[n] = nil
        }
        await refresh()
    }
    func verify(_ f: ModelFile) async {
        guard checks[f.local] != .running, !f.sha.isEmpty else { return }
        checks[f.local] = .running
        let u = root.appending(path: f.local)
        do {
            let h = try await sha256(u, first: f.bytes)
            checks[f.local] = h == f.sha ? .good(extra: (fileSize(u) ?? 0) - f.bytes) : .bad
        } catch { checks[f.local] = .failed(error.localizedDescription) }
    }
}

/// of the first n bytes: a file can be longer than the published one and still hold it whole
@concurrent nonisolated func sha256(_ u: URL, first n: Int64) async throws -> String {
    let h = try FileHandle(forReadingFrom: u); defer { try? h.close() }
    _ = fcntl(h.fileDescriptor, F_NOCACHE, 1)   // 30 GB must not push everything else out of memory
    var s = SHA256(), left = n
    while left > 0 {
        let d: Data? = try autoreleasepool { try h.read(upToCount: Int(min(left, 8 << 20))) }
        guard let d, !d.isEmpty else { break }
        s.update(data: d); left -= Int64(d.count)
    }
    return s.finalize().map { String(format: "%02x", $0) }.joined()
}

/// One file into <name>.part, going on from what is there; checked against its SHA-256 before it gets its name.
@Observable final class Download: Identifiable {
    enum Phase: Equatable { case loading, checking, paused, failed(String) }
    let file: ModelFile, part: URL
    private(set) var phase = Phase.loading
    private(set) var done: Int64 = 0
    private(set) var total: Int64
    private(set) var speed = 0.0
    var active: Bool { phase == .loading || phase == .checking }
    private var task: URLSessionDataTask?
    private var session: URLSession?
    private var last = (Date(), Int64(0))
    init(_ f: ModelFile, part: URL) { file = f; self.part = part; total = f.bytes }

    func start(from url: URL? = nil, then finished: @escaping @MainActor () async -> Void) {
        let have = fileSize(part) ?? 0
        done = have; last = (Date(), have); phase = .loading
        let sink = Sink(part) { n, all in
            DispatchQueue.main.async {
                guard self.phase == .loading else { return }
                self.done = n; if all > 0 { self.total = all }
                let t = Date().timeIntervalSince(self.last.0)
                if t > 1 { self.speed = Double(n - self.last.1) / t; self.last = (Date(), n) }
            }
        } end: { err in
            DispatchQueue.main.async {
                self.session?.finishTasksAndInvalidate(); self.session = nil
                guard self.phase == .loading else { return }
                if let err { self.phase = .failed(err); return }
                self.phase = .checking
                Task {
                    let n = fileSize(self.part) ?? 0
                    if !self.file.sha.isEmpty, (try? await sha256(self.part, first: Int64.max)) != self.file.sha {
                        try? FileManager.default.removeItem(at: self.part)   // going on from it would never end well
                        self.phase = .failed("The file did not match its checksum and was discarded: download it again."); return
                    }
                    self.done = n
                    await finished()
                }
            }
        }
        let c = URLSessionConfiguration.ephemeral; c.httpAdditionalHeaders = ["User-Agent": "generic-client"]; c.timeoutIntervalForRequest = 60; c.timeoutIntervalForResource = 7 * 86400
        let q = OperationQueue(); q.maxConcurrentOperationCount = 1
        let s = URLSession(configuration: c, delegate: sink, delegateQueue: q)
        var r = URLRequest(url: url ?? file.url)
        if have > 0 { r.setValue("bytes=\(have)-", forHTTPHeaderField: "Range") }
        session = s; task = s.dataTask(with: r); task?.resume()
    }
    func pause() { guard phase == .loading else { return }; phase = .paused; speed = 0; task?.cancel() }
}

/// Writes what arrives; all its calls come one after the other on the session's queue.
nonisolated final class Sink: NSObject, URLSessionDataDelegate, @unchecked Sendable {
    private let part: URL, progress: @Sendable (Int64, Int64) -> Void, end: @Sendable (String?) -> Void
    private var file: FileHandle?, n: Int64 = 0, all: Int64 = 0, told = Date.distantPast, problem: String?
    init(_ p: URL, progress: @escaping @Sendable (Int64, Int64) -> Void, end: @escaping @Sendable (String?) -> Void) { part = p; self.progress = progress; self.end = end }

    func urlSession(_ s: URLSession, dataTask: URLSessionDataTask, didReceive r: URLResponse) async -> URLSession.ResponseDisposition {
        let st = (r as? HTTPURLResponse)?.statusCode ?? 0
        if st == 416 { return .cancel }   // nothing left to send: the checksum decides
        guard st == 200 || st == 206 else { problem = st == 401 || st == 403 ? "This model asks for a Hugging Face account: download it in the browser and add the file." : "The site answered \(st)."; return .cancel }
        do {
            if !FileManager.default.fileExists(atPath: part.path) { FileManager.default.createFile(atPath: part.path, contents: nil) }
            let h = try FileHandle(forWritingTo: part)
            if st == 200 { try h.truncate(atOffset: 0) }   // it starts over
            n = Int64(try h.seekToEnd()); file = h
            all = r.expectedContentLength > 0 ? n + r.expectedContentLength : 0
            return .allow
        } catch { problem = error.localizedDescription; return .cancel }
    }
    func urlSession(_ s: URLSession, dataTask: URLSessionDataTask, didReceive d: Data) {
        do { try file?.write(contentsOf: d); n += Int64(d.count) } catch { problem = error.localizedDescription; dataTask.cancel(); return }
        if Date().timeIntervalSince(told) > 0.25 { told = Date(); progress(n, all) }
    }
    func urlSession(_ s: URLSession, task: URLSessionTask, didCompleteWithError e: Error?) {
        try? file?.close(); file = nil
        let st = (task.response as? HTTPURLResponse)?.statusCode
        end(problem ?? (st == 416 ? nil : e?.localizedDescription))
    }
}
