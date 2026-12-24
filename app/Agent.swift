// A coding session: metalmoe_agent --json in the project's folder (the protocol is described in tools/agent/jsonui.c).
import AppKit
import SwiftUI

struct Entry: Identifiable, Equatable { let id: Int; let kind: String, depth: Int; var text: String; var tool: String? = nil, input = "" }
struct Todo: Equatable { let text: String, status: String }
struct Ask: Equatable { let id: Int, title: String, body: String, options: [String] }
struct Command: Equatable { let name: String, desc: String }

/// A session on disk. The file can hold pictures, so only its start is read.
struct Saved: Identifiable, Equatable {
    let id: String, cwd: String, title: String, updated: Date, url: URL
    static func list(_ root: URL = Paths.agent.appending(path: "sessions")) -> [Saved] {
        let fm = FileManager.default
        var out: [Saved] = []
        for d in (try? fm.contentsOfDirectory(at: root, includingPropertiesForKeys: nil)) ?? [] {
            for f in (try? fm.contentsOfDirectory(at: d, includingPropertiesForKeys: [.contentModificationDateKey])) ?? [] where f.pathExtension == "json" {
                guard let h = try? FileHandle(forReadingFrom: f) else { continue }
                defer { try? h.close() }
                if let s = head((try? h.read(upToCount: 8192)) ?? Data(), f) { out.append(s) }
            }
        }
        return out.sorted { $0.updated > $1.updated }
    }
    static func head(_ d: Data, _ url: URL) -> Saved? {
        guard let r = d.range(of: Data(", \"messages\": ".utf8)), let j = parseJSON(d[..<r.lowerBound] + Data("}".utf8)), let id = j["id"] as? String, let cwd = j["cwd"] as? String else { return nil }
        return Saved(id: id, cwd: cwd, title: j["title"] as? String ?? "", updated: Date(timeIntervalSince1970: j["updated"] as? Double ?? 0), url: url)
    }
}

@Observable final class AgentSession: Identifiable {
    let id = UUID(), project: URL
    private(set) var session: String?             // its id on disk
    private(set) var entries: [Entry] = []
    private(set) var todos: [Todo] = []
    private(set) var ask: Ask?
    private(set) var busy: String?
    private(set) var waiting = false
    private(set) var queued: [String] = []
    private(set) var commands: [Command] = []
    private(set) var files: [String] = []
    private(set) var used = 0
    private(set) var window = 0
    private(set) var speed = 0.0
    private(set) var turn = 0.0
    private(set) var branch = ""
    private(set) var mode = ""
    private(set) var running = false
    private(set) var problem: String?
    private(set) var url = ""
    private(set) var context = 0
    var draft = ""
    var calls: (String) -> Void = { _ in }   // the user is needed: a question, the end of a reply
    private var sent = false
    var title: String { entries.first { $0.kind == "user" }.map { String($0.text.prefix(60)) } ?? savedTitle ?? "New session" }
    private var savedTitle: String?
    private var process: Process?
    private var input: FileHandle?
    private var lines = Lines()
    private var errors = ""
    private var nextID = 0
    private var run = 0
    private let writer = DispatchQueue(label: "agent.stdin")

    init(_ project: URL, resume: Saved? = nil) { self.project = project; session = resume?.id; savedTitle = resume?.title }

    /// on a running engine; goes on from the session on disk when there is one
    func start(port: Int, context: Int, mode: String?) {
        guard !running else { return }
        url = "http://127.0.0.1:\(port)"; self.context = context
        var a = ["--json", "--url", url]
        if let mode, !mode.isEmpty { a += ["--permission-mode", mode] }
        if let session, !entries.isEmpty || savedTitle != nil { a += ["-r", session] }
        launch(Paths.build("metalmoe_agent"), a)
    }
    func launch(_ program: String, _ args: [String]) {
        let p = Process(), i = Pipe(), o = Pipe(), e = Pipe()
        p.executableURL = URL(fileURLWithPath: program); p.arguments = args; p.currentDirectoryURL = project
        p.standardInput = i; p.standardOutput = o; p.standardError = e
        do { p.environment = try cleanEnvironment().merging(["METALMOE_KEY": serverKey(), "CLAUDE_CODE_MAX_CONTEXT_TOKENS": "\(context)"]) { $1 } } catch { problem = error.localizedDescription; return }
        _ = fcntl(i.fileHandleForWriting.fileDescriptor, F_SETNOSIGPIPE, 1)
        run += 1; let now = run
        entries = []; lines = Lines(); errors = ""; problem = nil; busy = "Starting"; ask = nil; waiting = false; queued = []; todos = []
        o.fileHandleForReading.readabilityHandler = { h in
            let d = h.availableData
            if d.isEmpty { h.readabilityHandler = nil }
            DispatchQueue.main.async { if self.run == now { d.isEmpty ? self.ended(p) : self.receive(d) } }
        }
        e.fileHandleForReading.readabilityHandler = { h in
            let d = h.availableData
            if d.isEmpty { h.readabilityHandler = nil; return }
            DispatchQueue.main.async { if self.run == now { self.errors = String((self.errors + String(decoding: d, as: UTF8.self)).suffix(2000)) } }
        }
        do { try p.run(); process = p; input = i.fileHandleForWriting; running = true } catch { problem = error.localizedDescription; busy = nil }
    }
    private func ended(_ p: Process) {
        running = false; busy = nil; ask = nil; waiting = false; input = nil; process = nil
        guard !said_bye else { said_bye = false; return }
        problem = "The agent has ended. " + (errors.isEmpty ? entries.last { $0.kind == "error" }?.text ?? "" : errors)
    }
    private var said_bye = false

    // ---- events
    func receive(_ d: Data) {
        lines.add(d).forEach(event)
    }
    func event(_ j: JSON) {
        let i = j["i"] as? Int ?? -1, text = j["text"] as? String
        switch j["ev"] as? String {
        case "hello":
            session = j["session"] as? String; window = j["ctx"] as? Int ?? 0; mode = j["mode"] as? String ?? ""
            commands = (j["commands"] as? [JSON] ?? []).compactMap { c in (c["name"] as? String).map { Command(name: $0, desc: c["desc"] as? String ?? "") } }
            busy = nil; send(["op": "files"])
        case "add":
            ask = nil; nextID += 1
            entries.append(Entry(id: nextID, kind: j["kind"] as? String ?? "info", depth: j["depth"] as? Int ?? 0, text: text ?? ""))
        case "tool" where entries.indices.contains(i):
            entries[i].tool = j["name"] as? String
            if let x = j["input"], let d = try? JSONSerialization.data(withJSONObject: x, options: [.prettyPrinted, .sortedKeys, .withoutEscapingSlashes]) { entries[i].input = String(decoding: d, as: UTF8.self) }
        case "append" where entries.indices.contains(i): entries[i].text += text ?? ""
        case "set" where entries.indices.contains(i): entries[i].text = text ?? ""
        case "busy": busy = j["label"] as? String; ask = nil; if busy != nil { waiting = false }
        case "context": if let n = j["used"] as? Int, n > 0 || entries.isEmpty { used = n }   // 0 after an interrupted turn: not known
        case "stats":
            if let v = j["tok_s"] as? Double { speed = v }
            if let v = j["turn_s"] as? Double { turn = v }
            if let v = j["branch"] as? String { branch = v }
        case "todos": todos = (j["todos"] as? [JSON] ?? []).map { Todo(text: $0["content"] as? String ?? "", status: $0["status"] as? String ?? "") }
        case "ask": ask = Ask(id: j["id"] as? Int ?? 0, title: j["title"] as? String ?? "", body: j["body"] as? String ?? "", options: j["options"] as? [String] ?? []); calls(ask!.title)
        case "input":
            waiting = true; busy = nil; ask = nil; if let text { draft = text }
            if sent { sent = false; calls(entries.last { $0.kind == "text" }.map { String($0.text.prefix(120)) } ?? "The reply has ended.") }
        case "queued": queued = j["texts"] as? [String] ?? []; if let b = j["back"] as? String { draft = b }
        case "mode": mode = j["mode"] as? String ?? mode
        case "session": session = j["session"] as? String
        case "clear": entries = []; todos = []; ask = nil
        case "files": files = j["files"] as? [String] ?? []
        case "bye": said_bye = true; session = j["session"] as? String ?? session
        default: break
        }
    }

    // ---- operations
    func send(_ op: JSON) {
        guard let h = input, let d = try? JSONSerialization.data(withJSONObject: op) else { return }
        writer.async { try? h.write(contentsOf: d + Data([10])) }   // not here: the agent may be writing a long line itself
    }
    func submit() {
        let t = draft.trimmingCharacters(in: .whitespacesAndNewlines); guard !t.isEmpty, running else { return }
        draft = ""; sent = true; send(["op": "prompt", "text": t])
    }
    func choose(_ option: Int) { if let a = ask { send(["op": "choose", "id": a.id, "option": option]); ask = nil } }
    func quit() { send(["op": "quit"]); let h = input; input = nil; writer.async { try? h?.close() } }

    // ---- what can complete the word being typed
    var suggestions: [Command] {
        if draft.hasPrefix("/"), !draft.contains(where: \.isWhitespace) { return commands.filter { $0.name.hasPrefix(draft) && $0.name != draft } }
        guard let w = draft.split(omittingEmptySubsequences: false, whereSeparator: \.isWhitespace).last, w.hasPrefix("@") else { return [] }
        let q = w.dropFirst().lowercased()
        return files.lazy.filter { q.isEmpty || $0.lowercased().contains(q) }.filter { "@" + $0 != w }.prefix(8).map { Command(name: "@" + $0, desc: "") }
    }
    func accept(_ c: Command) {
        guard let w = draft.split(omittingEmptySubsequences: false, whereSeparator: \.isWhitespace).last else { return }
        let n = c.name.contains(" ") ? "@\"\(c.name.dropFirst())\"" : c.name
        draft = String(draft.dropLast(w.count)) + n + " "
    }
    func attach(_ urls: [URL]) {
        let root = project.resolvingSymlinksInPath().path + "/"
        for u in urls {
            let p = u.resolvingSymlinksInPath().path, inside = p.hasPrefix(root)
            draft += (draft.isEmpty || draft.last!.isWhitespace ? "" : " ") + (inside ? "@\"\(p.dropFirst(root.count))\" " : "\"\(p)\" ")
        }
    }
    func pastePicture() {   // where the terminal agent keeps them
        guard let i = NSImage(pasteboard: .general), let t = i.tiffRepresentation, let png = NSBitmapImageRep(data: t)?.representation(using: .png, properties: [:]) else { NSSound.beep(); return }
        let d = Paths.agent.appending(path: "paste"), f = d.appending(path: "app-\(Int(Date().timeIntervalSince1970 * 1000)).png")
        do { try FileManager.default.createDirectory(at: d, withIntermediateDirectories: true); try png.write(to: f); attach([f]) } catch { problem = error.localizedDescription }
    }
}
