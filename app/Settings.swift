// The terminal agent's settings: ~/.metalmoe for the user, .metalmoe in a project.
import SwiftUI

/// A settings.json. What the app does not know is kept; it is not written over a file that changed on disk or does not parse.
@Observable final class SettingsFile {
    let url: URL
    var json: JSON = [:]; private(set) var error: String?
    var broken = false
    private var original: Data?
    init(_ u: URL) { url = u; load() }
    func load() {
        original = try? Data(contentsOf: url); error = nil; broken = false; json = [:]
        if let d = original, !d.isEmpty { if let j = parseJSON(d) { json = j } else { broken = true; error = "This file is not valid JSON: correct it in Raw File." } }
    }
    var text: String { broken ? String(decoding: original ?? Data(), as: UTF8.self) : (try? SettingsFile.data(json)).map { String(decoding: $0, as: UTF8.self) } ?? "" }
    static func data(_ j: JSON) throws -> Data { try JSONSerialization.data(withJSONObject: j, options: [.prettyPrinted, .sortedKeys, .withoutEscapingSlashes]) + Data("\n".utf8) }
    func set(_ change: (inout JSON) -> Void) { guard !broken else { return }; var j = json; change(&j); write(j) }
    func setText(_ s: String) { guard let j = parseJSON(Data(s.utf8)) else { error = "Not saved: this is not a JSON object."; return }; write(j) }
    private func write(_ j: JSON) {
        do {
            guard (try? Data(contentsOf: url)) == original else { load(); throw Failure("The file was changed by another program. It was read again: repeat your change.") }
            let d = try SettingsFile.data(j)
            try FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
            let to = url.resolvingSymlinksInPath(), mode = (try? FileManager.default.attributesOfItem(atPath: to.path))?[.posixPermissions] ?? 0o600   // it can hold tokens of MCP servers
            try d.write(to: to, options: .atomic); try FileManager.default.setAttributes([.posixPermissions: mode], ofItemAtPath: to.path)
            json = j; original = d; error = nil; broken = false
        } catch { self.error = error.localizedDescription }
    }
    // ---- the parts with a form
    func rules(_ k: String) -> [String] { (json["permissions"] as? JSON)?[k] as? [String] ?? [] }
    func setRules(_ k: String, _ v: [String]) { set { var p = $0["permissions"] as? JSON ?? [:]; p[k] = v.isEmpty ? nil : v; $0["permissions"] = p.isEmpty ? nil : p } }
    var defaultMode: String { get { (json["permissions"] as? JSON)?["defaultMode"] as? String ?? "" } set { set { var p = $0["permissions"] as? JSON ?? [:]; p["defaultMode"] = newValue.isEmpty ? nil : newValue; $0["permissions"] = p.isEmpty ? nil : p } } }
    func table(_ k: String) -> JSON { json[k] as? JSON ?? [:] }
    func setEntry(_ k: String, _ name: String, _ v: Any?) { set { var t = $0[k] as? JSON ?? [:]; t[name] = v; $0[k] = t.isEmpty ? nil : t } }
    struct Hook: Identifiable { let event: String, group: Int, index: Int, matcher: String, command: String; var id: String { "\(event) \(group) \(index)" } }
    var hooks: [Hook] {
        table("hooks").sorted { $0.key < $1.key }.flatMap { ev, v in (v as? [JSON] ?? []).enumerated().flatMap { g, x in
            (x["hooks"] as? [JSON] ?? []).enumerated().map { Hook(event: ev, group: g, index: $0, matcher: x["matcher"] as? String ?? "", command: $1["command"] as? String ?? "") } } }
    }
    func addHook(_ event: String, _ matcher: String, _ command: String) {
        var g: JSON = ["hooks": [["type": "command", "command": command]]]; if !matcher.isEmpty { g["matcher"] = matcher }
        setEntry("hooks", event, (table("hooks")[event] as? [JSON] ?? []) + [g])
    }
    func remove(_ h: Hook) {
        guard var l = table("hooks")[h.event] as? [JSON], l.indices.contains(h.group), var hs = l[h.group]["hooks"] as? [JSON], hs.indices.contains(h.index) else { return }
        hs.remove(at: h.index); if hs.isEmpty { l.remove(at: h.group) } else { l[h.group]["hooks"] = hs }
        setEntry("hooks", h.event, l.isEmpty ? nil : l)
    }
}

struct SettingsPage: View {
    enum Tab: String, CaseIterable { case permissions = "Permissions", servers = "MCP Servers", hooks = "Hooks", variables = "Variables", files = "Instructions", raw = "Raw File" }
    @State private var project: URL?
    @State private var tab = Tab.permissions
    @State private var file = SettingsFile(Paths.agent.appending(path: "settings.json"))
    var folder: URL { project?.appending(path: ".metalmoe") ?? Paths.agent }
    var body: some View {
        VStack(spacing: 0) {
            HStack {
                Text(project.map { "For the project \($0.lastPathComponent)" } ?? "For every project").font(.headline); Spacer()
                if project != nil { Button("Every Project") { show(nil) } }
                Button("Choose Project…") { if let u = pickFolder("Choose") { show(u) } }
            }.padding([.horizontal, .top])
            Picker("Section", selection: $tab) { ForEach(Tab.allCases, id: \.self) { Text($0.rawValue).tag($0) } }.pickerStyle(.segmented).labelsHidden().padding()
            if let e = file.error { Label(e, systemImage: "exclamationmark.triangle.fill").foregroundStyle(.red).padding(.horizontal) }
            switch tab {
            case .permissions: PermissionsForm(file: file)
            case .servers: ServersForm(file: file)
            case .hooks: HooksForm(file: file)
            case .variables: VariablesForm(file: file)
            case .files: FilesForm(folder: folder, project: project).id(folder)
            case .raw: RawForm(file: file).id(ObjectIdentifier(file))
            }
            Text("Changes apply to sessions opened from now on. The agent's settings are separate from Claude Code's.").font(.caption).foregroundStyle(.secondary).padding(8)
        }.navigationTitle("Agent Settings").onAppear { file.load() }
    }
    func show(_ p: URL?) { project = p; file = SettingsFile(folder.appending(path: "settings.json")) }
}
struct PermissionsForm: View {
    @Bindable var file: SettingsFile
    var body: some View {
        Form {
            Section { Picker("Start in", selection: $file.defaultMode) { Text("Not set").tag(""); ForEach(modes, id: \.0) { Text($0.1).tag($0.0) } } }
            Rules(file: file, key: "deny", title: "Never allow", hint: "Bash(npm publish:*)")
            Rules(file: file, key: "ask", title: "Always ask", hint: "Bash(git commit:*)")
            Rules(file: file, key: "allow", title: "Allow without asking", hint: "Edit(src/**)")
        }.formStyle(.grouped)
    }
    struct Rules: View {
        let file: SettingsFile, key: String, title: String, hint: String
        @State private var new = ""
        var body: some View {
            Section(title) {
                ForEach(Array(file.rules(key).enumerated()), id: \.offset) { i, r in Row(r) { var l = file.rules(key); l.remove(at: i); file.setRules(key, l) } }
                AddField(title: "New rule", hint: hint, text: $new) { if !file.rules(key).contains(new) { file.setRules(key, file.rules(key) + [new]) } }
            }
        }
    }
}
struct Row: View {
    let text: String, detail: String, remove: () -> Void
    init(_ t: String, _ d: String = "", remove: @escaping () -> Void) { text = t; detail = d; self.remove = remove }
    var body: some View { HStack { VStack(alignment: .leading) { Text(text).font(.body.monospaced()).textSelection(.enabled); if !detail.isEmpty { Text(detail).font(.caption).foregroundStyle(.secondary).textSelection(.enabled) } }; Spacer(); Button("Remove \(text)", systemImage: "minus.circle", action: remove).labelStyle(.iconOnly).buttonStyle(.borderless).help("Remove") } }
}
struct AddField: View {
    let title: String, hint: String; @Binding var text: String; let add: () -> Void
    var body: some View { HStack { TextField(title, text: $text, prompt: Text(hint)).onSubmit(go); Button("Add", action: go).disabled(text.trimmingCharacters(in: .whitespaces).isEmpty) } }
    func go() { text = text.trimmingCharacters(in: .whitespaces); if !text.isEmpty { add(); text = "" } }
}
struct ServersForm: View {
    let file: SettingsFile
    @State private var name = ""
    @State private var target = ""
    static func entry(_ t: String) -> JSON { t.hasPrefix("http://") || t.hasPrefix("https://") ? ["url": t] : { let w = words(t); return ["command": w[0], "args": Array(w.dropFirst())] }() }
    /// blanks part the words, but not inside quotes
    static func words(_ s: String) -> [String] {
        var out: [String] = [], cur = "", q: Character?, any = false
        for c in s { if let x = q { if c == x { q = nil } else { cur.append(c) } } else if c == "\"" || c == "'" { q = c; any = true } else if c.isWhitespace { if any || !cur.isEmpty { out.append(cur); cur = ""; any = false } } else { cur.append(c) } }
        if any || !cur.isEmpty { out.append(cur) }
        return out.isEmpty ? [""] : out
    }
    var body: some View {
        Form {
            Section("Servers") {
                let t = file.table("mcpServers")
                if t.isEmpty { Text("None").foregroundStyle(.secondary) }
                ForEach(t.keys.sorted(), id: \.self) { k in let s = t[k] as? JSON ?? [:]
                    Row(k, s["url"] as? String ?? ([s["command"] as? String ?? ""] + (s["args"] as? [String] ?? [])).joined(separator: " ")) { file.setEntry("mcpServers", k, nil) } }
            }
            Section("Add a server") {
                TextField("Name", text: $name, prompt: Text("github"))
                TextField("Command or address", text: $target, prompt: Text("npx -y some-mcp-server, or https://…"))
                Button("Add") { file.setEntry("mcpServers", name, Self.entry(target.trimmingCharacters(in: .whitespaces))); if file.error == nil { name = ""; target = "" } }.disabled(name.isEmpty || target.trimmingCharacters(in: .whitespaces).isEmpty || file.table("mcpServers")[name] != nil)
                Text("Servers run on your Mac with your permissions: add only those you trust. Headers and variables can be set in Raw File.").font(.caption).foregroundStyle(.secondary)
            }
        }.formStyle(.grouped)
    }
}
struct HooksForm: View {
    let file: SettingsFile
    @State private var event = "PreToolUse"
    @State private var matcher = ""
    @State private var command = ""
    static let events = ["PreToolUse", "PostToolUse", "UserPromptSubmit", "Stop", "SubagentStop", "PreCompact", "SessionStart", "SessionEnd"]
    var body: some View {
        Form {
            Section("Hooks") { if file.hooks.isEmpty { Text("None").foregroundStyle(.secondary) }; ForEach(file.hooks) { h in Row(h.command, h.event + (h.matcher.isEmpty ? "" : " · " + h.matcher)) { file.remove(h) } } }
            Section("Add a hook") {
                Picker("When", selection: $event) { ForEach(Self.events, id: \.self) { Text($0) } }
                if event.hasSuffix("ToolUse") { TextField("Tools", text: $matcher, prompt: Text("Edit|Write, empty for all")) }
                TextField("Command", text: $command, prompt: Text("./check.sh"))
                Button("Add") { file.addHook(event, event.hasSuffix("ToolUse") ? matcher : "", command); if file.error == nil { matcher = ""; command = "" } }.disabled(command.trimmingCharacters(in: .whitespaces).isEmpty)
                Text("Hooks run outside the agent's sandbox.").font(.caption).foregroundStyle(.secondary)
            }
        }.formStyle(.grouped)
    }
}
struct VariablesForm: View {
    let file: SettingsFile
    @State private var new = ""
    var body: some View {
        Form { Section("Environment variables of the agent's commands") {
            let t = file.table("env")
            ForEach(t.keys.sorted(), id: \.self) { k in Row(k, "\(t[k] ?? "")") { file.setEntry("env", k, nil) } }
            AddField(title: "New variable", hint: "NAME=value", text: $new) { let p = new.split(separator: "=", maxSplits: 1, omittingEmptySubsequences: false).map(String.init); if p.count == 2, !p[0].isEmpty { file.setEntry("env", p[0], p[1]) } }
        } }.formStyle(.grouped)
    }
}
struct RawForm: View {
    let file: SettingsFile
    @State private var text = ""
    var body: some View {
        VStack { TextEditor(text: $text).font(.body.monospaced()); HStack { Text(file.url.path).font(.caption).foregroundStyle(.secondary).lineLimit(1).truncationMode(.middle); Spacer(); Button("Revert") { file.load(); text = file.text }; Button("Save") { file.setText(text) }.buttonStyle(.borderedProminent) } }.padding(.horizontal).onAppear { text = file.text }
    }
}
/// AGENTS.md, custom commands and subagents: Markdown files.
struct FilesForm: View {
    let folder: URL, project: URL?
    @State private var files: [URL] = []
    @State private var open: URL?
    @State private var text = ""
    @State private var onDisk = ""
    @State private var kind = "commands"
    @State private var name = ""
    @State private var error: String?
    @State private var trashing = false
    var memory: URL { project?.appending(path: "AGENTS.md") ?? folder.appending(path: "AGENTS.md") }
    var body: some View {
        HSplitView {
            VStack(alignment: .leading) {
                List(selection: Binding { open } set: { u in if text == onDisk { load(u) } else { error = "Save or revert this file first." } }) {
                    Text("AGENTS.md").tag(memory)
                    ForEach(["commands", "agents"], id: \.self) { k in Section(k == "commands" ? "Commands" : "Subagents") { ForEach(files.filter { $0.deletingLastPathComponent().lastPathComponent == k }, id: \.self) { Text($0.deletingPathExtension().lastPathComponent).tag($0) } } }
                }
                HStack { Picker("Kind", selection: $kind) { Text("Command").tag("commands"); Text("Subagent").tag("agents") }.labelsHidden().fixedSize(); TextField("Name", text: $name).onSubmit(create); Button("New", action: create).disabled(name.isEmpty) }.padding(8)
            }.frame(minWidth: 240, idealWidth: 270, maxWidth: 340)
            VStack(alignment: .leading) {
                TextEditor(text: $text).font(.body.monospaced()).disabled(open == nil)
                HStack {
                    Text(error ?? (open == memory ? "Instructions the model reads at the start of each session." : open?.lastPathComponent ?? "Choose a file")).font(.caption).foregroundStyle(error == nil ? Color.secondary : .red); Spacer()
                    if open != nil, open != memory { Button("Move to Trash…", role: .destructive) { trashing = true } }
                    Button("Revert") { load(open) }.disabled(text == onDisk); Button("Save", action: save).buttonStyle(.borderedProminent).disabled(open == nil || text == onDisk)
                }
            }.padding(8).frame(minWidth: 320)
        }.onAppear { list(); load(memory) }
        .confirmationDialog("Move \(open?.lastPathComponent ?? "") to the Trash?", isPresented: $trashing) { Button("Move to Trash", role: .destructive) { if let u = open { do { try FileManager.default.trashItem(at: u, resultingItemURL: nil); list(); load(memory) } catch { self.error = error.localizedDescription } } } }
    }
    func list() { files = ["commands", "agents"].flatMap { k in ((try? FileManager.default.contentsOfDirectory(at: folder.appending(path: k), includingPropertiesForKeys: nil)) ?? []).filter { $0.pathExtension == "md" }.sorted { $0.path < $1.path } } }
    func load(_ u: URL?) { open = u; error = nil; onDisk = u.flatMap { try? String(contentsOf: $0, encoding: .utf8) } ?? ""; text = onDisk }
    func save() {
        guard let u = open else { return }
        do {
            guard ((try? String(contentsOf: u, encoding: .utf8)) ?? "") == onDisk else { throw Failure("Not saved: another program changed the file. Copy your text, then Revert.") }
            try FileManager.default.createDirectory(at: u.deletingLastPathComponent(), withIntermediateDirectories: true)
            try text.write(to: u.resolvingSymlinksInPath(), atomically: true, encoding: .utf8); onDisk = text; error = nil; list()
        } catch { self.error = error.localizedDescription }
    }
    func create() {
        guard text == onDisk else { error = "Save or revert this file first."; return }
        guard name.wholeMatch(of: /[A-Za-z0-9_-]+/) != nil else { error = "Use letters, digits, - and _ in the name."; return }
        let u = folder.appending(path: "\(kind)/\(name).md")
        guard !FileManager.default.fileExists(atPath: u.path) else { error = "\(name) exists already."; return }
        load(u); text = "---\ndescription: \(name)\n---\n\n" + (kind == "commands" ? "$ARGUMENTS\n" : ""); name = ""
    }
}
