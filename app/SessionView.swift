import SwiftUI
import UniformTypeIdentifiers

let modes = [("bypassPermissions", "Auto"), ("acceptEdits", "Accept edits"), ("default", "Ask before changes"), ("plan", "Plan only")]

struct SessionPage: View {
    @Environment(Store.self) private var store
    @Bindable var session: AgentSession
    @FocusState private var typing: Bool
    @AppStorage("changes") private var changes = false
    @AppStorage("files") private var files = false
    var body: some View {
        VStack(spacing: 0) {
            HStack(spacing: 0) {
                transcript
                if changes || files || !session.todos.isEmpty {
                    Divider()
                    VStack(spacing: 0) {
                        if !session.todos.isEmpty { todos.frame(maxHeight: changes || files ? 170 : .infinity) }
                        if changes || files { if !session.todos.isEmpty { Divider() }; if files { FilesPanel(session: session) } else { ChangesPanel(session: session) } }
                    }.frame(width: changes || files ? 320 : 230)
                }
            }
            VStack(alignment: .leading, spacing: 8) { status; if let a = session.ask { question(a) }; composer }.padding(.horizontal, 16).padding(.bottom, 16).padding(.top, 10).frame(maxWidth: 892).frame(maxWidth: .infinity)
        }
        .navigationTitle(store.title(session)).navigationSubtitle(session.project.lastPathComponent + (session.branch.isEmpty ? "" : " · " + session.branch))
        .dropDestination(for: URL.self) { u, _ in session.attach(u.filter(\.isFileURL)); return true }
        .toolbar { ToolbarItem(placement: .primaryAction) { Toggle("Files", systemImage: "folder", isOn: Binding { files } set: { files = $0; if $0 { changes = false } }).help("The files in the project's folder") }; ToolbarItem(placement: .primaryAction) { Toggle("Changes", systemImage: "plus.forwardslash.minus", isOn: Binding { changes } set: { changes = $0; if $0 { files = false } }).help("What changed in the project since the last commit") }; ToolbarItem(placement: .primaryAction) { SaveMenu(label: "Save Conversation", title: session.title) { Document.conversation(session) }.disabled(session.entries.isEmpty) } }
        .onAppear { typing = true }
    }
    static let ideas = [("Explain this project", "text.book.closed"), ("Find and fix a bug", "ladybug"), ("Write tests for the main code", "checkmark.seal"), ("Write a README", "doc.text")]
    var welcome: some View {
        VStack(spacing: 18) {
            Tile(symbol: Look.symbol(store.engine.family?.id ?? store.chosen), color: Look.tint(store.engine.family?.id ?? store.chosen), size: 60)
            Text("What should we do in \(session.project.lastPathComponent)?").font(.title.bold()).multilineTextAlignment(.center)
            LazyVGrid(columns: [GridItem(.adaptive(minimum: 210), spacing: 10)], spacing: 10) {
                ForEach(Self.ideas, id: \.0) { t, i in Button { session.draft = t; typing = true } label: { Label(t, systemImage: i).frame(maxWidth: .infinity, alignment: .leading).card(12).contentShape(.rect) }.buttonStyle(.plain) }
            }.frame(maxWidth: 520)
        }.frame(maxWidth: .infinity).padding(.top, 60)
    }
    var transcript: some View {
        ScrollView {
            LazyVStack(alignment: .leading, spacing: 14) {
                if session.entries.isEmpty { welcome }
                ForEach(session.entries) { EntryView(entry: $0) }
            }.padding(16).frame(maxWidth: 860, alignment: .leading).frame(maxWidth: .infinity)
        }.defaultScrollAnchor(.bottom).defaultScrollAnchor(.top, for: .alignment)
    }
    var todos: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 8) {
                Text("To do").font(.headline)
                ForEach(Array(session.todos.enumerated()), id: \.offset) { _, t in
                    Label(t.text, systemImage: t.status == "completed" ? "checkmark.circle.fill" : t.status == "in_progress" ? "circle.dotted.circle" : "circle").foregroundStyle(t.status == "completed" ? .secondary : .primary)
                }
            }.padding().frame(maxWidth: .infinity, alignment: .leading)
        }
    }
    @ViewBuilder var status: some View {
        if let p = session.problem {
            HStack { Label(p, systemImage: "exclamationmark.triangle.fill").foregroundStyle(.red).lineLimit(4).textSelection(.enabled); Spacer(); Button("Reconnect", action: connect).disabled(store.engine.state != .running) }
        } else if !session.running {
            HStack { Text(store.engine.active ? store.engine.title : "The engine is off."); Spacer()
                if store.engine.state == .running { Button("Connect", action: connect) } else if !store.engine.active { Button("Start \(store.launch?.family.name ?? "Engine")") { store.startEngine() } } }
        } else if store.engine.state == .running, session.url != "http://127.0.0.1:\(store.engine.port)" || session.context != store.engine.context {
            HStack { Text("The engine has restarted with other settings: close this session and open it again to use them.").foregroundStyle(.secondary); Spacer() }
        }
        ForEach(Array(session.queued.enumerated()), id: \.offset) { i, q in
            HStack { Image(systemName: "clock"); Text(q).lineLimit(1); Spacer(); if i == 0, session.busy != nil { Button("Send Now") { session.send(["op": "interrupt"]) }.buttonStyle(.link).help("Stop what it is doing and send this") }; if i == session.queued.count - 1 { Button("Take Back") { session.send(["op": "unqueue"]) }.buttonStyle(.link) } }.foregroundStyle(.secondary)
        }
    }
    func connect() { session.start(port: store.engine.port, context: store.engine.context, mode: session.mode) }
    func question(_ a: Ask) -> some View {
        VStack(alignment: .leading, spacing: 8) {
            Text(a.title).font(.headline)
            if !a.body.isEmpty { ScrollView { DiffText(text: a.body).frame(maxWidth: .infinity, alignment: .leading) }.frame(maxHeight: 220).fixedSize(horizontal: false, vertical: true) }
            ForEach(Array(a.options.enumerated()), id: \.offset) { i, o in
                if i == 0 { Button(o) { session.choose(0) }.buttonStyle(.borderedProminent).keyboardShortcut(.return, modifiers: .command) } else { Button(o) { session.choose(i) } }
            }
            Text("Esc dismisses the question").font(.caption).foregroundStyle(.secondary)
        }.padding(12).frame(maxWidth: .infinity, alignment: .leading).background(.quaternary.opacity(0.5), in: .rect(cornerRadius: 10))
    }
    var composer: some View {
        VStack(alignment: .leading, spacing: 8) {
            let list = session.suggestions
            if !list.isEmpty {
                VStack(alignment: .leading, spacing: 4) {
                    ForEach(list.prefix(8), id: \.name) { c in Button { session.accept(c); typing = true } label: { HStack { Text(c.name).bold(); Text(c.desc).foregroundStyle(.secondary).lineLimit(1) } }.buttonStyle(.plain) }
                    Text("Tab takes the first one").font(.caption).foregroundStyle(.secondary)
                }.padding(8).background(.quaternary.opacity(0.5), in: .rect(cornerRadius: 8))
            }
            VStack(alignment: .leading, spacing: 12) {
            TextField("Message", text: $session.draft, prompt: Text(session.busy == nil ? "Message, /command or @file" : "Correct it: read after the current step"), axis: .vertical).textFieldStyle(.plain).font(.title3).lineLimit(1...10).focused($typing).disabled(!session.running)
                .onSubmit { session.submit(); typing = true }
                .onKeyPress(.tab) { guard let c = session.suggestions.first else { return .ignored }; session.accept(c); return .handled }
                .onKeyPress(.escape) { escape(); return .handled }
            HStack(spacing: 10) {
                Button("Attach", systemImage: "paperclip") { session.attach(pickFiles("Attach", many: true)) }.help("Attach files, pictures or PDFs")
                Button("Paste Picture", systemImage: "photo.on.rectangle") { session.pastePicture() }.help("Attach the picture in the clipboard")
                PromptMenu(session: session)
                Button("Rewind", systemImage: "arrow.uturn.backward") { session.send(["op": "rewind"]) }.help("Go back to before an earlier message").disabled(!session.waiting || session.entries.isEmpty)
                Picker("Permissions", selection: Binding { session.mode } set: { session.send(["op": "mode", "mode": $0]) }) { ForEach(modes, id: \.0) { Text($0.1).tag($0.0) } }.labelsHidden().fixedSize()
                Spacer()
                if let b = session.busy { ProgressView().controlSize(.small); Text(b).foregroundStyle(.secondary).lineLimit(1) }
                if session.window > 0 { Text("\(session.used * 100 / session.window)% of context" + (session.speed > 0 ? String(format: " · %.0f tokens/s", session.speed) : "")).font(.caption).foregroundStyle(.secondary).monospacedDigit() }
                if session.busy != nil, session.running { Button("Stop", systemImage: "stop.fill") { session.send(["op": "interrupt"]) }.help("Stop the reply (Esc)") }
                Button("Send", systemImage: "arrow.up") { session.submit(); typing = true }.buttonStyle(.borderedProminent).disabled(session.draft.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty || !session.running)
            }.labelStyle(.iconOnly).disabled(!session.running)
            }.padding(14).background(.background, in: .rect(cornerRadius: 18)).overlay { RoundedRectangle(cornerRadius: 18).strokeBorder(typing ? AnyShapeStyle(.tint) : AnyShapeStyle(.quaternary)) }.shadow(color: .black.opacity(0.06), radius: 8, y: 2)
        }
    }
    func escape() { if session.ask != nil { session.choose(-1) } else if session.busy != nil { session.send(["op": "interrupt"]) } }
}

struct EntryView: View {
    let entry: Entry
    @State private var open = false
    var body: some View {
        Group {
            switch entry.kind {
            case "user": Text(entry.text).textSelection(.enabled).padding(.horizontal, 14).padding(.vertical, 10).background(.tint.opacity(0.16), in: .rect(cornerRadius: 16)).padding(.leading, 60).frame(maxWidth: .infinity, alignment: .trailing)
            case "text": MarkdownView(text: entry.text).contextMenu { Button("Copy") { NSPasteboard.general.clearContents(); NSPasteboard.general.setString(entry.text, forType: .string) }; SaveMenu(label: "Save Reply", title: String(entry.text.prefix(40))) { entry.text } }
            case "think": folded("Reasoning", "brain") { Text(entry.text).foregroundStyle(.secondary).textSelection(.enabled) }
            case "tool": if entry.input.isEmpty { Label(entry.text, systemImage: symbol).fontWeight(.medium).card(10) } else { folded(entry.text, symbol) { mono(entry.input) }.card(10) }
            case "result":
                let l = entry.text.split(separator: "\n", omittingEmptySubsequences: false)
                if l.count > 6 { folded("\(l[0]) (\(l.count) lines)", "text.alignleft") { mono(entry.text) } } else { mono(entry.text).foregroundStyle(.secondary) }
            case "diff": DiffText(text: entry.text).card(12)
            case "error": Label(entry.text, systemImage: "xmark.octagon").foregroundStyle(.red).textSelection(.enabled)
            case "warn": Label(entry.text, systemImage: "exclamationmark.triangle").foregroundStyle(.orange).textSelection(.enabled)
            case "todo": EmptyView()   // beside the transcript
            default: Text(entry.text).foregroundStyle(.secondary).textSelection(.enabled)
            }
        }.padding(.leading, CGFloat(entry.depth) * 20)
    }
    var symbol: String {
        switch entry.tool ?? String(entry.text.prefix { $0 != "(" }) {
        case "Read": "doc.text"; case "Write", "Edit": "pencil"; case "Bash", "BashOutput", "KillShell": "terminal"; case "Glob", "Grep": "magnifyingglass"
        case "WebFetch", "web_search": "globe"; case "Task": "person.2"; case "TodoWrite": "checklist"; default: "hammer" }
    }
    func folded(_ t: String, _ icon: String, @ViewBuilder _ c: @escaping () -> some View) -> some View {
        DisclosureGroup(isExpanded: $open) { c().frame(maxWidth: .infinity, alignment: .leading).padding(.top, 4) } label: { Label(t, systemImage: icon).lineLimit(1).truncationMode(.middle) }
    }
    func mono(_ s: String) -> some View { Text(s).font(.callout.monospaced()).textSelection(.enabled).frame(maxWidth: .infinity, alignment: .leading) }
}

struct DiffText: View {
    let text: String
    var body: some View {
        Text(DiffText.colored(text.trimmingCharacters(in: .newlines))).font(.callout.monospaced()).textSelection(.enabled).frame(maxWidth: .infinity, alignment: .leading)
    }
    static func colored(_ s: String) -> AttributedString {
        s.split(separator: "\n", omittingEmptySubsequences: false).reduce(into: AttributedString()) { out, l in
            var a = AttributedString((out.characters.isEmpty ? "" : "\n") + l)
            if l.hasPrefix("+") { a.backgroundColor = .green.opacity(0.18) } else if l.hasPrefix("-") { a.backgroundColor = .red.opacity(0.18) }
            out += a
        }
    }
}

enum Block: Equatable { case code(String), heading(Int, String), item(Int, String, String), quote(String), table([[String]]), rule, text(String) }
func markdown(_ s: String) -> [Block] {
    var out: [Block] = [], para: [String] = [], code: [String]?, fence = ""
    func close() { if !para.isEmpty { out.append(.text(para.joined(separator: "\n"))); para = [] } }
    for l in s.components(separatedBy: "\n") {
        let t = l.trimmingCharacters(in: .whitespaces)
        if code != nil { if t == fence { out.append(.code(code!.joined(separator: "\n"))); code = nil } else { code!.append(l) }; continue }
        if t.hasPrefix("```") || t.hasPrefix("~~~") { close(); code = []; fence = String(t.prefix { $0 == t.first }); continue }
        if t.isEmpty { close(); continue }
        if let m = t.wholeMatch(of: /(#{1,6}) +(.+)/) { close(); out.append(.heading(m.1.count, String(m.2))); continue }
        if t.wholeMatch(of: /(-{3,}|\*{3,}|_{3,})/) != nil { close(); out.append(.rule); continue }
        if let m = l.wholeMatch(of: /( *)([-*+]|\d+[.)]) +(.*)/) {
            close(); var body = String(m.3), mark = m.2.count == 1 ? "•" : String(m.2)
            if body.hasPrefix("[ ] ") { mark = "☐"; body.removeFirst(4) } else if body.lowercased().hasPrefix("[x] ") { mark = "☑"; body.removeFirst(4) }
            out.append(.item(m.1.count / 2, mark, body)); continue
        }
        if t.hasPrefix(">") { close(); out.append(.quote(t.dropFirst().trimmingCharacters(in: .whitespaces))); continue }
        if t.hasPrefix("|"), t.hasSuffix("|"), t.count > 1 {
            close(); let row = t.dropFirst().dropLast().split(separator: "|", omittingEmptySubsequences: false).map { $0.trimmingCharacters(in: .whitespaces) }
            if row.allSatisfy({ $0.wholeMatch(of: /:?-+:?/) != nil }) { continue }
            if case .table(let r)? = out.last { out[out.count - 1] = .table(r + [row]) } else { out.append(.table([row])) }
            continue
        }
        para.append(l)
    }
    if let code { out.append(.code(code.joined(separator: "\n"))) }   // still being written
    close()
    return out
}
struct MarkdownView: View {
    let text: String
    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            ForEach(Array(markdown(text).enumerated()), id: \.offset) { _, b in
                switch b {
                case .code(let c):
                    ScrollView(.horizontal) { Text(c).font(.callout.monospaced()).textSelection(.enabled).padding(10) }.frame(maxWidth: .infinity, alignment: .leading).background(.quaternary.opacity(0.5), in: .rect(cornerRadius: 8))
                        .overlay(alignment: .topTrailing) { Button("Copy Code", systemImage: "doc.on.doc") { NSPasteboard.general.clearContents(); NSPasteboard.general.setString(c, forType: .string) }.labelStyle(.iconOnly).buttonStyle(.borderless).padding(6) }
                case .heading(let n, let t): Text(inline(t)).font(n == 1 ? .title2.bold() : n == 2 ? .title3.bold() : .headline).accessibilityAddTraits(.isHeader)
                case .item(let d, let m, let t): HStack(alignment: .firstTextBaseline) { Text(m).monospacedDigit(); Text(inline(t)).textSelection(.enabled) }.padding(.leading, CGFloat(d) * 16)
                case .quote(let t): Text(inline(t)).foregroundStyle(.secondary).padding(.leading, 10).overlay(alignment: .leading) { Rectangle().fill(.tertiary).frame(width: 3) }
                case .table(let r): Grid(alignment: .leading, horizontalSpacing: 16, verticalSpacing: 5) { ForEach(Array(r.enumerated()), id: \.offset) { i, c in GridRow { ForEach(Array(c.enumerated()), id: \.offset) { Text(inline($1)).bold(i == 0) } }; if i == 0 { Divider() } } }
                case .rule: Divider()
                case .text(let t): Text(inline(t)).textSelection(.enabled)
                }
            }
        }
    }
    func inline(_ s: String) -> AttributedString { (try? AttributedString(markdown: s, options: .init(interpretedSyntax: .inlineOnlyPreservingWhitespace))) ?? AttributedString(s) }
}
