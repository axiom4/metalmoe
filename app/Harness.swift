// Around the sessions: the command palette, what changed in the project, calls for attention, saved prompts.
import AppKit
import QuickLook
import SwiftUI
import UserNotifications

/// JSON objects, one a line, from bytes that arrive in pieces.
nonisolated struct Lines {
    private var buffer = Data()
    mutating func add(_ d: Data) -> [JSON] {
        buffer.append(d); var out: [JSON] = []
        while let nl = buffer.firstIndex(of: 10) {
            let l = Data(buffer[buffer.startIndex..<nl]); buffer = Data(buffer[(nl + 1)...])
            if let j = (try? JSONSerialization.jsonObject(with: l)) as? JSON { out.append(j) }
        }
        return out
    }
}

// ---- the command palette
struct PaletteItem: Identifiable {
    let id: String, title: String, detail: String, symbol: String, run: () -> Void
    /// every word is somewhere in the title or the detail; titles that start with the query come first
    static func matching(_ q: String, _ all: [PaletteItem]) -> [PaletteItem] {
        let o: String.CompareOptions = [.caseInsensitive, .diacriticInsensitive], w = q.split(separator: " ")
        let hit = all.filter { i in w.allSatisfy { i.title.range(of: $0, options: o) != nil || i.detail.range(of: $0, options: o) != nil } }
        guard !w.isEmpty else { return hit }
        func starts(_ i: PaletteItem) -> Bool { i.title.range(of: q, options: o.union(.anchored)) != nil }
        return hit.filter(starts) + hit.filter { !starts($0) }
    }
}
extension Store {
    var paletteItems: [PaletteItem] {
        func go(_ t: String, _ i: String, _ p: Page) -> PaletteItem { PaletteItem(id: "page " + t, title: t, detail: "Open the page", symbol: i) { self.page = p } }
        var a = [PaletteItem(id: "new", title: "New Session…", detail: "Work on a project", symbol: "plus.bubble") { self.newSession() },
                 PaletteItem(id: "draw", title: "New Picture", detail: "From a description", symbol: "sparkles") { self.picture = nil; self.page = .pictures }]
        if engine.active { if !engine.outside { a.append(PaletteItem(id: "stop", title: "Stop Engine", detail: engine.title, symbol: "stop.fill") { self.engine.stop() }) } }
        else {
            a.append(PaletteItem(id: "start", title: "Start Engine", detail: launch?.family.name ?? "", symbol: "play.fill") { self.startEngine() })
            a += families.filter { library.ready($0) && $0.id != chosen }.map { f in PaletteItem(id: "use " + f.id, title: "Use \(f.name)", detail: f.about, symbol: Look.symbol(f.id)) { self.chosen = f.id } }
        }
        a += sessions.map { s in PaletteItem(id: "s\(s.id)", title: title(s), detail: "Open session · " + s.project.lastPathComponent, symbol: "bubble.left.fill") { self.page = .session(s.id) } }
        a += [go("Home", "house", .home), go("Pictures", "photo", .pictures), go("Documents", "doc.text", .documents), go("Engine", "bolt", .engine), go("Models", "shippingbox", .models), go("Activity", "waveform.path.ecg", .activity), go("Prompt Cache", "internaldrive", .cache),
              go("Claude Code", "terminal", .claude), go("Agent Settings", "slider.horizontal.3", .settings), go("Web Search", "globe", .search), go("Tools", "wrench.and.screwdriver", .tools)]
        let live = Set(sessions.compactMap(\.session))
        a += saved.filter { !live.contains($0.id) }.map { s in PaletteItem(id: s.id, title: title(s), detail: "Earlier session · " + URL(fileURLWithPath: s.cwd).lastPathComponent, symbol: "bubble.left") { self.open(URL(fileURLWithPath: s.cwd), resume: s) } }
        a += shelf.documents.map { d in PaletteItem(id: d.url.path, title: d.name, detail: "Document", symbol: "doc.text") { self.document = d.url; self.page = .documents } }
        a += shelf.pictures.map { p in PaletteItem(id: p.url.path, title: p.name, detail: "Picture", symbol: "photo") { self.picture = p.url; self.page = .pictures } }
        return a
    }
}
struct Palette: View {
    @Environment(Store.self) private var store
    @Environment(\.dismiss) private var dismiss
    @State private var query = ""
    @State private var at = 0
    @FocusState private var typing: Bool
    var body: some View {
        let list = Array(PaletteItem.matching(query, store.paletteItems).prefix(60))
        VStack(spacing: 0) {
            HStack { Image(systemName: "magnifyingglass").foregroundStyle(.secondary); TextField("Search", text: $query, prompt: Text("Pages, sessions, pictures, actions")).textFieldStyle(.plain).font(.title3).focused($typing) }.padding(14)
                .onKeyPress(.downArrow) { at = min(at + 1, max(0, list.count - 1)); return .handled }.onKeyPress(.upArrow) { at = max(at - 1, 0); return .handled }
                .onKeyPress(.escape) { dismiss(); return .handled }.onSubmit { if list.indices.contains(at) { go(list[at]) } }.onChange(of: query) { at = 0 }
            Divider()
            ScrollViewReader { r in
                ScrollView {
                    LazyVStack(spacing: 1) {
                        ForEach(Array(list.enumerated()), id: \.element.id) { i, x in
                            Button { go(x) } label: {
                                HStack(spacing: 10) { Image(systemName: x.symbol).frame(width: 22).foregroundStyle(.tint); Text(x.title.isEmpty ? "Untitled" : x.title).lineLimit(1); Spacer(); Text(x.detail).foregroundStyle(.secondary).font(.callout).lineLimit(1) }
                                    .padding(.horizontal, 10).padding(.vertical, 7).background(i == at ? AnyShapeStyle(.tint.opacity(0.18)) : AnyShapeStyle(.clear), in: .rect(cornerRadius: 8)).contentShape(.rect)
                            }.buttonStyle(.plain).id(i).accessibilityAddTraits(i == at ? .isSelected : [])
                        }
                        if list.isEmpty { Text("Nothing found").foregroundStyle(.secondary).padding(30) }
                    }.padding(8)
                }.onChange(of: at) { r.scrollTo(at) }
            }
        }.frame(width: 560, height: 400).onAppear { typing = true; store.shelf.refresh() }
    }
    func go(_ x: PaletteItem) { dismiss(); x.run() }
}

// ---- what changed in the project
/// A file that differs from the last commit. Only read: staging and committing stay with the user or the agent.
nonisolated struct FileChange: Identifiable, Equatable, Sendable {
    let path: String, new: Bool, diff: String
    var id: String { path }
    var added: Int { diff.split(separator: "\n").count { $0.hasPrefix("+") } }
    var removed: Int { diff.split(separator: "\n").count { $0.hasPrefix("-") } }

    /// nil: not a git repository
    @concurrent static func list(_ dir: URL) async throws -> [FileChange]? {
        // what the repository's own settings could start is turned off, and no lock is taken while the agent commits
        func git(_ a: String...) async -> (status: Int32, text: String) { await run(["git", "--no-optional-locks", "-c", "core.fsmonitor=false", "-c", "core.quotepath=false"] + a, in: dir, errors: false) }
        let top = await git("rev-parse", "--show-toplevel"); guard top.status == 0 else { return nil }
        let root = URL(fileURLWithPath: String(top.text.dropLast()))
        let head = await git("rev-parse", "--verify", "-q", "HEAD").status == 0 ? "HEAD" : "4b825dc642cb6eb9a060e54bf8d69288fbee4904"   // no commit yet: the empty tree
        let flags = ["--no-ext-diff", "--no-textconv", "--no-color", "--no-renames", "--ignore-submodules=dirty"]
        let names = await run(["git", "--no-optional-locks", "-c", "core.fsmonitor=false", "diff", "--name-only", "-z"] + flags + [head, "--", "."], in: dir, errors: false)
        let text = await run(["git", "--no-optional-locks", "-c", "core.fsmonitor=false", "diff"] + flags + [head, "--", "."], in: dir, errors: false)
        guard names.status == 0, text.status == 0 else { throw Failure("git could not compare the files.") }
        let list = names.text.split(separator: "\0").map(String.init), parts = split(text.text)
        guard list.count == parts.count else { throw Failure("The files are changing: refresh in a moment.") }
        var out = zip(list, parts).map { FileChange(path: $0, new: false, diff: $1) }
        for n in await git("ls-files", "--others", "--exclude-standard", "--full-name", "-z", "--", ".").text.split(separator: "\0").prefix(300) {
            let u = root.appending(path: String(n)); var d = "(not text, or large)"
            if (fileSize(u) ?? .max) < 200_000, let t = try? String(contentsOf: u, encoding: .utf8) { d = t.split(separator: "\n", omittingEmptySubsequences: false).map { "+" + $0 }.joined(separator: "\n") }
            out.append(FileChange(path: String(n), new: true, diff: d))
        }
        return out
    }
    /// git's output, a part for each file, from its first @@ (or what git says of a binary file)
    static func split(_ t: String) -> [String] {
        var out: [[Substring]] = [], head = false
        for l in t.split(separator: "\n", omittingEmptySubsequences: false) {
            if l.hasPrefix("diff --git ") { out.append([]); head = true; continue }   // inside a part every line starts with ' ', '+', '-', '@' or '\'
            if out.isEmpty { continue }
            if l.hasPrefix("@@") || l.hasPrefix("Binary files") { head = false }
            if !head { out[out.count - 1].append(l) }
        }
        return out.map { $0.joined(separator: "\n") }
    }
}
struct ChangesPanel: View {
    let session: AgentSession
    @State private var files: [FileChange]? = []
    @State private var problem: String?
    @State private var loading = false
    @State private var again = 0
    var body: some View {
        VStack(alignment: .leading, spacing: 0) {
            HStack { Text("Changes").font(.headline); if let f = files, !f.isEmpty { Text("\(f.count) files").foregroundStyle(.secondary) }; Spacer(); if loading { ProgressView().controlSize(.small) }
                Button("Refresh", systemImage: "arrow.clockwise") { again += 1 }.labelStyle(.iconOnly).buttonStyle(.borderless).help("Look again") }.padding(12)
            Divider()
            ScrollView {
                LazyVStack(alignment: .leading, spacing: 10) {
                    if let problem { Text(problem).foregroundStyle(.red) }
                    if let files { if files.isEmpty, !loading, problem == nil { Text("Nothing has changed since the last commit.").foregroundStyle(.secondary) }; ForEach(files) { row($0) } }
                    else { Text("This folder is not a git repository.").foregroundStyle(.secondary) }
                }.padding(12)
            }
        }
        .task(id: "\(session.busy != nil) \(again)") {   // at the start and at the end of each turn
            loading = true; defer { loading = false }
            do { let f = try await FileChange.list(session.project); if !Task.isCancelled { files = f; problem = nil } } catch { problem = error.localizedDescription }
        }
    }
    func row(_ f: FileChange) -> some View {
        DisclosureGroup {
            let l = f.diff.split(separator: "\n", omittingEmptySubsequences: false)
            ScrollView(.horizontal) { DiffText(text: l.prefix(400).joined(separator: "\n") + (l.count > 400 ? "\n… \(l.count - 400) more lines" : "")).fixedSize(horizontal: true, vertical: true) }.padding(.top, 4)
        } label: {
            HStack(spacing: 6) {
                Text(f.path).lineLimit(1).truncationMode(.head).help(f.path); Spacer()
                if f.new { Text("new").font(.caption).foregroundStyle(.secondary) }
                Text("+\(f.added)").foregroundStyle(.green).font(.caption).monospacedDigit(); if !f.new { Text("−\(f.removed)").foregroundStyle(.red).font(.caption).monospacedDigit() }
            }
        }.contextMenu { Button("Mention in the Message") { session.draft += (session.draft.isEmpty || session.draft.last!.isWhitespace ? "" : " ") + "@\"\(f.path)\" " } }
    }
}

// ---- the files in the project's folder
/// folders first, as the Finder names them; git's own folder is left out
nonisolated func folderContents(_ dir: URL) -> [(url: URL, folder: Bool)] {
    let all = (try? FileManager.default.contentsOfDirectory(at: dir, includingPropertiesForKeys: [.isDirectoryKey])) ?? []
    return all.filter { $0.lastPathComponent != ".git" && $0.lastPathComponent != ".DS_Store" }
        .map { (url: $0, folder: (try? $0.resourceValues(forKeys: [.isDirectoryKey]).isDirectory) ?? false) }
        .sorted { $0.folder != $1.folder ? $0.folder : $0.url.lastPathComponent.localizedStandardCompare($1.url.lastPathComponent) == .orderedAscending }
}
/// the text of a file short enough to show; nil for the others
nonisolated func fileText(_ u: URL) -> String? {
    let f = u.resolvingSymlinksInPath()
    guard (try? f.resourceValues(forKeys: [.isRegularFileKey]).isRegularFile) == true, (fileSize(f) ?? .max) < 300_000,
          let d = try? Data(contentsOf: f), !d.contains(0) else { return nil }
    return String(data: d, encoding: .utf8)
}
/// whether opening it with its application cannot run it: the files are the model's to write
nonisolated func safeToOpen(_ u: URL) -> Bool {
    let f = u.resolvingSymlinksInPath()
    return !FileManager.default.isExecutableFile(atPath: f.path) && !["app", "command", "tool", "terminal", "workflow", "pkg", "mpkg", "dmg", "jar", "scpt", "applescript", "shortcut", "mobileconfig", "webloc", "inetloc", "fileloc"].contains(f.pathExtension.lowercased())
}
struct FilesPanel: View {
    let session: AgentSession
    @State private var viewed: URL?
    @State private var preview: URL?
    @State private var again = 0
    var body: some View {
        VStack(alignment: .leading, spacing: 0) {
            HStack { Text("Files").font(.headline); Spacer(); Button("Refresh", systemImage: "arrow.clockwise") { again += 1 }.labelStyle(.iconOnly).buttonStyle(.borderless).help("Look again") }.padding(12)
            Divider()
            ScrollView { FolderRows(dir: session.project, session: session, tick: "\(session.busy != nil) \(again)") { u in if fileText(u) != nil { viewed = u } else { preview = u } }.padding(12) }
        }
        .quickLookPreview($preview)
        .sheet(item: $viewed) { FileSheet(url: $0, session: session) }
    }
}
private struct FolderRows: View {
    let dir: URL, session: AgentSession, tick: String, show: (URL) -> Void
    @State private var items: [(url: URL, folder: Bool)] = []
    @State private var open: Set<URL> = []
    var body: some View {
        LazyVStack(alignment: .leading, spacing: 6) {
            ForEach(items, id: \.url) { i in
                if i.folder {
                    DisclosureGroup(isExpanded: Binding { open.contains(i.url) } set: { if $0 { open.insert(i.url) } else { open.remove(i.url) } }) {
                        if open.contains(i.url) { FolderRows(dir: i.url, session: session, tick: tick, show: show).padding(.leading, 6) }
                    } label: { Label(i.url.lastPathComponent, systemImage: "folder").lineLimit(1) }
                } else {
                    Button { show(i.url) } label: { Label(i.url.lastPathComponent, systemImage: "doc").lineLimit(1).truncationMode(.middle).frame(maxWidth: .infinity, alignment: .leading).contentShape(.rect) }
                        .buttonStyle(.plain).help(i.url.lastPathComponent).contextMenu { FileActions(url: i.url, session: session) }
                }
            }
        }.task(id: tick) { items = folderContents(dir) }   // again at the start and at the end of each turn
    }
}
private struct FileActions: View {
    let url: URL, session: AgentSession
    var body: some View {
        Button("Open in Default App") { NSWorkspace.shared.open(url) }.disabled(!safeToOpen(url))
        Button("Show in Finder") { NSWorkspace.shared.activateFileViewerSelecting([url]) }
        Button("Mention in the Message") { session.attach([url]) }
    }
}
private struct FileSheet: View {
    let url: URL, session: AgentSession
    @Environment(\.dismiss) private var dismiss
    var body: some View {
        VStack(alignment: .leading, spacing: 0) {
            HStack { Text(url.lastPathComponent).font(.headline); Spacer(); FileActions(url: url, session: session); Button("Close") { dismiss() }.keyboardShortcut(.cancelAction) }.padding(12)
            Divider()
            ScrollView([.vertical, .horizontal]) { Text(fileText(url) ?? "The file cannot be read any more.").font(.callout.monospaced()).textSelection(.enabled).fixedSize().padding(12) }
                .defaultScrollAnchor(.topLeading)
        }.frame(width: 760, height: 560)
    }
}
extension URL: @retroactive Identifiable { public var id: String { absoluteString } }

// ---- calls for attention: a notification and a number on the Dock's icon while another app is in front
final class Attention: NSObject, UNUserNotificationCenterDelegate {
    var open: (UUID) -> Void = { _ in }
    private var count = 0
    private var asked = false
    func prepare() {   // when the first session opens
        guard !asked else { return }; asked = true
        let c = UNUserNotificationCenter.current(); c.delegate = self
        Task { _ = try? await c.requestAuthorization(options: [.alert, .sound]) }
        NotificationCenter.default.addObserver(forName: NSApplication.didBecomeActiveNotification, object: nil, queue: .main) { _ in MainActor.assumeIsolated { self.clear() } }
    }
    func call(_ title: String, _ body: String, _ session: UUID) {
        guard asked, !NSApp.isActive else { return }
        count += 1; NSApp.dockTile.badgeLabel = "\(count)"
        let n = UNMutableNotificationContent(); n.title = title; n.body = body; n.sound = .default; n.userInfo = ["session": session.uuidString]
        UNUserNotificationCenter.current().add(UNNotificationRequest(identifier: session.uuidString, content: n, trigger: nil))   // one a session: the last
    }
    private func clear() { count = 0; NSApp.dockTile.badgeLabel = nil; UNUserNotificationCenter.current().removeAllDeliveredNotifications() }
    nonisolated func userNotificationCenter(_ c: UNUserNotificationCenter, didReceive r: UNNotificationResponse) async {
        let id = (r.notification.request.content.userInfo["session"] as? String).flatMap(UUID.init(uuidString:))
        await MainActor.run { NSApp.activate(); if let id { open(id) } }
    }
}

/// Prompts kept to be used again.
struct PromptMenu: View {
    @Environment(Store.self) private var store
    @Bindable var session: AgentSession
    var body: some View {
        let t = session.draft.trimmingCharacters(in: .whitespacesAndNewlines)
        Menu("Saved Prompts", systemImage: "text.book.closed") {
            ForEach(store.prompts, id: \.self) { p in Button(name(p)) { session.draft = t.isEmpty ? p : session.draft + "\n" + p } }
            if store.prompts.isEmpty { Text("No saved prompts") }
            Divider()
            Button("Save This Message") { store.prompts.insert(t, at: 0) }.disabled(t.isEmpty || store.prompts.contains(t))
            if !store.prompts.isEmpty { Menu("Remove") { ForEach(store.prompts, id: \.self) { p in Button(name(p)) { store.prompts.removeAll { $0 == p } } } } }
        }.menuStyle(.borderlessButton).fixedSize().help("Prompts to use again")
    }
    func name(_ p: String) -> String { let l = p.split(separator: "\n").first.map(String.init) ?? p; return l.count > 60 ? l.prefix(60) + "…" : l }
}
