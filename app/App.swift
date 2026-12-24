// MetalMoE for the Mac: the engine, the models, the coding agent and their settings in one window.
import AppKit
import SwiftUI

enum Page: Hashable { case home, pictures, documents, engine, models, activity, claude, settings, cache, search, tools, session(UUID) }

@Observable final class Store {
    let engine = Engine(), library: Library, job = Job(), shelf: Shelf, painter = Painter(), attention = Attention()
    var picture: URL?      // in the editor
    var edits: [URL: PhotoEdit] = [:]   // not saved yet
    var document: URL?
    var page: Page? = .home
    var sessions: [AgentSession] = []
    var saved: [Saved] = []
    var message: String?
    var palette = false
    var makeRoom: (() -> Void)?            // a drawing that waits for the engine to be stopped
    var prompts: [String] { didSet { keep(prompts, "prompts") } }
    var names: [String: String] { didSet { keep(names, "names") } }   // the user's names for sessions, by the session's id
    var drawingFile: String { didSet { keep(drawingFile, "drawingFile") } }
    var drawing: ModelFile? { let v = library.drawing; return v.first { $0.local == drawingFile } ?? v.first }
    var chosen: String { didSet { keep(chosen, "chosen") } }          // family id, or a file of the models folder
    var port: Int { didSet { keep(port, "port") } }
    var searxng: String { didSet { keep(searxng, "searxng") } }
    var keepRunning: Bool { didSet { keep(keepRunning, "keepRunning") } }
    private var options: [String: Options]
    private let sample: Bool
    private func keep(_ v: Any, _ k: String) { if !sample { UserDefaults.standard.set(v, forKey: k) } }

    init(sample: Bool = false) {
        self.sample = sample; library = Library(hub: sample ? nil : Library.defaultHub); shelf = Shelf(root: sample ? FileManager.default.temporaryDirectory.appending(path: "MetalMoE-sample") : nil)
        let d = UserDefaults.standard
        chosen = d.string(forKey: "chosen") ?? "qwen"; port = d.object(forKey: "port") as? Int ?? 8090
        drawingFile = d.string(forKey: "drawingFile") ?? ""
        prompts = d.stringArray(forKey: "prompts") ?? []; names = d.dictionary(forKey: "names") as? [String: String] ?? [:]
        searxng = d.string(forKey: "searxng") ?? ""; keepRunning = d.bool(forKey: "keepRunning")
        options = d.data(forKey: "options").flatMap { try? JSONDecoder().decode([String: Options].self, from: $0) } ?? [:]
    }
    subscript(_ key: String) -> Options {
        get { options[key] ?? Options() }
        set { options[key] = newValue; if let d = try? JSONEncoder().encode(options) { keep(d, "options") } }
    }
    var launch: Launch? {
        if let f = families.first(where: { $0.id == chosen }), let m = f.file(.model) { return Launch(family: f, file: m.local, options: self[chosen], port: port, searxng: searxng) }
        guard let o = library.others.first(where: { $0.file == chosen }), let f = families.first(where: { $0.id == o.family }) else { return nil }
        return Launch(family: f, file: o.file, options: self[chosen], port: port, searxng: searxng)
    }
    func startEngine() {
        guard let l = launch else { return }
        if painter.working { message = "A picture is being drawn: stop it or wait for its end. The two models do not fit in memory together."; return }
        Task { await painter.unload(); await engine.start(l) }
    }
    /// other programs with a model in memory
    var strangers: [ModelProcess] { engine.others.filter { $0.pid != painter.pid } }

    /// Draws into the pictures' folder; asks first when the engine has to make room.
    func draw(_ d: Drawing, name: String, then: @escaping (URL) -> Void = { _ in }) {
        guard library.ready(pictureModel) else { page = .models; return }
        guard FileManager.default.isExecutableFile(atPath: Paths.build("metalmoe_image")) else { painter.problem = "The picture engine is not built yet: open Tools and choose Build."; return }
        guard !painter.working, let v = drawing else { return }
        let arguments = ["--json", "--model", library.root.appending(path: v.local).path]
        let go = { [self] in
            var outs: [URL] = []
            do { for _ in 0..<max(1, d.count) { let u = try shelf.free(name, "png", .pictures, taken: outs); outs.append(u) } } catch { painter.problem = error.localizedDescription; return }
            Task {
                if painter.launched != arguments { await painter.unload() }   // another version was loaded
                painter.draw(d, to: outs, arguments: arguments) { [self] u in shelf.refresh(); then(u) }
            }
        }
        if painter.pid > 0 { go(); return }
        Task {   // looked at now: a model started a second ago counts
            let ps = await run(["ps", "-axo", "pid=,args="])
            guard ps.status == 0 else { painter.problem = "Cannot list the running programs, so another model could be in memory."; return }
            let all = ModelProcess.parse(ps.text)
            if all.isEmpty || freeMemory() > (v == flux3 ? 19 : pictureModel.memory) + 4 { go() }   // a Mac with room for both
            else if engine.active { makeRoom = { [self] in Task { if await engine.stopAndWait(20) { go() } else { painter.problem = "The engine does not stop." } } } }
            else { painter.problem = "\(all[0].name) (process \(all[0].pid)) has a model in memory. Two do not fit: stop it first." }
        }
    }
    func title(_ s: AgentSession) -> String { s.session.flatMap { names[$0] } ?? s.title }
    func title(_ s: Saved) -> String { names[s.id] ?? s.title }
    func refresh() async { await library.refresh(); saved = Saved.list() }

    func open(_ project: URL, resume: Saved? = nil) {
        if let r = resume, let s = sessions.first(where: { $0.session == r.id }) { page = .session(s.id); return }
        var d: ObjCBool = false
        guard FileManager.default.fileExists(atPath: project.path, isDirectory: &d), d.boolValue else { message = "The folder \(project.path) is not there any more."; return }
        let s = AgentSession(project, resume: resume)
        sessions.append(s); page = .session(s.id)
        if !sample { attention.prepare(); attention.open = { [weak self] id in self?.page = .session(id) }; s.calls = { [weak self, weak s] t in if let self, let s { attention.call(title(s), t, s.id) } } }
        if engine.state == .running { s.start(port: engine.port, context: engine.context, mode: nil) }
    }
    func close(_ s: AgentSession) {
        s.quit(); sessions.removeAll { $0.id == s.id }
        if page == .session(s.id) { page = .home }
        Task { try? await Task.sleep(for: .seconds(1)); saved = Saved.list() }   // it is saved at its end
    }
    /// in the session in use, else a new one in the app's own folder
    func ask(about u: URL) {
        let s: AgentSession
        if let l = sessions.last { s = l; page = .session(l.id) } else {
            do { try FileManager.default.createDirectory(at: shelf.root, withIntermediateDirectories: true) } catch { message = error.localizedDescription; return }
            open(shelf.root); guard let l = sessions.last else { return }; s = l
        }
        s.attach([u])
    }
    func newSession() { if let u = pickFolder("Open Project") { open(u) } }
}

final class Delegate: NSObject, NSApplicationDelegate {
    var store: Store?
    func applicationShouldTerminateAfterLastWindowClosed(_ a: NSApplication) -> Bool { false }   // the menu bar item stays
    func applicationShouldTerminate(_ a: NSApplication) -> NSApplication.TerminateReply {
        guard let s = store else { return .terminateNow }
        if !s.edits.isEmpty {
            let q = NSAlert(); q.messageText = "Quit without saving your changes to \(s.edits.count == 1 ? s.edits.keys.first!.lastPathComponent : "\(s.edits.count) pictures")?"; q.informativeText = "They are lost when the app quits."
            q.addButton(withTitle: "Cancel"); q.addButton(withTitle: "Quit").hasDestructiveAction = true
            if q.runModal() == .alertFirstButtonReturn { return .terminateCancel }
        }
        s.sessions.forEach { $0.quit() }; s.job.stop()
        s.library.downloads.keys.forEach { s.library.pause($0) }
        let e = s.engine
        let engine = e.active && !e.outside && !s.keepRunning
        guard engine || s.painter.pid > 0 else { return .terminateNow }
        Task { await s.painter.unload(); if engine { _ = await e.stopAndWait(15) }; a.reply(toApplicationShouldTerminate: true) }
        return .terminateLater
    }
}

@main struct Entrypoint {
    static func main() {
        let a = CommandLine.arguments
        if a.contains("--selftest") { selftest() }
        if a.contains("--paint") { paintEndToEnd() }
        if let i = a.firstIndex(of: "--e2e"), i + 2 < a.count { endToEnd(model: a[i + 1], project: URL(fileURLWithPath: a[i + 2])) }
        if let i = a.firstIndex(of: "--render"), i + 1 < a.count { render(to: URL(fileURLWithPath: a[i + 1])) }
        MetalMoEApp.main()
    }
}

struct MetalMoEApp: App {
    @NSApplicationDelegateAdaptor private var delegate: Delegate
    @State private var store = Store()
    var body: some Scene {
        Window("MetalMoE", id: "main") {
            Root().environment(store).environment(\.locale, .app).frame(minWidth: 860, minHeight: 540)
                .task { delegate.store = store; store.engine.watch(); await store.refresh() }
        }
        .defaultSize(width: 1100, height: 740)
        .commands {
            CommandGroup(replacing: .newItem) { Button("New Session…") { store.newSession() }.keyboardShortcut("n") }
            CommandGroup(after: .newItem) { Button("New Picture") { store.picture = nil; store.page = .pictures }.keyboardShortcut("n", modifiers: [.command, .shift]) }
            CommandGroup(after: .toolbar) { Button("Find Anything…") { store.palette = true }.keyboardShortcut("k") }
            CommandMenu("Engine") { EngineButtons().environment(store) }
        }
        MenuBarExtra {
            Text(store.engine.title)
            if store.engine.state == .running, let r = store.engine.requests.last { Text("Last reply: \(r.speed, specifier: "%.0f") tokens/s") }
            Divider()
            EngineButtons().environment(store)
            Divider()
            OpenWindowButton()
            Button("Quit MetalMoE") { NSApp.terminate(nil) }
        } label: { Image(systemName: store.engine.state == .running ? "bolt.circle.fill" : "bolt.circle").accessibilityLabel(store.engine.title) }
    }
}
extension Locale { static let app = Locale(identifier: "en_" + (Locale.current.region?.identifier ?? "US")) }   // the app speaks English; numbers and hours stay those of the user's country
struct OpenWindowButton: View {
    @Environment(\.openWindow) private var open
    var body: some View { Button("Open MetalMoE") { open(id: "main"); NSApp.activate() } }
}
struct EngineButtons: View {
    @Environment(Store.self) private var store
    var body: some View {
        Button("Start \(store.launch?.family.name ?? "Engine")") { store.startEngine() }.disabled(store.engine.active || store.launch == nil)
        Button("Stop Engine") { store.engine.stop() }.disabled(!store.engine.active || store.engine.outside)
    }
}

struct Root: View {
    @Environment(Store.self) private var store
    @State private var asking = false
    var body: some View {
        @Bindable var store = store
        NavigationSplitView { Sidebar().navigationSplitViewColumnWidth(min: 200, ideal: 230) } detail: {
            Detail().toolbar {
                ToolbarItem(placement: .status) {
                    HStack(spacing: 6) { Circle().fill(store.engine.color).frame(width: 8, height: 8); Text(store.engine.title).lineLimit(1) }.padding(.horizontal, 8).accessibilityElement(children: .combine)
                }
                ToolbarItem(placement: .primaryAction) { Button("Find Anything", systemImage: "magnifyingglass") { store.palette = true }.help("Pages, sessions, pictures and actions (⌘K)") }
                ToolbarItem(placement: .primaryAction) {
                    if store.engine.active {
                        Button("Stop Engine", systemImage: "stop.fill") { if store.engine.outside { asking = true } else { store.engine.stop() } }.help("Stop the engine and free its memory").disabled(store.engine.state == .stopping)
                    } else {
                        Button("Start Engine", systemImage: "play.fill") { store.startEngine() }.help("Load \(store.launch?.family.name ?? "the model")").disabled(store.launch == nil)
                    }
                }
            }
        }
        .confirmationDialog("This server was not started by this window. Stop it?", isPresented: $asking) { Button("Stop Server", role: .destructive) { store.engine.stop() } } message: { Text("Whatever uses it, such as Claude Code in a terminal, loses its connection.") }
        .sheet(isPresented: $store.palette) { Palette() }
        .confirmationDialog("Stop the engine to draw?", isPresented: Binding { store.makeRoom != nil } set: { if !$0 { store.makeRoom = nil } }, presenting: store.makeRoom) { go in Button("Stop Engine and Draw") { go() } } message: { _ in
            Text("The picture model and \(store.engine.title) do not fit in memory together." + (store.engine.outside ? " This engine was started outside this window: whatever uses it, such as Claude Code in a terminal, loses its connection." : " A reply in progress is interrupted. Sessions go on when you start the engine again.")) }
        .alert("MetalMoE", isPresented: Binding { store.message ?? store.library.error ?? store.shelf.error != nil } set: { if !$0 { store.message = nil; store.library.error = nil; store.shelf.error = nil } }) {} message: { Text(store.message ?? store.library.error ?? store.shelf.error ?? "") }
        .onChange(of: store.engine.state) { _, new in   // sessions that were waiting for the engine
            if new == .running { for s in store.sessions where !s.running && s.problem == nil { s.start(port: store.engine.port, context: store.engine.context, mode: nil) } }
        }
    }
}

struct Sidebar: View {
    @Environment(Store.self) private var store
    @State private var trashing: Saved?
    @State private var naming: String?   // a session's id on disk
    @State private var name = ""
    @State private var query = ""
    var body: some View {
        @Bindable var store = store
        let live = Set(store.sessions.compactMap(\.session)), earlier = store.saved.filter { !live.contains($0.id) && (query.isEmpty || (store.title($0) + " " + $0.cwd).localizedStandardContains(query)) }
        List(selection: $store.page) {
            Section {
                item("Home", "house.fill", .blue, .home)
                item("Pictures", "photo.fill", .purple, .pictures)
                item("Documents", "doc.text.fill", .green, .documents)
            }
            Section("Engine") {
                item("Engine", "bolt.fill", .indigo, .engine)
                item("Models", "shippingbox.fill", .orange, .models, badge: store.library.downloads.values.filter(\.active).count)
                item("Activity", "waveform.path.ecg", .teal, .activity)
                item("Prompt Cache", "internaldrive.fill", .brown, .cache)
            }
            Section("Tools") {
                item("Claude Code", "terminal.fill", .gray, .claude)
                item("Agent Settings", "slider.horizontal.3", .cyan, .settings)
                item("Web Search", "globe", .blue, .search)
                item("Tools", "wrench.and.screwdriver.fill", .gray, .tools)
            }
            Section("Sessions") {
                Button("New Session…", systemImage: "plus") { store.newSession() }.buttonStyle(.plain)
                ForEach(store.sessions) { s in
                    Label { row(store.title(s), s.project.lastPathComponent) } icon: { Image(systemName: s.ask != nil ? "questionmark.bubble.fill" : s.busy != nil ? "ellipsis.bubble.fill" : "bubble.left.fill") }
                        .tag(Page.session(s.id)).contextMenu { Button("Rename…") { name = store.title(s); naming = s.session }.disabled(s.session == nil); Button("Close Session") { store.close(s) } }
                }
            }
            if !earlier.isEmpty || !query.isEmpty {
                Section("Earlier") {
                    if earlier.isEmpty { Text("No session found").foregroundStyle(.secondary) }
                    ForEach(earlier.prefix(query.isEmpty ? 30 : 200)) { s in
                        Button { store.open(URL(fileURLWithPath: s.cwd), resume: s) } label: { Label { row(store.title(s), URL(fileURLWithPath: s.cwd).lastPathComponent) } icon: { Image(systemName: "bubble.left") } }
                            .buttonStyle(.plain).help(s.cwd).contextMenu { Button("Rename…") { name = store.title(s); naming = s.id }; Button("Move to Trash…", role: .destructive) { trashing = s } }
                    }
                }
            }
        }
        .searchable(text: $query, placement: .sidebar, prompt: "Earlier sessions")
        .alert("Rename Session", isPresented: Binding { naming != nil } set: { if !$0 { naming = nil } }) {
            TextField("Name", text: $name); Button("Rename") { if let n = naming { let t = name.trimmingCharacters(in: .whitespaces); store.names[n] = t.isEmpty ? nil : t } }; Button("Cancel", role: .cancel) {}
        } message: { Text("Leave it empty to go back to the first message.") }
        .confirmationDialog("Move this session to the Trash?", isPresented: Binding { trashing != nil } set: { if !$0 { trashing = nil } }, presenting: trashing) { s in
            Button("Move to Trash", role: .destructive) { do { try FileManager.default.trashItem(at: s.url, resultingItemURL: nil) } catch { store.message = error.localizedDescription }; store.saved = Saved.list() }
        } message: { Text($0.title) }
    }
    // the tag comes last: a row with .badge after its .tag cannot be selected
    func item(_ t: String, _ i: String, _ c: Color, _ p: Page, badge: Int = 0) -> some View { Label { Text(t) } icon: { Tile(symbol: i, color: c) }.badge(badge).tag(p) }
    func row(_ a: String, _ b: String) -> some View { VStack(alignment: .leading, spacing: 1) { Text(a.isEmpty ? "Untitled" : a).lineLimit(1); Text(b).font(.caption).foregroundStyle(.secondary).lineLimit(1) } }
}

struct Detail: View {
    @Environment(Store.self) private var store
    var body: some View {
        switch store.page {
        case .models: ModelsPage()
        case .activity: ActivityPage()
        case .claude: ClaudePage()
        case .settings: SettingsPage()
        case .cache: CachePage()
        case .search: SearchPage()
        case .tools: ToolsPage()
        case .session(let id): if let s = store.sessions.first(where: { $0.id == id }) { SessionPage(session: s).id(id) }
        case .pictures: PicturesPage()
        case .documents: DocumentsPage()
        case .engine: EnginePage()
        case .home, nil: HomePage()
        }
    }
}
