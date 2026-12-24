// The smaller pages: activity, Claude Code, prompt cache, web search, tools.
import SwiftUI

struct ActivityPage: View {
    @Environment(Store.self) private var store
    var body: some View {
        let e = store.engine
        VStack(alignment: .leading, spacing: 0) {
            if e.requests.contains(where: { $0.tokens >= 8 }) { SpeedChart(requests: e.requests).card().padding(14) }
            Table(e.requests.reversed()) {
                TableColumn("Time") { Text($0.at, format: .dateTime.hour().minute().second()) }.width(70)
                TableColumn("Prompt") { Text($0.prompt, format: .number) }.width(70)
                TableColumn("Reused") { Text($0.prompt > 0 ? Double($0.cached) / Double($0.prompt) : 0, format: .percent.precision(.fractionLength(0))) }.width(60)
                TableColumn("Prefill") { Text("\($0.prefill, specifier: "%.1f") s") }.width(60)
                TableColumn("Written") { Text($0.tokens, format: .number) }.width(60)
                TableColumn("Tokens/s") { Text($0.speed, format: .number.precision(.fractionLength(1))) }.width(65)
                TableColumn("Ended with") { Text($0.end.replacingOccurrences(of: "_", with: " ")) }
            }.overlay { if e.requests.isEmpty { ContentUnavailableView("No Requests Yet", systemImage: "waveform.path.ecg", description: Text("Each reply of the engine appears here with its speed.")) } }
            Divider()
            HStack { Text("Engine log").font(.headline); Spacer(); if !e.mode.isEmpty { Button("Show File in Finder") { NSWorkspace.shared.activateFileViewerSelecting([Paths.log(e.mode)]) } } }.padding(10)
            Console(text: e.log.suffix(500).joined(separator: "\n")).frame(height: 220)
        }.navigationTitle("Activity")
    }
}
struct Console: View {
    let text: String
    var body: some View {
        ScrollView { Text(text.isEmpty ? "Nothing yet" : text).font(.caption.monospaced()).textSelection(.enabled).frame(maxWidth: .infinity, alignment: .leading).padding(10) }.defaultScrollAnchor(.bottom).defaultScrollAnchor(.top, for: .alignment).background(.background.secondary)
    }
}

struct ClaudePage: View {
    @Environment(Store.self) private var store
    @AppStorage("claudeFolder") private var folder = ""
    @AppStorage("claudeArguments") private var arguments = ""
    /// as tools/cc.sh sets it, for the server that runs; the key stays in its file
    static func script(folder: String, port: Int, context: Int, name: String, arguments: String) -> String {
        """
        cd \(shellQuoted(folder)) || exit 1
        export PATH="$HOME/.local/bin:/opt/homebrew/bin:/usr/local/bin:$PATH"
        export ANTHROPIC_BASE_URL=http://127.0.0.1:\(port) ANTHROPIC_AUTH_TOKEN="$(cat \(shellQuoted(Paths.key.path)))"
        export ANTHROPIC_MODEL=\(shellQuoted(name)) ANTHROPIC_DEFAULT_HAIKU_MODEL=\(shellQuoted(name))
        export CLAUDE_CODE_MAX_CONTEXT_TOKENS=\(context) CLAUDE_CODE_MAX_OUTPUT_TOKENS=\(min(16000, context / 4)) API_TIMEOUT_MS=1800000
        export CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1 CLAUDE_CODE_AUTO_MODE_SERVER=0
        exec claude \(arguments)
        """
    }
    var body: some View {
        let e = store.engine
        Form {
            Section {
                Text("Runs Claude Code in Terminal on the local engine. Nothing is sent to Anthropic's models, and your usual Claude Code setup stays as it is.").foregroundStyle(.secondary)
                LabeledContent("Project") { Text(folder.isEmpty ? "None" : folder).lineLimit(1).truncationMode(.middle); Button("Choose…") { if let u = pickFolder("Choose") { folder = u.path } } }
                TextField("Extra arguments", text: $arguments, prompt: Text("--continue"))
                Button("Open in Terminal") {
                    do { try openInTerminal(Self.script(folder: folder, port: e.port, context: e.context, name: e.family?.id ?? "local", arguments: arguments), name: "Claude Code") } catch { store.message = error.localizedDescription }
                }.buttonStyle(.borderedProminent).disabled(folder.isEmpty || e.state != .running)
                if e.state != .running { Text("Start the engine first.").font(.caption).foregroundStyle(.secondary) }
                else if e.context < 65536 { Label("Claude Code's own instructions take about 10-20K tokens: a context of 64K or more is advised.", systemImage: "exclamationmark.triangle").foregroundStyle(.orange) }
            }
        }.formStyle(.grouped).navigationTitle("Claude Code")
    }
}

struct Snapshot: Identifiable { let url: URL, family: String, tokens: Int, bytes: Int64, used: Date; var id: URL { url }
    static func list(_ cache: URL = Paths.cache) -> [Snapshot] {
        families.flatMap { f in
            ((try? FileManager.default.contentsOfDirectory(at: cache.appending(path: f.cacheFolder), includingPropertiesForKeys: nil)) ?? []).filter { $0.pathExtension == "qsnap" }.compactMap { u in
                guard let h = try? FileHandle(forReadingFrom: u), let d = try? h.read(upToCount: 8), d.count == 8 else { return nil }
                try? h.close()
                let n = d.withUnsafeBytes { $0.loadUnaligned(fromByteOffset: 4, as: UInt32.self) }
                let at = (try? FileManager.default.attributesOfItem(atPath: u.path))?[.modificationDate] as? Date
                return Snapshot(url: u, family: f.name, tokens: Int(n), bytes: fileSize(u) ?? 0, used: at ?? .distantPast)
            }
        }.sorted { $0.used > $1.used }
    }
}
struct CachePage: View {
    @Environment(Store.self) private var store
    @State private var list: [Snapshot] = []
    @State private var picked: Set<URL> = []
    @State private var asking = false
    var body: some View {
        VStack(alignment: .leading, spacing: 0) {
            Text("System prompts already read by a model. A new session starts from them in about a second instead of reading the instructions again. Removing one only makes the next start slower.").foregroundStyle(.secondary).padding()
            Table(list, selection: $picked) {
                TableColumn("Model", value: \.family)
                TableColumn("Tokens") { Text($0.tokens, format: .number) }
                TableColumn("Size") { Text(gb($0.bytes)) }
                TableColumn("Last used") { Text($0.used, format: .relative(presentation: .named)) }
            }.overlay { if list.isEmpty { ContentUnavailableView("Nothing Kept Yet", systemImage: "internaldrive") } }
            HStack {
                Text("\(list.count) \(list.count == 1 ? "file" : "files"), \(gb(list.map(\.bytes).reduce(0, +)))").foregroundStyle(.secondary); Spacer()
                Button(picked.isEmpty ? "Move All to Trash…" : "Move \(picked.count) to Trash…") { asking = true }.disabled(list.isEmpty)
            }.padding(10)
        }
        .navigationTitle("Prompt Cache").onAppear { list = Snapshot.list() }
        .confirmationDialog("Move \(picked.isEmpty ? list.count : picked.count) saved prompts to the Trash?", isPresented: $asking) {
            Button("Move to Trash", role: .destructive) {
                for s in list where picked.isEmpty || picked.contains(s.url) { do { try FileManager.default.trashItem(at: s.url, resultingItemURL: nil) } catch { store.message = error.localizedDescription } }
                picked = []; list = Snapshot.list()
            }
        }
    }
}

struct SearchPage: View {
    @Environment(Store.self) private var store
    @State private var result: (ok: Bool, text: String)?
    @State private var working = false
    static let local = "http://127.0.0.1:8888"
    var body: some View {
        @Bindable var store = store
        Form {
            Section {
                Text("The model can search the web through SearXNG, a search engine that runs on your Mac. Leave the address empty to turn web search off.").foregroundStyle(.secondary)
                TextField("SearXNG address", text: $store.searxng, prompt: Text(Self.local))
                HStack {
                    Button("Test") { Task { await test() } }.disabled(store.searxng.isEmpty || working)
                    if working { ProgressView().controlSize(.small) }
                    if let r = result { Label(r.text, systemImage: r.ok ? "checkmark.circle.fill" : "xmark.octagon.fill").foregroundStyle(r.ok ? .green : .red) }
                }
                Text("A change applies the next time the engine starts.").font(.caption).foregroundStyle(.secondary)
            }
            Section("SearXNG in Docker") {
                HStack {
                    Button("Start") { docker() }.disabled(store.job.running)
                    Button("Stop") { store.job.start("SearXNG", ["docker", "stop", "searxng"]) }.disabled(store.job.running)
                }
                if store.job.title == "SearXNG" { Console(text: store.job.output).frame(height: 120) }
            }
        }.formStyle(.grouped).navigationTitle("Web Search")
    }
    func docker() {   // the README's command; an existing container is only started
        let make = "docker start searxng 2>/dev/null || SEARXNG_SECRET=$(openssl rand -hex 32) docker run -d --name searxng -p 127.0.0.1:8888:8080 -e SEARXNG_SECRET -v \"$PWD/tools/searxng/settings.yml:/etc/searxng/settings.yml:ro\" searxng/searxng"
        store.job.start("SearXNG", ["sh", "-c", make]) { if $0 == 0, store.searxng.isEmpty { store.searxng = Self.local } }
    }
    func test() async {
        working = true; defer { working = false }
        guard let u = URL(string: store.searxng)?.appending(path: "search").appending(queryItems: [.init(name: "q", value: "weather"), .init(name: "format", value: "json")]) else { result = (false, "Not an address"); return }
        do {
            let (d, r) = try await URLSession.shared.data(for: URLRequest(url: u, timeoutInterval: 15)), st = (r as? HTTPURLResponse)?.statusCode ?? 0
            let n = (parseJSON(d)?["results"] as? [Any])?.count
            result = n.map { ($0 > 0, "\($0) results") } ?? (false, st == 403 ? "The JSON format is off in its settings" : "Unexpected answer (\(st))")
        } catch { result = (false, error.localizedDescription) }
    }
}

struct ToolsPage: View {
    @Environment(Store.self) private var store
    @State private var repo = Paths.repo.path
    @State private var shelf = Shelf().root.path
    var body: some View {
        let j = store.job, qwen = "models/" + families[0].files[0].local, busy = j.running || store.engine.active || !store.engine.others.isEmpty || store.painter.working
        VStack(spacing: 0) {
            Form {
                Section("Pictures and documents") {
                    LabeledContent("Folder") { Text(shelf).lineLimit(1).truncationMode(.middle); Button("Choose…") { if let u = pickFolder("Choose") { UserDefaults.standard.set(u.path, forKey: "shelf"); shelf = u.path; store.picture = nil; store.document = nil; store.shelf.refresh() } } }
                    Text("Files already saved stay where they are.").font(.caption).foregroundStyle(.secondary)
                }
                Section("Repository") {
                    LabeledContent("Folder") { Text(repo).lineLimit(1).truncationMode(.middle); Button("Choose…") {
                        guard let u = pickFolder("Choose") else { return }
                        guard FileManager.default.fileExists(atPath: u.appending(path: "tools/metalmoe_server.c").path) else { store.message = "This is not the MetalMoE repository."; return }
                        UserDefaults.standard.set(u.path, forKey: "repo"); repo = u.path; Task { await store.refresh() }
                    } }
                    HStack {
                        Button("Build") { j.start("Build", ["make", "build/metalmoe_server", "build/metalmoe_agent", "build/gguf_dump"]) }.disabled(busy).help("Build the engine and the agent")
                        Button("Run Checks") { j.start("Checks", ["make", "check"]) }.disabled(busy).help("The tests that need no model")
                        Button("Inspect a Model File…") { if let u = pickFiles("Inspect").first { j.start("Inspect", [Paths.build("gguf_dump"), u.path, "tensors"]) } }.disabled(j.running)
                    }
                }
                Section("Measure Qwen4") {
                    HStack {
                        Button("Speed") { j.start("Speed", ["sh", "-c", "make build/gpu_bench && ./build/gpu_bench \"$0\"", qwen]) }
                        Button("Perplexity of a Text…") { if let u = pickFiles("Measure").first { j.start("Perplexity", ["sh", "-c", "make build/ppl && ./build/ppl \"$0\" \"$1\"", qwen, u.path]) } }
                        Button("Expert Use of a Text…") { if let u = pickFiles("Measure").first { j.start("Experts", ["sh", "-c", "make build/expert_stats && ./build/expert_stats \"$0\" \"$1\"", qwen, u.path]) } }
                    }.disabled(busy || store.library.sizes[families[0].files[0].local] == nil)
                    Text("These load the model by themselves, so the engine must be off.").font(.caption).foregroundStyle(.secondary)
                }
            }.formStyle(.grouped)   // never .fixedSize: the window would grow taller than the screen
            HStack { Text(j.title.isEmpty ? "Output" : j.title).font(.headline); if j.running { ProgressView().controlSize(.small) }; Spacer(); Button("Stop") { j.stop() }.disabled(!j.running) }.padding(10)
            Console(text: j.output)
        }.navigationTitle("Tools")
    }
}
