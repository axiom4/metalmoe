import SwiftUI

struct EnginePage: View {
    @Environment(Store.self) private var store
    var body: some View {
        @Bindable var store = store
        let e = store.engine
        Form {
            Section("Model") {
                Picker("Model", selection: $store.chosen) {
                    ForEach(families) { f in Text(f.name + (store.library.ready(f) ? "" : " (not downloaded)")).tag(f.id) }
                    ForEach(store.library.others.filter { $0.family != nil }) { Text($0.file).tag($0.file) }
                }
                if let l = store.launch {
                    Text(l.family.about).foregroundStyle(.secondary)
                    LabeledContent("Memory", value: String(format: "about %.0f GB needed", l.memory) + (e.available > 0 ? String(format: ", %.0f GB available", e.available) : ""))
                    if !e.active, e.available > 0, l.memory + 2 > e.available { note("Memory is short: macOS will swap and replies will be slow. Close large applications or lower the context.", "exclamationmark.triangle.fill", .orange) }
                    if !store.library.ready(l.family), l.family.id == store.chosen { Button("Download It in Models") { store.page = .models } }
                }
            }
            switch e.state {
            case .failed(let m): Section { note(m, "xmark.octagon.fill", .red) }
            case .running where e.outside: Section { note("This server was started outside this window (process \(e.pid), port \(String(e.port))). Sessions can use it.", "info.circle.fill", .blue) }
            case .running where e.launched != nil && e.launched != store.launch: Section { note("The choices below apply the next time the engine starts.", "arrow.clockwise.circle.fill", .blue) }
            default: EmptyView()
            }
            if !store.strangers.isEmpty { Section { ForEach(store.strangers) { note("\($0.name) (process \($0.pid)) has a model in memory. Two models do not fit together.", "exclamationmark.triangle.fill", .orange) } } }
            if let l = store.launch { OptionsForm(options: Binding { store[store.chosen] } set: { store[store.chosen] = $0 }, launch: l) }
            Section("Server") {
                LabeledContent("Port") { TextField("Port", value: $store.port, format: .number.grouping(.never)).labelsHidden().frame(width: 80) }
                Toggle("Keep the engine running after quitting", isOn: $store.keepRunning)
                if let l = store.launch { Command_(l) }
            }
        }.formStyle(.grouped).navigationTitle("Engine")
    }
    func note(_ t: String, _ icon: String, _ c: Color) -> some View { Label { Text(t).textSelection(.enabled) } icon: { Image(systemName: icon).foregroundStyle(c) } }
    @ViewBuilder func Command_(_ l: Launch) -> some View {
        let a = l.arguments { store.library.sizes[$0] != nil }
        let line = (l.environment.sorted { $0.key < $1.key }.map { "\($0.key)=\(shellQuoted($0.value))" } + ["./build/metalmoe_server"] + a.map(shellQuoted)).joined(separator: " ")
        DisclosureGroup("Command line") { Text(line).font(.callout.monospaced()).textSelection(.enabled).frame(maxWidth: .infinity, alignment: .leading) }
    }
}

struct OptionsForm: View {
    @Binding var options: Options
    let launch: Launch
    var body: some View {
        let f = launch.family
        Section("Behavior") {
            Picker("Context", selection: $options.context) { Text("Auto").tag(0); ForEach([16384, 32768, 65536, 131072, 262144], id: \.self) { Text("\($0 / 1024)K tokens").tag($0) } }
            Picker("Thinking", selection: $options.effort) { Text("Off").tag("off"); Text("Low").tag("low"); Text("High").tag("high"); Text("Very high").tag("xhigh") }
            Toggle("Set the temperature", isOn: Binding { options.temperature != nil } set: { options.temperature = $0 ? (f.id == "mistral" ? 1 : 0.6) : nil })
            if let t = options.temperature { LabeledContent("Temperature") { Slider(value: Binding { t } set: { options.temperature = ($0 * 20).rounded() / 20 }, in: 0...1.5).frame(maxWidth: 220); Text(t, format: .number.precision(.fractionLength(2))).monospacedDigit() } }
        }
        Section("Speed and memory") {
            if f.file(.drafter) != nil { Toggle("Speculative decoding with the drafter", isOn: $options.drafter) }
            if f.file(.encoder) != nil { Toggle("Read pictures and scanned PDFs", isOn: $options.encoder) }
            Toggle("Keep system prompts on disk", isOn: $options.snapshots)
            if launch.hasExpertCache {
                Picker("Expert cache", selection: $options.cache) {
                    Text("Automatic").tag("auto")
                    if f.id == "qwen" { Text("Off (whole model in memory)").tag("off") }
                    ForEach([4, 6, 8, 10, 12, 15], id: \.self) { Text("\($0) GB").tag("\($0)") }
                }
            }
            if launch.hasWorkers { Stepper("Parallel workers: \(options.workers)", value: $options.workers, in: 1...8) }
            if f.id == "qwen" { Toggle("Smaller context memory (8-bit)", isOn: $options.smallKV) }
        }
        Section("Advanced") {
            if Launch.editFile(f) != nil, !launch.own { Toggle("Apply the uncensored edit", isOn: $options.edit) }
            VStack(alignment: .leading) {
                Text("Environment variables, NAME=value on each line")
                TextEditor(text: $options.extra).font(.callout.monospaced()).frame(height: 54).accessibilityLabel("Environment variables")
            }
        }
    }
}

struct ModelsPage: View {
    @Environment(Store.self) private var store
    @State private var address = ""
    @State private var removing: [String] = []
    var body: some View {
        let lib = store.library
        Form {
            ForEach(catalogue) { f in
                Section {
                    HStack(spacing: 12) {
                        Tile(symbol: Look.symbol(f.id), color: Look.tint(f.id), size: 34)
                        VStack(alignment: .leading) { Text(f.name).font(.headline); Text(f.about).foregroundStyle(.secondary) }
                        Spacer()
                        if inUse(f) { Text("In use").foregroundStyle(.green) }
                        else if lib.ready(f) { Button("Use") { if f.id == pictureModel.id { store.page = .pictures } else { store.chosen = f.id; store.page = .engine } } }
                        if f.files.contains(where: { !lib.has($0) && lib.downloads[$0.local]?.active != true }) { Button("Download All") { f.files.filter { !lib.has($0) }.forEach(lib.download) } }
                        Menu("More", systemImage: "ellipsis.circle") {
                            Button("Verify Files") { Task { for x in f.files where lib.has(x) { await lib.verify(x) } } }
                            Button("Move to Trash…", role: .destructive) { removing = f.files.map(\.local).filter { lib.sizes[$0] != nil } }.disabled(inUse(f))
                        }.labelStyle(.iconOnly).menuStyle(.borderlessButton).fixedSize()
                    }
                    ForEach(f.files) { FileRow(file: $0) }
                }
            }
            Section("Other files in the models folder") {
                if lib.others.isEmpty { Text("None").foregroundStyle(.secondary) }
                ForEach(lib.others) { o in
                    HStack {
                        VStack(alignment: .leading) { Text(o.file); Text("\(families.first { $0.id == o.family }?.name ?? o.arch) · \(gb(o.bytes))").font(.caption).foregroundStyle(.secondary) }
                        Spacer()
                        if o.family != nil { Button("Use") { store.chosen = o.file; store.page = .engine } }
                        Button("Move to Trash…", systemImage: "trash") { removing = [o.file] }.labelStyle(.iconOnly).buttonStyle(.borderless).disabled(store.engine.active && store.engine.launched?.file == o.file)
                    }
                }
                ForEach(lib.downloads.values.filter { d in !catalogue.contains { $0.files.contains(d.file) } }.sorted { $0.file.local < $1.file.local }) { FileRow(file: $0.file) }
            }
            Section("Add a model") {
                HStack {
                    TextField("Hugging Face address", text: $address, prompt: Text("owner/repository/file.gguf")).onSubmit(get)
                    Button("Download", action: get).disabled(Library.parse(address) == nil)
                }
                HStack {
                    Button("Add a File or Folder on This Mac…") { add(nil) }
                    Button("Add from hf's Downloads…") { add(Library.defaultHub) }.help("What hf download fetched without --local-dir")
                }
                Text("The engine runs GGUF files of the first four families above. Files on this Mac are linked, not copied; what hf download puts in its own folder is linked by itself.").font(.caption).foregroundStyle(.secondary)
            }
            Section { LabeledContent("Free on this disk", value: gb(lib.free)); Button("Show Models Folder in Finder") { NSWorkspace.shared.open(Paths.models) } }
        }
        .formStyle(.grouped).navigationTitle("Models").task { await lib.refresh() }
        .confirmationDialog("Move \(removing.count) file\(removing.count == 1 ? "" : "s") (\(gb(removing.compactMap { lib.sizes[$0] }.reduce(0, +)))) to the Trash?", isPresented: Binding { !removing.isEmpty } set: { if !$0 { removing = [] } }) {
            Button("Move to Trash", role: .destructive) { let r = removing; Task { await lib.trash(r) } }
        } message: { Text(removing.joined(separator: "\n") + "\n\nThe space is freed when you empty the Trash.") }
    }
    func inUse(_ f: Family) -> Bool { f.id == pictureModel.id ? store.painter.pid > 0 : store.engine.active && store.engine.family?.id == f.id }
    func add(_ at: URL?) { if let u = pickFiles("Add", folders: true, at: at).first { Task { await store.library.add(u) } } }
    func get() { if let m = Library.parse(address) { if store.library.has(m) { store.library.error = "\(m.local) is already in the models folder." } else { store.library.download(m); address = "" } } }
}

struct FileRow: View {
    @Environment(Store.self) private var store
    let file: ModelFile
    var body: some View {
        let lib = store.library, d = lib.downloads[file.local], here = lib.has(file)
        HStack(spacing: 10) {
            Image(systemName: here ? "checkmark.circle.fill" : "circle.dashed").foregroundStyle(here ? .green : .secondary).accessibilityLabel(here ? "On this Mac" : "Not downloaded")
            VStack(alignment: .leading, spacing: 3) {
                Text(file.local).lineLimit(1).truncationMode(.middle)
                if let d { state(d) } else { Text(detail(here)).font(.caption).foregroundStyle(.secondary) }
            }
            Spacer()
            if let d {
                if d.phase == .loading { icon("Pause", "pause.fill") { lib.pause(file.local) } }
                if !d.active { icon("Resume", "arrow.clockwise") { lib.download(file) }; icon("Discard", "xmark") { lib.discard(file.local) } }
            } else if !here { icon("Download", "arrow.down.circle") { lib.download(file) } }
        }
    }
    func icon(_ t: String, _ i: String, _ a: @escaping () -> Void) -> some View { Button(t, systemImage: i, action: a).labelStyle(.iconOnly).buttonStyle(.borderless).help(t) }
    func detail(_ here: Bool) -> String {
        let what = switch file.role { case .model: "Model"; case .drafter: "Drafter, for speculative decoding"; case .encoder: "Image encoder"; case .edit: "Uncensored edit"; case .words: "Reads the description"; case .pixels: "Autoencoder: from the model's numbers to pixels" }
        var t = what + " · " + gb(store.library.sizes[file.local] ?? file.bytes)
        if !here, let p = store.library.unfinished(file) { t += " · \(gb(p)) already here" }
        switch store.library.checks[file.local] {
        case .running: t += " · checking…"
        case .good(let x): t += " · verified" + (x > 0 ? ", with \(gb(x)) of unused data at its end" : "")
        case .bad: t += " · does not match the published file"
        case .failed(let m): t += " · " + m
        case nil: break
        }
        return t
    }
    @ViewBuilder func state(_ d: Download) -> some View {
        switch d.phase {
        case .loading, .paused:
            ProgressView(value: Double(d.done), total: Double(max(d.total, d.done, 1)))
            Text("\(gb(d.done)) of \(d.total > 0 ? gb(d.total) : "?")" + (d.phase == .paused ? " · paused" : d.speed > 0 ? " · \(gb(Int64(d.speed)))/s" : "")).font(.caption).foregroundStyle(.secondary).monospacedDigit()
        case .checking: Text("Checking the file…").font(.caption).foregroundStyle(.secondary)
        case .failed(let m): Text(m).font(.caption).foregroundStyle(.red)
        }
    }
}
