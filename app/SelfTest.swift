// MetalMoE --selftest: the app's logic, with no window, no model and nothing outside a temporary folder.
// MetalMoE --render DIR: pictures of the pages with sample data, drawn without showing a window.
import AppKit
import CoreImage.CIFilterBuiltins
import PDFKit
import SwiftUI

func selftest() -> Never {
    Task { exit(await runChecks() ? 0 : 1) }
    RunLoop.main.run(); exit(1)
}
private func runChecks() async -> Bool {
    var bad = 0
    func check(_ ok: Bool, _ what: String, line: Int = #line) { if !ok { bad += 1; print("FAIL \(what) (line \(line))") } }
    let tmp = FileManager.default.temporaryDirectory.appending(path: "metalmoe-app-\(UUID().uuidString)")
    try? FileManager.default.createDirectory(at: tmp, withIntermediateDirectories: true)
    defer { try? FileManager.default.removeItem(at: tmp) }

    // the server's arguments: those of tools/cc.sh, and only what each family takes
    let H = Paths.cache.path, f = Dictionary(uniqueKeysWithValues: families.map { ($0.id, $0) })
    func launch(_ id: String, _ o: Options = Options()) -> Launch { Launch(family: f[id]!, file: f[id]!.file(.model)!.local, options: o) }
    check(launch("qwen").arguments { _ in true } == ["models/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf", "models/mtp-Qwen4-35B-A3B-Q8_0.gguf", "-s", "\(H)/metalmoe", "-v", "models/mmproj-Qwen4-35B-A3B-BF16.gguf", "-p", "8090", "-c", "131072", "-e", "high"], "qwen's arguments")
    check(launch("inkling").arguments { _ in false } == ["models/Inkling-2-Mini-UD-Q4_K_M.gguf", "-s", "\(H)/metalmoe-inkling", "-p", "8090", "-c", "131072", "-e", "high"], "missing files are left out")
    var o = Options(); o.workers = 3; o.cache = "off"; o.edit = true; o.temperature = 0.5; o.extra = "A=b=c\nnothing\nMETALMOE_PROF=1"
    check(!launch("glimmer", o).arguments { _ in true }.contains("-n") && !launch("mistral", o).arguments { _ in true }.contains("-n"), "no workers for Glimmer and Mistral")
    check(launch("qwen", o).arguments { _ in true }.suffix(4) == ["-t", "0.50", "-n", "3"], "temperature and workers")
    check(launch("qwen", o).environment == ["METALMOE_ABLATE": "models/uncensored-edit.safetensors", "A": "b=c", "METALMOE_PROF": "1"], "environment")
    check(launch("qwen").environment == ["METALMOE_EXPERT_CACHE_GB": "auto"] && launch("inkling").environment.isEmpty, "expert cache only where there is one")
    check(launch("qwen", o).mode == "qwen-ablated" && launch("glimmer").mode == "glimmer", "names of cc.sh")
    check(Set(families.flatMap(\.files).map(\.local)).count == families.flatMap(\.files).count && families.flatMap(\.files).allSatisfy { $0.sha.count == 64 && $0.bytes > 0 }, "catalogue")

    // the log and the list of programs
    let r = Request("11948 prompt tokens (8768 cached), prefill 11.8 s (cache 0.2 s, snapshots 0.3 s), 13 tokens at 17.5 tok/s, end_turn, expert loads 5032 prefill + 346 decode", id: 1)
    check(r?.prompt == 11948 && r?.cached == 8768 && r?.prefill == 11.8 && r?.tokens == 13 && r?.speed == 17.5 && r?.end == "end_turn", "request line")
    check(Request("GET /", id: 1) == nil, "other lines")
    let ps = ModelProcess.parse("  12 ./build/metalmoe_server models/a.gguf -p 8091 -c 4096\n 13 /x y/build/metalmoe_server m --worker\n 14 /x y/build/metalmoe_agent --json --url http://a\n 15 /x y/build/metalmoe_agent -m qwen\n 16 vim metalmoe_server.c\n 17 /bin/zsh -c /a/build/metalmoe_server x\n 18 /a/ppl.app/x\n")
    check(ps.map(\.pid) == [12, 15] && ps[0].value("-p") == "8091" && ps[0].value("-c") == "4096", "programs with a model")

    // the agent's events
    let tree = tmp.appending(path: "tree")
    try? FileManager.default.createDirectory(at: tree.appending(path: "sub"), withIntermediateDirectories: true)
    try? FileManager.default.createDirectory(at: tree.appending(path: ".git"), withIntermediateDirectories: true)
    for n in ["a10.txt", "a2.txt", "run.command"] { try? "hi".write(to: tree.appending(path: n), atomically: true, encoding: .utf8) }
    try? Data([0, 1]).write(to: tree.appending(path: "bin"))
    check(folderContents(tree).map(\.url.lastPathComponent) == ["sub", "a2.txt", "a10.txt", "bin", "run.command"], "the files of a folder")
    check(fileText(tree.appending(path: "a2.txt")) == "hi" && fileText(tree.appending(path: "bin")) == nil && fileText(tree.appending(path: "sub")) == nil, "what is shown as text")
    check(safeToOpen(tree.appending(path: "a2.txt")) && !safeToOpen(tree.appending(path: "run.command")), "nothing that runs is opened")
    let s = AgentSession(tmp)
    func ev(_ t: String) { s.receive(Data(t.utf8)) }
    ev("{\"ev\":\"hello\",\"session\":\"ab\",\"ctx\":1000,\"mode\":\"plan\",\"commands\":[{\"name\":\"/compact\",\"desc\":\"x\"}]}\n{\"ev\":\"add\",\"i\":0,\"kind\":\"text\",\"te")
    check(s.session == "ab" && s.entries.isEmpty, "half a line waits")
    ev("xt\":\"à\"}\n{\"ev\":\"append\",\"i\":0,\"text\":\"b\"}\n{\"ev\":\"append\",\"i\":7,\"text\":\"b\"}\nnot json\n{\"ev\":\"later\"}\n")
    check(s.entries.map(\.text) == ["àb"], "text in pieces, an entry that is not there")
    ev("{\"ev\":\"add\",\"i\":1,\"kind\":\"tool\",\"text\":\"Bash(ls)\"}\n{\"ev\":\"tool\",\"i\":1,\"name\":\"Bash\",\"input\":{\"command\":\"ls\"}}\n{\"ev\":\"ask\",\"id\":3,\"title\":\"Run?\",\"options\":[\"Yes\",\"No\"]}\n")
    check(s.entries.last?.tool == "Bash" && s.entries.last!.input.contains("\"ls\"") && s.ask?.id == 3, "a tool and a question")
    ev("{\"ev\":\"busy\",\"label\":\"Thinking\"}\n"); check(s.ask == nil && s.busy == "Thinking", "a question closed by what follows")
    var calls: [String] = []; s.calls = { calls.append($0) }; ev("{\"ev\":\"ask\",\"id\":4,\"title\":\"Sure?\",\"options\":[]}\n{\"ev\":\"input\"}\n"); check(calls == ["Sure?"], "a question calls the user, an idle session does not")
    ev("{\"ev\":\"files\",\"files\":[\"src/a.c\",\"my file.c\"]}\n{\"ev\":\"input\",\"text\":\"again\"}\n"); check(s.waiting && s.draft == "again" && s.busy == nil, "a draft to edit")
    s.draft = "/com"; check(s.suggestions.map(\.name) == ["/compact"], "commands"); s.draft = "see @my"; s.accept(s.suggestions[0]); check(s.draft == "see @\"my file.c\" ", "files")
    let saved = Saved.head(Data("{\"id\": \"x1\", \"cwd\": \"/p\", \"title\": \"say \\\", \\\"messages\\\": \\\"\", \"updated\": 5, \"messages\": [{\"role\"".utf8), tmp)
    check(saved?.id == "x1" && saved?.updated == Date(timeIntervalSince1970: 5), "start of a session's file")

    check(markdown("# T\na\nb\n\n- x\n  1. y\n- [x] z\n|a|b|\n|-|:-:|\n|1|2|\n```c\n# no\n```\n```\nopen") ==
          [.heading(1, "T"), .text("a\nb"), .item(0, "•", "x"), .item(1, "1.", "y"), .item(0, "☑", "z"), .table([["a", "b"], ["1", "2"]]), .code("# no"), .code("open")], "markdown")

    // settings: what the app does not know stays; a file changed elsewhere or broken is not written over
    let u = tmp.appending(path: "h/settings.json"), sf = SettingsFile(u)
    sf.setText("{\"permissions\": {\"deny\": [\"A\"]}, \"other\": {\"n\": 1}}"); sf.setRules("deny", ["A", "B"]); sf.defaultMode = "plan"
    sf.addHook("PreToolUse", "Edit", "one"); sf.addHook("PreToolUse", "", "two"); check(sf.hooks.map(\.command) == ["one", "two"], "hooks"); sf.remove(sf.hooks[0])
    let back = SettingsFile(u); check(back.rules("deny") == ["A", "B"] && back.defaultMode == "plan" && back.hooks.map(\.command) == ["two"] && (back.json["other"] as? JSON)?["n"] as? Int == 1, "settings")
    try? "{\"env\": {}}".write(to: u, atomically: true, encoding: .utf8); sf.setRules("deny", []); check(sf.error != nil && (try? String(contentsOf: u, encoding: .utf8)) == "{\"env\": {}}", "changed elsewhere")
    try? "{oops".write(to: u, atomically: true, encoding: .utf8); let br = SettingsFile(u); br.setRules("deny", ["X"]); check(br.broken && (try? String(contentsOf: u, encoding: .utf8)) == "{oops", "broken file")
    check(ServersForm.words("npx -y 'a b' \"\"") == ["npx", "-y", "a b", ""], "words of a command")
    check(shellQuoted("a b'c") == "'a b'\\''c'" && shellQuoted("/x-1.y") == "/x-1.y", "quoting")
    let sh = await run(["bash", "-n", "-c", ClaudePage.script(folder: "/a b'c", port: 1, context: 65536, name: "qwen", arguments: "")]); check(sh.status == 0, "Claude Code's script")

    // models: addresses, a download cut in two, a wrong checksum
    check(Library.parse("https://huggingface.co/o/r/resolve/main/d/m.gguf?download=true")?.path == "d/m.gguf" && Library.parse("o/r/m.gguf")?.repo == "o/r", "addresses")
    check(["", "x.gguf", "o/r/../m.gguf", "o/r/m.txt", "o/r/m n.gguf"].allSatisfy { Library.parse($0) == nil }, "addresses refused")
    check(Library.architecture("general.architecture = \"clip\"\n") == "clip", "architecture")
    let body = Data((0..<300_000).map { UInt8(truncatingIfNeeded: $0 &* 31) }), src = tmp.appending(path: "src"); try? body.write(to: src)
    let sha = try? await sha256(src, first: .max), port = serve(body)
    check((try? await sha256(src, first: 0)) == "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855", "sha256")
    func fetch(_ name: String, sha: String, have: Int) async -> (Download, Bool) {
        let part = tmp.appending(path: name); if have > 0 { try? body.prefix(have).write(to: part) }
        let d = Download(ModelFile(role: .model, repo: "o/r", path: "m", local: name, bytes: Int64(body.count), sha: sha), part: part); var done = false
        d.start(from: URL(string: "http://127.0.0.1:\(port)/m")!) { done = true }
        for _ in 0..<100 { if done { break }; if case .failed = d.phase { break }; try? await Task.sleep(for: .milliseconds(50)) }
        return (d, done)
    }
    for have in [0, 100_000, body.count] { let (d, ok) = await fetch("m\(have)", sha: sha ?? "", have: have); check(ok && (try? Data(contentsOf: d.part)) == body, "download from \(have): \(d.phase)") }
    let (d, ok) = await fetch("wrong", sha: String(repeating: "0", count: 64), have: 5); check(!ok && !FileManager.default.fileExists(atPath: d.part.path), "a wrong checksum is refused")
    // pictures: the edits' geometry and colours, formats, transparency, the shelf's names
    let red = CIImage(color: .red).cropped(to: CGRect(x: 0, y: 0, width: 50, height: 40)), pic = red.composited(over: CIImage(color: .blue).cropped(to: CGRect(x: 0, y: 0, width: 100, height: 40)))   // left red, right blue
    func pixel(_ i: CIImage, _ x: Int, _ y: Int) -> [UInt8] { var b = [UInt8](repeating: 0, count: 4); Photo.context.render(i, toBitmap: &b, rowBytes: 4, bounds: CGRect(x: x, y: y, width: 1, height: 1), format: .RGBA8, colorSpace: CGColorSpace(name: CGColorSpace.sRGB)!); return b }
    func isRed(_ p: [UInt8]) -> Bool { p[0] > 150 && p[2] < 100 }
    var pe = PhotoEdit(); check(pe.apply(pic).extent == pic.extent && isRed(pixel(pe.apply(pic), 5, 5)), "a picture left as it is")
    pe.turns = 1; var pr = pe.apply(pic); check(pr.extent == CGRect(x: 0, y: 0, width: 40, height: 100) && isRed(pixel(pr, 5, 95)) && !isRed(pixel(pr, 5, 5)), "turned right: the left side goes up")
    pe.turns = -1; pr = pe.apply(pic); check(isRed(pixel(pr, 5, 5)), "turned left"); pe.turns = 0
    pe.mirrored = true; check(isRed(pixel(pe.apply(pic), 95, 5)), "mirrored"); pe.mirrored = false
    pe.crop = CGRect(x: 0, y: 0, width: 0.5, height: 1); pr = pe.apply(pic); check(pr.extent.size == CGSize(width: 50, height: 40) && isRed(pixel(pr, 45, 5)), "cropped"); pe.side = 25; check(max(pe.apply(pic).extent.width, pe.apply(pic).extent.height).rounded() == 25, "resized")
    pe = PhotoEdit(); pe.straighten = 10; pr = pe.apply(pic); check(pr.extent.width < 100 && pixel(pr, Int(pr.extent.width) - 2, 1)[3] == 255 && pixel(pr, 1, Int(pr.extent.height) - 2)[3] == 255, "straightened with no empty corner")
    pe = PhotoEdit(); pe.look = .mono; let gray = pixel(pe.apply(pic), 5, 5); check(abs(Int(gray[0]) - Int(gray[2])) < 6, "mono")
    pe = PhotoEdit(); pe.background = .remove; let mk = CIImage(color: .white).cropped(to: CGRect(x: 0, y: 0, width: 50, height: 40)).composited(over: CIImage(color: .black).cropped(to: pic.extent)); pr = pe.apply(pic, mask: mk)
    check(pixel(pr, 5, 5)[3] == 255 && pixel(pr, 95, 5)[3] == 0, "background removed")
    for f in PhotoFormat.allCases { let u = tmp.appending(path: "p.\(f.rawValue)"); try? await Photo.export(pr, f, quality: 0.9, to: u); let b = try? Photo.load(u); check(b?.extent.size == pr.extent.size && (f != .jpeg || pixel(b!, 95, 5)[1] > 240), "saved as \(f.rawValue)") }
    check((try? Photo.load(src)) == nil, "not a picture")
    let shelf = Shelf(root: tmp.appending(path: "shelf")); check(shelf.add(picture: tmp.appending(path: "p.PNG"), name: "a/b") != nil && shelf.add(picture: tmp.appending(path: "p.PNG"), name: "a/b")?.lastPathComponent == "a-b 2.PNG" && shelf.pictures.count == 2, "names on the shelf"); check(shelf.add(picture: src) == nil && shelf.error != nil, "refused on the shelf")

    // the painter: sizes the model takes, the words sent, the brush, a stand-in for metalmoe_image
    for z in Drawing.Size.allCases { for h in Drawing.Shape.allCases { let d = Drawing(shape: h, size: z).side; check(d.w % 16 == 0 && d.h % 16 == 0 && d.w * d.h <= 2 << 20 && abs(Double(d.w) / Double(d.h) / h.ratio - 1) < 0.06, "size \(z) \(h): \(d)") } }
    var dr = Drawing(prompt: " a fox\n", style: .pixel, images: [src]); let rq = dr.request(seed: 5, out: src); check(rq["prompt"] as? String == "a fox, pixel art" && rq["width"] as? Int == 1024 && (rq["images"] as? [String])?.count == 1 && rq["mask"] == nil, "a request")
    dr.sameShape = true; check(dr.request(seed: 5, out: src)["width"] == nil, "the picture's own shape")
    let st = [Stroke(points: [CGPoint(x: 0.25, y: 0.25)], width: 0.2), Stroke(points: [CGPoint(x: 0.75, y: 0.75)], width: 0.2), Stroke(points: [CGPoint(x: 0.75, y: 0.75)], width: 0.3, erase: true)], sm = Stroke.mask(st, width: 100, height: 60)
    check(sm.map { pixel($0, 25, 44)[0] > 250 && pixel($0, 25, 15)[0] < 5 && pixel($0, 75, 15)[0] < 5 } == true && Stroke.mask([st[2]], width: 9, height: 9) == nil, "what the brush paints, from the top left")
    let fake = tmp.appending(path: "fake.sh"), log = tmp.appending(path: "asked"), P = Painter()
    try? """
    echo '{"ev": "ready"}'
    while read -r l; do
      echo "$l" >> "$1"
      case "$l" in *'"quit"'*) exit 0;; *'"stop"'*) echo '{"ev": "error", "text": "stopped"}';; *slow*) echo '{"ev": "stage", "name": "step", "i": 1, "n": 4}';; *bad*) echo '{"ev": "error", "text": "no"}';;
      *) echo '{"ev": "stage", "name": "text", "i": 0, "n": 1}'; echo '{"ev": "done", "out": "/x/y.png", "seconds": 2.5}';; esac
    done
    """.write(to: fake, atomically: true, encoding: .utf8)
    @MainActor func paint(_ t: String, _ n: Int, until ok: @MainActor () -> Bool) async -> Bool {
        P.draw(Drawing(prompt: t, seed: 7), to: Array(repeating: src, count: n), program: "/bin/bash", arguments: [fake.path, log.path]) { _ in }
        for _ in 0..<100 { if ok() { return true }; try? await Task.sleep(for: .milliseconds(30)) }; return false
    }
    check(await paint("two", 2) { !P.working } && P.made.count == 2 && P.seconds == 2.5 && P.problem == nil && P.pid > 0, "two pictures: \(P.made) \(P.problem ?? "")")
    check(await paint("slow", 2) { P.fraction > 0 } && P.fraction < 0.5 && P.stage == "Picture 1 of 2: drawing, step 2 of 4", "how far it is: \(P.stage)"); P.stop(); for _ in 0..<60 where P.working { try? await Task.sleep(for: .milliseconds(30)) }
    check(!P.working && P.made.isEmpty && P.problem == nil && P.pid > 0, "stopped, still loaded"); check(await paint("bad", 2) { !P.working } && P.problem == "no", "an error ends the request")
    await P.unload(); check(P.pid == 0 && !P.working, "unloaded"); let lg = (try? String(contentsOf: log, encoding: .utf8)) ?? ""; check(lg.contains("\"seed\":8") && lg.split(separator: "\n").count == 6, "what was asked: \(lg)")
    P.draw(Drawing(prompt: "x"), to: [src], program: "/bin/bash", arguments: ["-c", "echo oops >&2; exit 1"]) { _ in }; for _ in 0..<60 where P.working { try? await Task.sleep(for: .milliseconds(30)) }
    check(P.problem?.isEmpty == false && !P.working && P.pid == 0, "a model that does not open: \(P.problem ?? "")")
    for f in PhotoFormat.allCases { let u = tmp.appending(path: "made.\(f.rawValue)"); try? await Photo.export(pic, f, quality: 0.9, to: u, made: true); check(Photo.origin(u).made && !Photo.origin(tmp.appending(path: "p.\(f.rawValue)")).made, "the mark of a model's picture in \(f.rawValue)") }

    // the palette, what changed in a project
    let pi = ["Home", "Stop Engine", "Engine", "Città"].map { PaletteItem(id: $0, title: $0, detail: "page", symbol: "") {} }
    check(PaletteItem.matching("eng", pi).map(\.id) == ["Engine", "Stop Engine"] && PaletteItem.matching("page citta", pi).map(\.id) == ["Città"] && PaletteItem.matching("", pi).count == 4 && PaletteItem.matching("zz", pi).isEmpty, "palette")
    check(FileChange.split("diff --git a/x b/x\nindex 1..2\n--- a/x\n+++ b/x\n@@ -1 +1 @@\n--- old\n+new\ndiff --git a/b b/b\nBinary files a/b and b/b differ\n") == ["@@ -1 +1 @@\n--- old\n+new", "Binary files a/b and b/b differ\n"], "git's output in parts")
    let rp = tmp.appending(path: "repo/sub"); try? FileManager.default.createDirectory(at: rp, withIntermediateDirectories: true); try? "one\ntwo".write(to: rp.appending(path: "è a.txt"), atomically: true, encoding: .utf8); try? "x".write(to: rp.appending(path: "new.txt"), atomically: true, encoding: .utf8)
    check(await run(["git", "init", "-q"], in: rp.deletingLastPathComponent()).status == 0, "git"); _ = await run(["git", "add", "sub/è a.txt"], in: rp.deletingLastPathComponent())
    let ch = (try? await FileChange.list(rp)) ?? nil; check(ch?.map(\.path) == ["sub/è a.txt", "sub/new.txt"] && ch?[0].added == 2 && ch?[0].removed == 0 && ch?[0].new == false && ch?[1].diff == "+x", "changes before the first commit: \(String(describing: ch))")
    let none = try? await FileChange.list(URL(fileURLWithPath: "/")); check(none == .some(nil), "not a repository")

    // every page of the sidebar is reached by selecting its row
    _ = NSApplication.shared
    let st2 = Store(sample: true), host = NSHostingView(rootView: Sidebar().environment(st2)); host.frame = NSRect(x: 0, y: 0, width: 230, height: 700)
    let win = NSWindow(contentRect: host.frame, styleMask: .borderless, backing: .buffered, defer: true); win.isReleasedWhenClosed = false; win.contentView = host   // never ordered in
    try? await Task.sleep(for: .milliseconds(400)); host.layoutSubtreeIfNeeded()
    func table(_ v: NSView) -> NSTableView? { v as? NSTableView ?? v.subviews.lazy.compactMap { table($0) }.first }
    var reached: Set<Page> = []
    if let t = table(host) { for r in 0..<t.numberOfRows { st2.page = .home; t.deselectAll(nil); try? await Task.sleep(for: .milliseconds(30)); t.selectRowIndexes([r], byExtendingSelection: false); try? await Task.sleep(for: .milliseconds(60)); if let p = st2.page { reached.insert(p) } } }
    let pages: Set<Page> = [.home, .pictures, .documents, .engine, .models, .activity, .cache, .claude, .settings, .search, .tools]
    check(pages.isSubset(of: reached), "sidebar rows that cannot be selected: \(pages.subtracting(reached))")
    // a page that asks for more height than a small screen has pushes the window, sidebar and all, out of it
    let root = NSHostingController(rootView: Root().environment(st2)), tall = NSWindow(contentViewController: root); tall.isReleasedWhenClosed = false   // never ordered in
    for p in pages { st2.page = .home; try? await Task.sleep(for: .milliseconds(100)); tall.setContentSize(NSSize(width: 1400, height: 800)); st2.page = p; try? await Task.sleep(for: .milliseconds(300)); root.view.layoutSubtreeIfNeeded(); check(tall.contentMinSize.height < 600, "\(p) makes the window at least \(tall.contentMinSize.height) points tall") }

    // the version of the drawing file: a published one, told by name and size
    let vd = tmp.appending(path: "versions"), v4 = pictureVersions.first { $0.local.hasSuffix("Q4_K_M.gguf") }!
    try? FileManager.default.createDirectory(at: vd, withIntermediateDirectories: true)
    for f in pictureModel.files.dropFirst() + [v4] { FileManager.default.createFile(atPath: vd.appending(path: f.local).path, contents: nil); try? FileHandle(forWritingTo: vd.appending(path: f.local)).truncate(atOffset: UInt64(f.bytes)) }   // sparse: takes no space
    FileManager.default.createFile(atPath: vd.appending(path: "flux-2-klein-4b-Q6_K.gguf").path, contents: Data("other".utf8))
    let vl = Library(root: vd); await vl.refresh(); check(vl.drawing == [v4] && vl.ready(pictureModel) && vl.missing(pictureModel).isEmpty, "the versions of the picture model: \(vl.drawing.map(\.local))")

    let big = vd.appending(path: "flux3/text_encoder"); try? FileManager.default.createDirectory(at: big, withIntermediateDirectories: true)
    for (n, b) in flux3Words + [(flux3.local, flux3.bytes)] { FileManager.default.createFile(atPath: vd.appending(path: n).path, contents: nil); try? FileHandle(forWritingTo: vd.appending(path: n)).truncate(atOffset: UInt64(b)) }
    await vl.refresh(); check(vl.drawing == [v4, flux3], "FLUX 3 is offered with its text encoder")
    try? FileManager.default.removeItem(at: vd.appending(path: flux3Words[1].0)); await vl.refresh(); check(vl.drawing == [v4], "and not without it")

    // documents: each format holds the words
    let md = "# Title è\n\nSome **bold** words.\n\n- one\n- two\n\n| a | b |\n|---|---|\n| cell | 2 |\n\n```\ncode here\n```\n" + String(repeating: "\nA paragraph that fills the page with its words.\n", count: 80)
    for f in DocumentFormat.allCases {
        let d = (try? Document.data(md, title: "T", f)) ?? Data(); var t = ""
        switch f {
        case .pdf: let p = PDFDocument(data: d); t = p?.string ?? ""; check((p?.pageCount ?? 0) > 1, "pages of the PDF")
        case .markdown, .text: t = String(decoding: d, as: UTF8.self)
        default: t = (try? NSAttributedString(data: d, options: [.documentType: f == .word ? NSAttributedString.DocumentType.officeOpenXML : f == .rtf ? .rtf : .html, .characterEncoding: String.Encoding.utf8.rawValue], documentAttributes: nil))?.string ?? "" }
        check(["Title è", "bold", "cell", "code here"].allSatisfy(t.contains), "document as \(f.rawValue)")
    }
    let lib = Library(root: tmp); await lib.refresh(); check(lib.sizes["src"] == Int64(body.count), "library")
    let hub = tmp.appending(path: "hub/snapshots/abc"), blob = tmp.appending(path: "hub/blob"), added = Library(root: tmp.appending(path: "linked"))
    try? FileManager.default.createDirectory(at: hub.appending(path: "sub"), withIntermediateDirectories: true); try? Data("GGUF".utf8).write(to: blob); try? "x".write(to: hub.appending(path: "README.md"), atomically: true, encoding: .utf8)
    try? FileManager.default.createSymbolicLink(at: hub.appending(path: "sub/m.gguf"), withDestinationURL: blob)
    await added.add(tmp.appending(path: "hub")); check(added.sizes == ["m.gguf": 4] && added.error == nil, "a folder of hf: \(added.sizes) \(added.error ?? "")")
    let auto = Library(root: tmp.appending(path: "auto"), hub: tmp.appending(path: "hub")); await auto.refresh(); check(auto.sizes == ["m.gguf": 4], "hf's folder is seen by itself: \(auto.sizes)")
    try? FileManager.default.removeItem(at: auto.root.appending(path: "m.gguf")); try? FileManager.default.createSymbolicLink(at: auto.root.appending(path: "m.gguf"), withDestinationURL: tmp.appending(path: "gone")); await auto.refresh(); check(auto.sizes == ["m.gguf": 4], "a link to what is gone is made again")
    try? "m.gguf".write(to: auto.root.appending(path: ".ignored"), atomically: true, encoding: .utf8); try? FileManager.default.removeItem(at: auto.root.appending(path: "m.gguf")); await auto.refresh(); check(auto.sizes.isEmpty, "what was removed stays away")
    await auto.add(tmp.appending(path: "hub")); check(auto.sizes == ["m.gguf": 4], "and comes back when added")
    await added.add(hub.appending(path: "README.md")); check(added.error != nil, "nothing to run")

    print(bad == 0 ? "OK" : "\(bad) FAILED"); return bad == 0
}
/// a file server with Range, for the downloads' check
private nonisolated func serve(_ body: Data) -> Int {
    let s = socket(AF_INET, SOCK_STREAM, 0); var a = sockaddr_in(), n = socklen_t(MemoryLayout<sockaddr_in>.size); a.sin_family = sa_family_t(AF_INET); a.sin_addr.s_addr = inet_addr("127.0.0.1")
    withUnsafeMutablePointer(to: &a) { $0.withMemoryRebound(to: sockaddr.self, capacity: 1) { _ = bind(s, $0, n); _ = getsockname(s, $0, &n) } }
    listen(s, 8)
    Thread.detachNewThread {
        while true {
            let c = accept(s, nil, nil); if c < 0 { return }
            var b = [UInt8](repeating: 0, count: 8192); let k = read(c, &b, b.count), q = String(decoding: b[0..<max(k, 0)], as: UTF8.self)
            let from = q.firstMatch(of: /[Rr]ange: bytes=(\d+)-/).flatMap { Int($0.1) }
            let part = body.dropFirst(from ?? 0), head = from.map { $0 >= body.count ? "416 Range Not Satisfiable" : "206 Partial Content" } ?? "200 OK"
            var out = Data("HTTP/1.1 \(head)\r\nContent-Length: \(part.count)\r\nConnection: close\r\n\r\n".utf8); out.append(part)
            out.withUnsafeBytes { p in var i = 0; while i < p.count { let w = write(c, p.baseAddress! + i, p.count - i); if w <= 0 { break }; i += w } }
            close(c)
        }
    }
    return Int(UInt16(bigEndian: a.sin_port))
}

/// MetalMoE --e2e qwen DIR: the engine started, a session that writes a file in DIR after a question, both closed. Loads the model.
func endToEnd(model: String, project: URL) -> Never {
    Task {
        let store = Store(sample: true), e = store.engine; store.chosen = model; store.port = 8397
        @MainActor func until(_ s: Double, _ ok: @MainActor () -> Bool) async -> Bool { for _ in 0..<Int(s * 10) { if ok() { return true }; try? await Task.sleep(for: .milliseconds(100)) }; return ok() }
        @MainActor func fail(_ t: String) async -> Never { print("FAIL \(t): \(e.state)\n" + e.log.suffix(8).joined(separator: "\n")); if !e.outside { _ = await e.stopAndWait(20) }; exit(1) }
        e.watch(); await store.library.refresh()
        guard let l = store.launch else { await fail("no model \(model)") }
        await e.start(l)
        guard await until(120, { e.state != .starting }), e.state == .running else { await fail("start") }
        let s = AgentSession(project); s.start(port: e.port, context: e.context, mode: "default")
        guard await until(20, { s.waiting }) else { await fail("agent: \(s.problem ?? "")") }
        s.draft = "Create the file hello.txt with the single word hello, using Write. Then answer in one sentence."; s.submit()
        guard await until(120, { s.ask != nil }), !FileManager.default.fileExists(atPath: project.appending(path: "hello.txt").path) else { await fail("no question") }
        print("question:", s.ask!.title, s.ask!.options); s.choose(0)
        guard await until(120, { s.waiting && s.ask == nil }) else { await fail("no end of the turn") }
        let made = (try? String(contentsOf: project.appending(path: "hello.txt"), encoding: .utf8)) ?? "(no file)"
        print("file:", made, "| reply:", s.entries.last { $0.kind == "text" }?.text ?? "", "| context:", s.used, "| requests:", e.requests.map { "\($0.prompt) (\($0.cached) reused) at \($0.speed) tok/s" })
        s.quit(); let ended = await until(10) { !s.running }, saved = Saved.list().contains { $0.id == s.session }
        let answered = !e.requests.isEmpty; var drawn = true   // a new start empties the list
        if store.library.ready(pictureModel) {   // the picture model asks for the engine's place, and gives it back
            store.draw(Drawing(prompt: "A red apple on a table", size: .small), name: "apple")
            drawn = await until(20) { store.makeRoom != nil } && store.painter.pid == 0; store.makeRoom?(); drawn = await until(90) { !store.painter.made.isEmpty } && drawn && e.state == .stopped
            print("drawn after the engine stopped:", drawn, store.painter.problem ?? ""); store.startEngine(); drawn = await until(60) { e.state == .running } && store.painter.pid == 0 && drawn; print("engine again:", e.state)
        }
        let stopped = await e.stopAndWait(20)
        print("agent ended \(ended), session saved \(saved), engine stopped \(stopped)")
        let ok = drawn && made.contains("hello") && ended && saved && stopped && answered; print(ok ? "OK" : "FAILED"); exit(ok ? 0 : 1)
    }
    RunLoop.main.run(); exit(1)
}

/// MetalMoE --paint: two pictures, then a change where a brush painted, through the store. Loads the picture model.
func paintEndToEnd() -> Never {
    Task {
        let store = Store(sample: true), p = store.painter; await store.library.refresh(); store.shelf.refresh()
        @MainActor func wait() async { try? await Task.sleep(for: .seconds(1)); for _ in 0..<1200 where p.working { try? await Task.sleep(for: .milliseconds(100)) } }
        store.draw(Drawing(prompt: "A wooden boat on a calm lake", style: .water, size: .small, count: 2, seed: 11), name: "boat"); await wait()
        let two = p.made; print("made", two.map(\.lastPathComponent), p.seconds, p.problem ?? "")
        guard two.count == 2, let a = try? Photo.load(two[0]) else { print("FAILED", store.makeRoom != nil, store.message ?? ""); exit(1) }
        let o = Photo.origin(two[1]), t = FileManager.default.temporaryDirectory.appending(path: "paint-mask.png"), e = a.extent
        try? await Photo.export(Stroke.mask([Stroke(points: [CGPoint(x: 0.2, y: 0.2), CGPoint(x: 0.8, y: 0.2)], width: 0.2)], width: Int(e.width), height: Int(e.height))!, .png, quality: 1, to: t)
        var d = Drawing(prompt: "A rainbow in the sky", images: [two[0]], sameShape: true); d.mask = t; d.seed = 3; store.draw(d, name: "boat changed"); await wait()
        guard let u = p.made.first, let b = try? Photo.load(u) else { print("FAILED", p.problem ?? ""); exit(1) }
        func px(_ i: CIImage, _ y: Int) -> [UInt8] { var v = [UInt8](repeating: 0, count: 4 * Int(e.width)); Photo.context.render(i, toBitmap: &v, rowBytes: v.count, bounds: CGRect(x: 0, y: CGFloat(y), width: e.width, height: 1), format: .RGBA8, colorSpace: CGColorSpace(name: CGColorSpace.sRGB)!); return v }
        let same = px(a, 60) == px(b, 60), sky = px(a, Int(e.height * 0.8)) != px(b, Int(e.height * 0.8)); let pid = p.pid; await p.unload()
        print("origin", o, "| kept outside the mask", same, "| changed inside", sky, "| in", u.path, "| unloaded", kill(pid, 0) != 0)
        let ok = same && sky && o.seed == 12 && o.made && o.prompt?.hasPrefix("A wooden boat") == true && b.extent == e; print(ok ? "OK" : "FAILED"); exit(ok ? 0 : 1)
    }
    RunLoop.main.run(); exit(1)
}

// ---- pictures
func render(to dir: URL) -> Never {
    let app = NSApplication.shared; app.setActivationPolicy(.prohibited)
    try? FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
    let store = Store(sample: true), s = AgentSession(Paths.repo)
    let ev = [#"{"ev":"hello","session":"ab","ctx":131072,"mode":"default","commands":[]}"#, #"{"ev":"add","i":0,"kind":"user","text":"median() is wrong when n is even: fix it"}"#,
              #"{"ev":"add","i":1,"kind":"think","text":"Look at the file first."}"#, #"{"ev":"add","i":2,"kind":"text","text":"I'll read **stats.c** first.\n\n- `median()` sorts a copy\n- then takes the middle\n\n```c\nreturn v[n / 2];\n```"}"#,
              #"{"ev":"add","i":3,"kind":"tool","text":"Edit(stats.c)"}"#, #"{"ev":"add","i":4,"kind":"diff","text":"Updated stats.c (1 replacement)\n-   12 return v[n / 2];\n+   12 return n % 2 ? v[n / 2] : (v[n / 2 - 1] + v[n / 2]) / 2;"}"#,
              #"{"ev":"context","used":12345}"#, #"{"ev":"stats","tok_s":41.2,"branch":"main"}"#, #"{"ev":"todos","todos":[{"content":"Fix median","status":"completed"},{"content":"Run the test","status":"in_progress"}]}"#,
              #"{"ev":"ask","id":1,"title":"Run this command?","body":"cc -o test test.c stats.c -lm && ./test","options":["Yes","Yes, always for this project","No"]}"#]
    s.receive(Data((ev.joined(separator: "\n") + "\n").utf8)); store.sessions = [s]
    store.engine.read("11948 prompt tokens (8768 cached), prefill 3.8 s (cache 0.2 s, snapshots 0.3 s), 213 tokens at 47.5 tok/s, tool_use")
    Task {
        await store.library.refresh()
        if store.shelf.pictures.isEmpty { store.shelf.refresh() }
        if store.shelf.pictures.isEmpty, let u = try? store.shelf.free("Sunset", "png", .pictures) {
            let g = CIFilter.linearGradient(); g.point0 = .zero; g.point1 = CGPoint(x: 0, y: 800); g.color0 = .init(red: 0.2, green: 0.1, blue: 0.4); g.color1 = .init(red: 1, green: 0.6, blue: 0.3)
            try? await Photo.export(g.outputImage!.cropped(to: CGRect(x: 0, y: 0, width: 1200, height: 800)), .png, quality: 1, to: u)
            if let d = try? store.shelf.free("Notes", "md", .documents) { try? "# Notes\n\nA **short** page.\n\n- one\n- two\n".write(to: d, atomically: true, encoding: .utf8) }
            store.shelf.refresh()
        }
        store.document = store.shelf.documents.first?.url
        for i in 0..<14 { store.engine.read("900 prompt tokens (800 cached), prefill 0.3 s (cache 0.0 s, snapshots 0.0 s), 90 tokens at \(38 + (i * 7) % 15).0 tok/s, end_turn") }
        for (name, page) in [("window", Page.home), ("home", .home), ("pictures", .pictures), ("editor", .pictures), ("documents", .documents), ("engine", .engine), ("models", .models), ("activity", .activity), ("claude", .claude), ("settings", .settings), ("cache", .cache), ("search", .search), ("tools", .tools), ("palette", .home), ("session", .session(s.id))] {
            for dark in name == "session" || name == "home" ? [false, true] : [false] {
                store.page = page; store.picture = name == "editor" ? store.shelf.pictures.first?.url : nil
                let v = NSHostingView(rootView: Group { if name == "window" { Root() } else if name == "palette" { Palette() } else { Detail() } }.environment(store).environment(\.locale, .app).frame(width: 900, height: 760).background(Color(nsColor: .windowBackgroundColor)))
                v.appearance = NSAppearance(named: dark ? .darkAqua : .aqua); v.frame = NSRect(x: 0, y: 0, width: 900, height: 760)
                let w = NSWindow(contentRect: v.frame, styleMask: .borderless, backing: .buffered, defer: true); w.isReleasedWhenClosed = false; w.contentView = v   // never ordered in
                try? await Task.sleep(for: .milliseconds(400)); v.layoutSubtreeIfNeeded()
                if let b = v.bitmapImageRepForCachingDisplay(in: v.bounds) { v.cacheDisplay(in: v.bounds, to: b); try? b.representation(using: .png, properties: [:])?.write(to: dir.appending(path: "\(name)\(dark ? "-dark" : "").png")) }
            }
        }
        exit(0)
    }
    app.run(); exit(1)
}
