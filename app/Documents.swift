// Documents: Markdown to PDF, Word, RTF, HTML; the page that keeps and edits them.
import AppKit
import SwiftUI
import UniformTypeIdentifiers

enum DocumentFormat: String, CaseIterable, Identifiable {
    case pdf = "PDF", word = "Word", markdown = "Markdown", rtf = "Rich Text", html = "Web Page", text = "Plain Text"
    var id: String { rawValue }
    var ext: String { switch self { case .pdf: "pdf"; case .word: "docx"; case .markdown: "md"; case .rtf: "rtf"; case .html: "html"; case .text: "txt" } }
}
enum Document {
    static func data(_ md: String, title: String, _ f: DocumentFormat) throws -> Data {
        if f == .markdown { return Data(md.utf8) }
        let s = attributed(md), all = NSRange(location: 0, length: s.length)
        switch f {
        case .pdf: return try pdf(s, title: title)
        case .text: return Data(s.string.utf8)
        default:
            let t: NSAttributedString.DocumentType = f == .word ? .officeOpenXML : f == .rtf ? .rtf : .html
            return try s.data(from: all, documentAttributes: [.documentType: t, .title: title, .characterEncoding: String.Encoding.utf8.rawValue])
        }
    }
    static func attributed(_ md: String) -> NSAttributedString {
        let out = NSMutableAttributedString(), body = NSFont.systemFont(ofSize: 11), mono = NSFont.monospacedSystemFont(ofSize: 9.5, weight: .regular)
        func style(_ indent: CGFloat = 0, after: CGFloat = 8, hang: CGFloat = 0) -> NSMutableParagraphStyle { let p = NSMutableParagraphStyle(); p.firstLineHeadIndent = indent; p.headIndent = indent + hang; p.paragraphSpacing = after; p.lineSpacing = 2; if hang > 0 { p.tabStops = [NSTextTab(textAlignment: .left, location: indent + hang)] }; return p }
        func inline(_ s: String, _ font: NSFont, _ p: NSParagraphStyle, _ color: NSColor = .black) -> NSAttributedString {
            let a = (try? AttributedString(markdown: s, options: .init(interpretedSyntax: .inlineOnlyPreservingWhitespace))) ?? AttributedString(s), r = NSMutableAttributedString()
            for run in a.runs {
                var f = font; let i = run.inlinePresentationIntent ?? []
                if i.contains(.code) { f = .monospacedSystemFont(ofSize: font.pointSize * 0.92, weight: .regular) }
                if i.contains(.stronglyEmphasized) { f = NSFontManager.shared.convert(f, toHaveTrait: .boldFontMask) }
                if i.contains(.emphasized) { f = NSFontManager.shared.convert(f, toHaveTrait: .italicFontMask) }
                var k: [NSAttributedString.Key: Any] = [.font: f, .paragraphStyle: p, .foregroundColor: color]
                if let l = run.link { k[.link] = l }
                if i.contains(.strikethrough) { k[.strikethroughStyle] = NSUnderlineStyle.single.rawValue }
                r.append(NSAttributedString(string: String(a[run.range].characters), attributes: k))
            }
            return r
        }
        func add(_ s: NSAttributedString) { out.append(s); out.append(NSAttributedString(string: "\n", attributes: s.length > 0 ? s.attributes(at: s.length - 1, effectiveRange: nil) : [.font: body])) }
        for b in markdown(md) {
            switch b {
            case .heading(let n, let t): let p = style(after: 6); p.paragraphSpacingBefore = 10; add(inline(t, .systemFont(ofSize: [20, 16, 13.5][min(n, 3) - 1], weight: .semibold), p))
            case .item(let d, let m, let t): let p = style(CGFloat(d) * 16, after: 3, hang: 18), s = NSMutableAttributedString(string: m + "\t", attributes: [.font: body, .paragraphStyle: p, .foregroundColor: NSColor.black]); s.append(inline(t, body, p)); add(s)
            case .quote(let t): add(inline(t, body, style(16), .darkGray))
            case .code(let c): let p = style(10); p.paragraphSpacing = 0; add(NSAttributedString(string: c, attributes: [.font: mono, .paragraphStyle: p, .foregroundColor: NSColor.black, .backgroundColor: NSColor(white: 0.95, alpha: 1)])); add(NSAttributedString(string: "", attributes: [.font: body]))
            case .rule: add(NSAttributedString(string: String(repeating: "―", count: 30), attributes: [.font: body, .foregroundColor: NSColor.lightGray]))
            case .text(let t): add(inline(t, body, style()))
            case .table(let rows):
                let t = NSTextTable(), n = rows.map(\.count).max() ?? 1; t.numberOfColumns = n; t.collapsesBorders = true; t.setContentWidth(100, type: .percentageValueType)
                for (y, r) in rows.enumerated() { for x in 0..<n {
                    let c = NSTextTableBlock(table: t, startingRow: y, rowSpan: 1, startingColumn: x, columnSpan: 1); c.setBorderColor(.lightGray); c.setWidth(0.5, type: .absoluteValueType, for: .border); c.setWidth(5, type: .absoluteValueType, for: .padding)
                    let p = NSMutableParagraphStyle(); p.textBlocks = [c]
                    let s = NSMutableAttributedString(attributedString: inline(x < r.count ? r[x] : "", y == 0 ? .boldSystemFont(ofSize: 10.5) : .systemFont(ofSize: 10.5), p)); s.append(NSAttributedString(string: "\n", attributes: [.paragraphStyle: p, .font: body])); out.append(s)
                } }
                add(NSAttributedString(string: "", attributes: [.font: body]))
            }
        }
        return out
    }
    static func pdf(_ s: NSAttributedString, title: String) throws -> Data {   // through the printing system: it breaks the pages and draws the tables
        let u = FileManager.default.temporaryDirectory.appending(path: "metalmoe-\(UUID().uuidString).pdf"); defer { try? FileManager.default.removeItem(at: u) }
        let i = NSPrintInfo(); i.paperSize = NSSize(width: 595, height: 842); i.leftMargin = 56; i.rightMargin = 56; i.topMargin = 56; i.bottomMargin = 56; i.isVerticallyCentered = false; i.isHorizontallyCentered = false
        i.jobDisposition = .save; i.dictionary()[NSPrintInfo.AttributeKey.jobSavingURL] = u
        let v = NSTextView(usingTextLayoutManager: false); v.appearance = NSAppearance(named: .aqua); v.frame = NSRect(x: 0, y: 0, width: 483, height: 10); v.textContainerInset = .zero; v.isVerticallyResizable = true; v.textStorage?.setAttributedString(s)
        if let c = v.textContainer { v.layoutManager?.ensureLayout(for: c) }; v.sizeToFit()
        let o = NSPrintOperation(view: v, printInfo: i); o.showsPrintPanel = false; o.showsProgressPanel = false; o.jobTitle = title
        guard o.run(), let d = try? Data(contentsOf: u) else { throw Failure("The PDF could not be made.") }
        return d
    }
    static func save(_ md: String, title: String, _ f: DocumentFormat) throws {
        let p = NSSavePanel(); p.nameFieldStringValue = String(title.map { "/:\n".contains($0) ? "-" : $0 }.prefix(80)) + "." + f.ext; if let t = UTType(filenameExtension: f.ext) { p.allowedContentTypes = [t] }; p.isExtensionHidden = false
        guard p.runModal() == .OK, let u = p.url else { return }
        try data(md, title: title, f).write(to: u, options: .atomic); NSWorkspace.shared.activateFileViewerSelecting([u])
    }
    /// what is worth keeping of a session: the questions and the answers
    static func conversation(_ s: AgentSession) -> String {
        "# \(s.title.replacingOccurrences(of: "\n", with: " "))\n\n" + s.entries.filter { $0.depth == 0 }.compactMap { e in
            switch e.kind { case "user": "## You\n\n" + e.text; case "text": e.text; case "diff": "```diff\n\(e.text)\n```"; default: nil } }.joined(separator: "\n\n") + "\n"
    }
}

struct SaveMenu: View {
    @Environment(Store.self) private var store
    var label = "Save As"
    let title: String, text: () -> String
    var body: some View {
        Menu(label, systemImage: "square.and.arrow.down") {
            Button("Keep in Documents") {
                do { let u = try store.shelf.free(title, "md", .documents); try text().write(to: u, atomically: true, encoding: .utf8); store.shelf.refresh(); store.document = u; store.page = .documents } catch { store.message = error.localizedDescription }
            }
            Divider()
            ForEach(DocumentFormat.allCases) { f in Button(f.rawValue + "…") { do { try Document.save(text(), title: title, f) } catch { store.message = error.localizedDescription } } }
        }
    }
}

struct DocumentsPage: View {
    @Environment(Store.self) private var store
    @State private var text = ""
    @State private var onDisk = ""
    @State private var preview = true
    @State private var trashing: URL?
    var body: some View {
        let shelf = store.shelf
        HSplitView {
            VStack(spacing: 0) {
                List(selection: Binding { store.document } set: { u in if save() { store.document = u } }) {
                    ForEach(shelf.documents) { d in
                        VStack(alignment: .leading, spacing: 2) { Text(d.name).lineLimit(1); Text(d.date, format: .relative(presentation: .named)).font(.caption).foregroundStyle(.secondary) }.padding(.vertical, 3).tag(d.url)
                            .contextMenu { Button("Show in Finder") { NSWorkspace.shared.activateFileViewerSelecting([d.url]) }; Button("Move to Trash…", role: .destructive) { trashing = d.url } }
                    }
                }.overlay { if shelf.documents.isEmpty { ContentUnavailableView("No Documents", systemImage: "doc.text", description: Text("Write one here, or save a reply from a session.")) } }
                Button("New Document", systemImage: "plus") { if save() { create() } }.padding(10)
            }.frame(minWidth: 210, idealWidth: 240, maxWidth: 320)
            VStack(spacing: 0) {
                if let u = store.document {
                    HStack {
                        Text(u.deletingPathExtension().lastPathComponent).font(.title3.bold()).lineLimit(1); Spacer()
                        Text(text == onDisk ? "Saved" : "Edited").font(.caption).foregroundStyle(.secondary)
                        Toggle("Preview", systemImage: "eye", isOn: $preview).toggleStyle(.button).labelStyle(.iconOnly).help("Show the page beside the text")
                        SaveMenu(label: "Export", title: u.deletingPathExtension().lastPathComponent) { text }.fixedSize()
                        Button("Save") { _ = save() }.keyboardShortcut("s").disabled(text == onDisk)
                    }.padding(12)
                    Divider()
                    HSplitView {
                        TextEditor(text: $text).font(.body.monospaced()).scrollContentBackground(.hidden).padding(10).frame(minWidth: 240)
                        if preview { ScrollView { MarkdownView(text: text).padding(20).frame(maxWidth: 680, alignment: .leading).frame(maxWidth: .infinity) }.frame(minWidth: 240) }
                    }
                } else { ContentUnavailableView("Choose a Document", systemImage: "doc.richtext", description: Text("Documents are Markdown files. Export them as PDF, Word, RTF or HTML.")) }
            }.frame(maxWidth: .infinity, maxHeight: .infinity)
        }
        .navigationTitle("Documents").onAppear { shelf.refresh(); load() }.onDisappear { _ = save() }
        .onChange(of: store.document) { load() }
        .task(id: text) { try? await Task.sleep(for: .seconds(1)); if !Task.isCancelled { _ = save() } }   // quitting the app does not ask
        .confirmationDialog("Move \(trashing?.lastPathComponent ?? "") to the Trash?", isPresented: Binding { trashing != nil } set: { if !$0 { trashing = nil } }, presenting: trashing) { u in Button("Move to Trash", role: .destructive) { if store.document == u { text = onDisk; store.document = nil }; shelf.trash(u) } }
    }
    func load() { onDisk = store.document.flatMap { try? String(contentsOf: $0, encoding: .utf8) } ?? ""; text = onDisk }
    /// false: it could not be written, so what is on the screen must stay there
    func save() -> Bool {
        guard let u = store.document, text != onDisk else { return true }
        do {
            guard try String(contentsOf: u, encoding: .utf8) == onDisk else { throw Failure("Another program changed this document. Export your text to keep it, then open the document again.") }
            try text.write(to: u, atomically: true, encoding: .utf8); onDisk = text; store.shelf.refresh(); return true
        } catch { store.message = error.localizedDescription; return false }
    }
    func create() { do { let u = try store.shelf.free("Untitled", "md", .documents); try "# Untitled\n\n".write(to: u, atomically: true, encoding: .utf8); store.shelf.refresh(); store.document = u } catch { store.message = error.localizedDescription } }
}
