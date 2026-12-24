// How the app looks: colours, tiles, cards, and the home page.
import Charts
import SwiftUI

enum Look {
    static func tint(_ family: String?) -> Color { switch family { case "qwen": .indigo; case "inkling": .teal; case "glimmer": .orange; case "mistral": .pink; case "flux": .purple; default: .blue } }
    static func symbol(_ family: String) -> String { switch family { case "qwen": "bolt.fill"; case "inkling": "infinity"; case "glimmer": "sparkle"; case "flux": "paintbrush.fill"; default: "wind" } }
    static func wash(_ c: Color) -> LinearGradient { LinearGradient(colors: [c.opacity(0.22), c.opacity(0.06)], startPoint: .topLeading, endPoint: .bottomTrailing) }
    /// the first series colour of the chart palette, light and dark
    static let series = Color(nsColor: NSColor(name: nil) { $0.bestMatch(from: [.aqua, .darkAqua]) == .darkAqua ? NSColor(srgbRed: 0.2, green: 0.549, blue: 0.929, alpha: 1) : NSColor(srgbRed: 0.145, green: 0.49, blue: 0.878, alpha: 1) })
}
struct Tile: View {   // a symbol on a coloured square, as in System Settings
    let symbol: String, color: Color; var size: CGFloat = 22
    var body: some View { Image(systemName: symbol).font(.system(size: size * 0.52, weight: .semibold)).foregroundStyle(.white).frame(width: size, height: size).background(color.gradient, in: .rect(cornerRadius: size * 0.27)).accessibilityHidden(true) }
}
struct Card: ViewModifier { var padding: CGFloat = 16; func body(content: Content) -> some View { content.padding(padding).background(.background.secondary, in: .rect(cornerRadius: 16)).overlay { RoundedRectangle(cornerRadius: 16).strokeBorder(.quaternary) } } }
extension View { func card(_ p: CGFloat = 16) -> some View { modifier(Card(padding: p)) } }

struct HomePage: View {
    @Environment(Store.self) private var store
    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 26) {
                hero
                VStack(alignment: .leading, spacing: 12) {
                    Text("Model").font(.title3.bold())
                    LazyVGrid(columns: [GridItem(.adaptive(minimum: 200), spacing: 12)], spacing: 12) { ForEach(families) { f in model(f) } }
                }
                VStack(alignment: .leading, spacing: 12) {
                    Text("Start something").font(.title3.bold())
                    LazyVGrid(columns: [GridItem(.adaptive(minimum: 200), spacing: 12)], spacing: 12) {
                        action("Work on a Project", "Ask the agent to read, write and run code", "bubble.left.and.text.bubble.right.fill", .blue) { store.newSession() }
                        action("Create a Picture", "From a description, or change a photo", "photo.fill", .purple) { store.picture = nil; store.page = .pictures }
                        action("Write a Document", "Markdown, saved as PDF or Word", "doc.text.fill", .green) { store.page = .documents }
                        action("Open Claude Code", "In Terminal, on this engine", "terminal.fill", .gray) { store.page = .claude }
                    }
                }
                if !store.saved.isEmpty {
                    VStack(alignment: .leading, spacing: 12) {
                        Text("Recent sessions").font(.title3.bold())
                        VStack(spacing: 0) {
                            ForEach(store.saved.prefix(5)) { s in
                                Button { store.open(URL(fileURLWithPath: s.cwd), resume: s) } label: {
                                    HStack { Image(systemName: "bubble.left").foregroundStyle(.secondary); Text(store.title(s).isEmpty ? "Untitled" : store.title(s)).lineLimit(1); Spacer(); Text(URL(fileURLWithPath: s.cwd).lastPathComponent).foregroundStyle(.secondary); Text(s.updated, format: .relative(presentation: .named)).foregroundStyle(.secondary).frame(width: 110, alignment: .trailing) }.padding(.vertical, 9).contentShape(.rect)
                                }.buttonStyle(.plain)
                                if s.id != store.saved.prefix(5).last?.id { Divider() }
                            }
                        }.card(12)
                    }
                }
            }.padding(28).frame(maxWidth: 980).frame(maxWidth: .infinity)
        }.navigationTitle("Home")
    }
    var hero: some View {
        let e = store.engine, f = e.active ? e.family : store.launch?.family, c = Look.tint(f?.id)
        return HStack(spacing: 20) {
            Tile(symbol: Look.symbol(f?.id ?? "qwen"), color: c, size: 68)
            VStack(alignment: .leading, spacing: 5) {
                Text(e.active ? e.title : f?.name ?? "Choose a model").font(.largeTitle.bold()).lineLimit(1).minimumScaleFactor(0.6)
                Label { Text(line) } icon: { Circle().fill(e.color).frame(width: 9, height: 9) }.foregroundStyle(.secondary).lineLimit(2)
            }
            Spacer()
            if e.state == .starting || e.state == .stopping { ProgressView() }
            else if e.active { Button("Engine Settings") { store.page = .engine }.controlSize(.large) }
            else { Button("Start", systemImage: "play.fill") { store.startEngine() }.buttonStyle(.borderedProminent).tint(c).controlSize(.extraLarge).disabled(store.launch.map { !store.library.ready($0.family) && !$0.own } ?? true) }
        }.padding(24).background(Look.wash(c), in: .rect(cornerRadius: 24))
    }
    var line: String {
        let e = store.engine
        switch e.state {
        case .failed(let m): return m.components(separatedBy: "\n")[0]
        case .starting: return "Reading the model into memory"
        case .stopping: return "Freeing the memory"
        case .running: return ["\(e.context / 1024)K context"].appending(e.requests.last.map { String(format: "last reply at %.0f tokens/s", $0.speed) }).joined(separator: " · ")
        case .stopped: return "Off" + (store.launch.map { String(format: " · needs about %.0f GB", $0.memory) } ?? "") + (e.available > 0 ? String(format: ", %.0f GB available", e.available) : "")
        }
    }
    func model(_ f: Family) -> some View {
        let on = store.chosen == f.id, c = Look.tint(f.id)
        return Button { if store.library.ready(f) { store.chosen = f.id } else { store.page = .models } } label: {
            VStack(alignment: .leading, spacing: 8) {
                HStack { Tile(symbol: Look.symbol(f.id), color: c, size: 30); Spacer(); if on { Image(systemName: "checkmark.circle.fill").foregroundStyle(c).font(.title3) } else if !store.library.ready(f) { Image(systemName: "arrow.down.circle").foregroundStyle(.secondary).font(.title3) } }
                Text(f.name).font(.headline); Text(f.about).font(.callout).foregroundStyle(.secondary).lineLimit(2, reservesSpace: true).multilineTextAlignment(.leading)
            }.frame(maxWidth: .infinity, alignment: .leading).card().overlay { if on { RoundedRectangle(cornerRadius: 16).strokeBorder(c, lineWidth: 2) } }.contentShape(.rect)
        }.buttonStyle(.plain).disabled(store.engine.active).accessibilityAddTraits(on ? .isSelected : []).help(store.engine.active ? "Stop the engine to choose another model" : store.library.ready(f) ? "Use this model" : "Download it in Models")
    }
    func action(_ t: String, _ d: String, _ i: String, _ c: Color, _ a: @escaping () -> Void) -> some View {
        Button(action: a) { VStack(alignment: .leading, spacing: 8) { Tile(symbol: i, color: c, size: 30); Text(t).font(.headline); Text(d).font(.callout).foregroundStyle(.secondary).lineLimit(2, reservesSpace: true).multilineTextAlignment(.leading) }.frame(maxWidth: .infinity, alignment: .leading).card().contentShape(.rect) }.buttonStyle(.plain)
    }
}
extension Array { func appending(_ e: Element?) -> [Element] { e.map { self + [$0] } ?? self } }

/// Tokens per second of the last replies; the table under it has every number.
struct SpeedChart: View {
    let requests: [Request]
    @State private var over: Int?
    var body: some View {
        let last = Array(requests.filter { $0.tokens >= 8 }.suffix(40))   // a shorter reply says nothing about speed
        VStack(alignment: .leading, spacing: 8) {
            HStack(alignment: .firstTextBaseline) {
                Text("Writing speed, tokens per second").font(.headline); Spacer()
                if let i = over, last.indices.contains(i) { Text("\(last[i].speed, specifier: "%.1f") tokens/s · \(last[i].tokens) written · \(last[i].at, format: .dateTime.hour().minute())").font(.callout).foregroundStyle(.secondary).monospacedDigit() }
            }
            Chart(Array(last.enumerated()), id: \.offset) { i, r in
                BarMark(x: .value("Reply", i), y: .value("Tokens per second", r.speed), width: .fixed(min(20, 600 / CGFloat(max(last.count, 1)) - 2)))
                    .foregroundStyle(Look.series.opacity(over == nil || over == i ? 1 : 0.45)).clipShape(UnevenRoundedRectangle(topLeadingRadius: 4, topTrailingRadius: 4))
                    .accessibilityLabel("Reply \(i + 1)").accessibilityValue("\(Int(r.speed)) tokens per second")
            }.chartXAxis(.hidden).chartXScale(domain: -1...max(last.count, 12)).chartXSelection(value: $over).chartYAxis { AxisMarks(values: .automatic(desiredCount: 3)) { _ in AxisGridLine().foregroundStyle(Color(nsColor: .separatorColor)); AxisValueLabel().foregroundStyle(Color(nsColor: .secondaryLabelColor)) } }.frame(height: 120)
        }
    }
}
