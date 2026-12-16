// A real AppKit window for exercising the planner without granting Screen
// Recording or Accessibility. The only actions it accepts affect its own UI.
import AppKit

private func reply(_ object: [String: Any]) {
    var data = try! JSONSerialization.data(withJSONObject: object, options: [.withoutEscapingSlashes])
    data.append(10)
    FileHandle.standardOutput.write(data)
}

private final class Directory: NSView {
    override var isFlipped: Bool { true }
    let field = NSSearchField(frame: NSRect(x: 44, y: 130, width: 508, height: 40))
    let button = NSButton(title: "Search", target: nil, action: nil)
    private let people = [
        ("JC", "Jev Chen", "Engineering", 0x4454ae),
        ("MR", "Maya Reed", "Design", 0x9d492c),
        ("AP", "Alex Park", "Operations", 0x146b60)
    ]
    private var query = ""
    var result: String { query.isEmpty ? "" : "Results for \(query)" }

    init() {
        super.init(frame: NSRect(x: 0, y: 0, width: 720, height: 440))
        appearance = NSAppearance(named: .aqua)
        field.controlSize = .large
        field.font = .systemFont(ofSize: 16)
        field.placeholderString = "Search by name or team"
        field.sendsWholeSearchString = true
        field.target = self
        field.action = #selector(search)
        button.frame = NSRect(x: 570, y: 130, width: 106, height: 40)
        button.controlSize = .large
        button.bezelStyle = .rounded
        button.bezelColor = color(0x3758bf)
        button.target = self
        button.action = #selector(search)
        addSubview(field)
        addSubview(button)
    }

    required init?(coder: NSCoder) { fatalError() }

    @objc private func search() {
        query = (field.currentEditor()?.string ?? field.stringValue)
            .trimmingCharacters(in: .whitespacesAndNewlines)
        needsDisplay = true
    }

    private func color(_ hex: Int) -> NSColor {
        NSColor(srgbRed: CGFloat(hex >> 16) / 255, green: CGFloat((hex >> 8) & 255) / 255,
                blue: CGFloat(hex & 255) / 255, alpha: 1)
    }

    override func draw(_ dirtyRect: NSRect) {
        func label(_ value: String, _ x: CGFloat, _ y: CGFloat, _ size: CGFloat,
                   _ weight: NSFont.Weight, _ ink: Int, width: CGFloat = 632, align: NSTextAlignment = .left) {
            let paragraph = NSMutableParagraphStyle()
            paragraph.alignment = align
            paragraph.lineBreakMode = .byTruncatingTail
            (value as NSString).draw(in: NSRect(x: x, y: y, width: width, height: size + 8),
                withAttributes: [.font: NSFont.systemFont(ofSize: size, weight: weight),
                                 .foregroundColor: color(ink), .paragraphStyle: paragraph])
        }
        NSColor.white.setFill()
        bounds.fill()
        label("Team directory", 44, 36, 32, .bold, 0x182641)
        label("Find a teammate by name or department.", 44, 82, 16, .regular, 0x536077)
        label("LOCAL DEMO", 546, 50, 12, .semibold, 0x52678a, width: 130, align: .right)
        let matches = people.filter {
            query.isEmpty || "\($0.1) \($0.2)".localizedCaseInsensitiveContains(query)
        }
        label(result.isEmpty ? "All teammates" : result, 44, 202, 17, .semibold, 0x182641, width: 560)
        label("\(matches.count) of \(people.count)", 604, 204, 14, .medium, 0x536077, width: 72, align: .right)
        if matches.isEmpty { label("No matching teammates", 44, 261, 16, .regular, 0x536077) }
        for (index, person) in matches.enumerated() {
            let y = 240 + CGFloat(index) * 57
            color(0xe7ebf1).setFill()
            NSRect(x: 44, y: y, width: 632, height: 1).fill()
            color(person.3).withAlphaComponent(0.11).setFill()
            NSBezierPath(ovalIn: NSRect(x: 44, y: y + 11, width: 36, height: 36)).fill()
            label(person.0, 44, y + 21, 13, .semibold, person.3, width: 36, align: .center)
            label(person.1, 94, y + 19, 16, .medium, 0x182641)
            label(person.2, 460, y + 20, 15, .regular, 0x536077, width: 216, align: .right)
        }
    }

    // This always paints at 2x, including when the window is on a 1x display.
    func screenshot() -> Data? {
        guard let rep = NSBitmapImageRep(bitmapDataPlanes: nil, pixelsWide: 1440, pixelsHigh: 880,
            bitsPerSample: 8, samplesPerPixel: 4, hasAlpha: true, isPlanar: false,
            colorSpaceName: .deviceRGB, bytesPerRow: 0, bitsPerPixel: 0) else { return nil }
        rep.size = bounds.size
        displayIfNeeded()
        cacheDisplay(in: bounds, to: rep)
        return rep.representation(using: .jpeg, properties: [.compressionFactor: 0.9])
    }

    // Wire coordinates use the content view's top-left origin in points.
    private func act(_ line: String) -> String? {
        let parts = line.split(separator: " ")
        if parts.first == "click", parts.count == 3, let x = Double(parts[1]), let y = Double(parts[2]) {
            let point = NSPoint(x: x, y: y)
            if field.frame.contains(point) {
                window?.makeFirstResponder(field)
            } else if button.frame.contains(point) {
                button.performClick(nil)
            } else { return "Click missed both the search field and button" }
            return nil
        }
        if ["press enter", "press return"].contains(line) {
            button.performClick(nil)
            return nil
        }
        guard let editor = field.currentEditor() as? NSTextView else { return "Click the search field first" }
        if line.hasPrefix("type "),
           let text = try? JSONDecoder().decode(String.self, from: Data(line.dropFirst(5).utf8)) {
            editor.insertText(text, replacementRange: editor.selectedRange())
        } else if line == "press cmd+a" {
            editor.selectAll(nil)
        } else if line == "press backspace" {
            editor.deleteBackward(nil)
        } else { return "Unsupported fixture action" }
        return nil
    }

    func handle(_ input: String) {
        let request = try? JSONDecoder().decode([String: String].self, from: Data(input.utf8))
        switch request?["op"] {
        case "frame":
            if let jpeg = screenshot() {
                reply(["jpeg": jpeg.base64EncodedString(), "result": result])
            } else { reply(["ok": false, "error": "Cannot render window"]) }
        case "act":
            if let error = act(request?["line"] ?? "") {
                reply(["ok": false, "error": error])
            } else { reply(["ok": true]) }
        case "quit": NSApp.terminate(nil)
        default: reply(["ok": false, "error": "Unknown fixture request"])
        }
    }
}

private final class Delegate: NSObject, NSApplicationDelegate {
    private var window: NSWindow?

    func applicationDidFinishLaunching(_ notification: Notification) {
        let directory = Directory()
        let host = NSWindow(contentRect: directory.bounds, styleMask: [.titled, .closable],
                            backing: .buffered, defer: false)
        window = host
        host.isReleasedWhenClosed = false
        host.title = "Directory • Skydive Local"
        host.contentView = directory
        host.center()
        host.makeKeyAndOrderFront(nil)
        host.makeFirstResponder(nil)
        reply(["ready": true])
        DispatchQueue.global(qos: .userInitiated).async {
            while let line = readLine() {
                DispatchQueue.main.sync { directory.handle(line) }
            }
            DispatchQueue.main.async { NSApp.terminate(nil) }
        }
    }

    func applicationShouldTerminateAfterLastWindowClosed(_ sender: NSApplication) -> Bool { true }
}

let app = NSApplication.shared
private let delegate = Delegate()
app.setActivationPolicy(.accessory)
app.delegate = delegate
app.run()
