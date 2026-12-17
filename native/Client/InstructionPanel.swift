import AppKit

struct InstructionPrompt: Decodable {
    let message: String
    let initial: Bool
    let canResume: Bool
    let session: String
}

/// Lives in the controller process. A reply hands the desktop back to the agent.
@MainActor
class InstructionPanel: NSPanel {
    let field = NSTextField()
    let resumeButton = NSButton()
    private let session = NSTextField(labelWithString: "")
    private let scroll = NSTextView.scrollableTextView()
    var message: NSTextView { scroll.documentView as! NSTextView }
    private var awaitingInstruction = false
    private let reply: (String) -> Void

    override var canBecomeKey: Bool { true }

    init(reply: @escaping (String) -> Void) {
        self.reply = reply
        super.init(contentRect: NSRect(x: 0, y: 0, width: 560, height: 170),
                   styleMask: [.titled, .closable, .nonactivatingPanel],
                   backing: .buffered, defer: true)
        title = "Skydive"
        level = .floating
        hidesOnDeactivate = false
        isReleasedWhenClosed = false
        animationBehavior = .none
        collectionBehavior = [.canJoinAllSpaces, .fullScreenAuxiliary]

        scroll.borderType = .noBorder
        scroll.drawsBackground = false
        message.drawsBackground = false
        message.isEditable = false
        message.isSelectable = true
        message.isRichText = false
        message.font = .systemFont(ofSize: 13)
        message.textContainer?.lineFragmentPadding = 0

        field.placeholderString = "What should I do on this Mac?"
        field.controlSize = .large
        field.font = .systemFont(ofSize: 15)
        field.bezelStyle = .roundedBezel
        // Keep pasted newlines as text. Return still sends the field's action.
        field.usesSingleLineMode = false
        field.cell?.wraps = true
        field.heightAnchor.constraint(equalToConstant: 64).isActive = true
        field.target = self
        field.action = #selector(run)
        initialFirstResponder = field

        session.font = .monospacedSystemFont(ofSize: 11, weight: .regular)
        session.textColor = .secondaryLabelColor
        session.lineBreakMode = .byTruncatingTail
        session.setContentCompressionResistancePriority(.defaultLow, for: .horizontal)
        session.setContentHuggingPriority(.defaultLow, for: .horizontal)
        let quit = NSButton(title: "Quit", target: self, action: #selector(close))
        quit.keyEquivalent = "q"
        quit.keyEquivalentModifierMask = .command
        resumeButton.title = "Resume"
        resumeButton.bezelStyle = .rounded
        resumeButton.target = self
        resumeButton.action = #selector(resume)
        let run = NSButton(title: "Run", target: self, action: #selector(run))
        run.keyEquivalent = "\r"
        let controls = NSStackView(views: [session, quit, resumeButton, run])
        let stack = NSStackView(views: [scroll, field, controls])
        stack.orientation = .vertical
        stack.alignment = .leading
        stack.edgeInsets = .init(top: 14, left: 18, bottom: 16, right: 18)
        stack.spacing = 12
        contentView = stack
        for item in stack.arrangedSubviews {
            item.widthAnchor.constraint(equalTo: stack.widthAnchor, constant: -36).isActive = true
        }
    }

    func present(_ prompt: InstructionPrompt) {
        guard let screen = NSScreen.screens.first else { return }
        message.string = prompt.message
        message.scrollRangeToVisible(NSRange(location: 0, length: 0))
        session.stringValue = "Session \(prompt.session)"
        resumeButton.isEnabled = prompt.canResume
        awaitingInstruction = true
        let bounds = screen.visibleFrame
        let width = min(560, bounds.width - 36)
        let text = (prompt.message as NSString).boundingRect(
            with: CGSize(width: width - 52, height: 144), options: .usesLineFragmentOrigin,
            attributes: [.font: NSFont.systemFont(ofSize: 13)])
        setContentSize(NSSize(width: width, height: 156 + min(144, ceil(text.height))))
        setFrameTopLeftPoint(NSPoint(x: bounds.midX - width / 2, y: bounds.maxY - 32))
        if prompt.initial {
            makeKeyAndOrderFront(nil)
            makeFirstResponder(field)
        } else {
            orderFrontRegardless()
        }
    }

    // Accessory apps have no Edit menu to route the usual text shortcuts.
    override func performKeyEquivalent(with event: NSEvent) -> Bool {
        if event.modifierFlags.intersection(.deviceIndependentFlagsMask) == .command,
           let editor = firstResponder as? NSText {
            switch event.charactersIgnoringModifiers {
            case "a": editor.selectAll(nil)
            case "c": editor.copy(nil)
            case "v": editor.paste(nil)
            case "x": editor.cut(nil)
            default: return super.performKeyEquivalent(with: event)
            }
            return true
        }
        return super.performKeyEquivalent(with: event)
    }

    @objc func run() {
        let command = field.stringValue.trimmingCharacters(in: .whitespacesAndNewlines)
        if !command.isEmpty { submit(command) }
    }

    @objc func resume() {
        if resumeButton.isEnabled { submit("/resume") }
    }

    override func close() { submit("/quit") }

    private func submit(_ command: String) {
        guard awaitingInstruction else { return }
        awaitingInstruction = false
        orderOut(nil)
        field.abortEditing()
        field.stringValue = ""
        reply(command)
    }

    static func line(_ reply: String) throws -> Data {
        var line = try JSONEncoder().encode(reply)
        line.append(10)
        return line
    }
}
