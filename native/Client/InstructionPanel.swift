import AppKit

struct InstructionPrompt: Decodable {
    let message: String
    let initial: Bool
    let canResume: Bool
    let session: String
}

/// Lives in the controller process. A reply hands the desktop back to the agent.
@MainActor
class InstructionPanel: NSPanel, NSTextFieldDelegate {
    let field = NSTextField()
    let actionButton = NSButton()
    private var canResume = false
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
        title = "freedive"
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
        field.delegate = self
        field.target = self
        field.action = #selector(sendInstruction)
        initialFirstResponder = field

        session.font = .monospacedSystemFont(ofSize: 11, weight: .regular)
        session.textColor = .secondaryLabelColor
        session.lineBreakMode = .byTruncatingTail
        session.setContentCompressionResistancePriority(.defaultLow, for: .horizontal)
        session.setContentHuggingPriority(.defaultLow, for: .horizontal)
        let quit = NSButton(title: "Quit", target: self, action: #selector(close))
        quit.keyEquivalent = "q"
        quit.keyEquivalentModifierMask = .command
        actionButton.bezelStyle = .rounded
        actionButton.target = self
        actionButton.action = #selector(sendInstruction)
        actionButton.keyEquivalent = "\r"
        let controls = NSStackView(views: [session, quit, actionButton])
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
        canResume = prompt.canResume
        updateAction()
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

    private var instruction: String {
        field.stringValue.trimmingCharacters(in: .whitespacesAndNewlines)
    }

    func controlTextDidChange(_ notification: Notification) { updateAction() }

    private func updateAction() {
        let empty = instruction.isEmpty
        actionButton.title = empty && canResume ? "Resume" : "Send"
        actionButton.isEnabled = !empty || canResume
    }

    @objc func sendInstruction() {
        let text = instruction
        guard !text.isEmpty || canResume else { return }
        submit(text.isEmpty ? "/resume" : text)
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
