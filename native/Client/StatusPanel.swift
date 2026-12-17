import AppKit

/// A non-activating control panel. The display stream excludes this process.
@MainActor
final class StatusPanel: NSObject {
    private let panel = NSPanel(contentRect: .zero, styleMask: [.borderless, .nonactivatingPanel],
                                backing: .buffered, defer: false)
    private let label = NSTextField(wrappingLabelWithString: "")
    private let button = NSButton()
    var onClick: (() -> Void)?

    override init() {
        super.init()
        panel.level = .floating
        panel.hidesOnDeactivate = false
        panel.isReleasedWhenClosed = false
        panel.collectionBehavior = [.canJoinAllSpaces, .fullScreenAuxiliary]
        panel.isOpaque = false
        panel.backgroundColor = .clear
        let stack = NSStackView(views: [label, button])
        stack.edgeInsets = .init(top: 9, left: 14, bottom: 9, right: 14)
        stack.wantsLayer = true
        stack.layer?.cornerRadius = 13
        stack.layer?.backgroundColor = NSColor(white: 0.10, alpha: 0.96).cgColor
        label.textColor = .white
        label.font = .systemFont(ofSize: 13, weight: .medium)
        label.isSelectable = true
        button.target = self
        button.action = #selector(clicked)
        button.bezelStyle = .rounded
        panel.contentView = stack
    }

    @objc private func clicked() { onClick?() }

    func show(_ text: String, report: Bool = false) {
        guard let screen = NSScreen.screens.first else { return }
        label.stringValue = text
        label.preferredMaxLayoutWidth = report ? 420 : 200
        label.maximumNumberOfLines = report ? 12 : 1
        panel.ignoresMouseEvents = !report
        button.isHidden = !report
        button.title = "Dismiss"
        let size = panel.contentView!.fittingSize
        panel.setFrame(NSRect(x: screen.visibleFrame.midX - size.width/2,
                              y: screen.visibleFrame.maxY - size.height - 12,
                              width: size.width, height: size.height), display: true)
        panel.orderFrontRegardless()
    }

    func hide() { panel.orderOut(nil) }
}
