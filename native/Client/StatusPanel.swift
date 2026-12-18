import AppKit

/// A non-activating control panel. The display stream excludes this process.
@MainActor
final class StatusPanel {
    private let panel = NSPanel(contentRect: .zero, styleMask: [.borderless, .nonactivatingPanel],
                                backing: .buffered, defer: false)
    private let label = NSTextField(wrappingLabelWithString: "")

    init() {
        panel.level = .floating
        panel.hidesOnDeactivate = false
        panel.isReleasedWhenClosed = false
        panel.collectionBehavior = [.canJoinAllSpaces, .fullScreenAuxiliary]
        panel.isOpaque = false
        panel.backgroundColor = .clear
        let stack = NSStackView(views: [label])
        stack.edgeInsets = .init(top: 9, left: 14, bottom: 9, right: 14)
        stack.wantsLayer = true
        stack.layer?.cornerRadius = 13
        stack.layer?.backgroundColor = NSColor(white: 0.10, alpha: 0.96).cgColor
        label.textColor = .white
        label.font = .systemFont(ofSize: 13, weight: .medium)
        label.maximumNumberOfLines = 1
        panel.ignoresMouseEvents = true
        panel.contentView = stack
    }

    func show(_ text: String) {
        guard let screen = NSScreen.screens.first else { return }
        label.stringValue = text
        let size = panel.contentView!.fittingSize
        panel.setFrame(NSRect(x: screen.visibleFrame.midX - size.width/2,
                              y: screen.visibleFrame.maxY - size.height - 12,
                              width: size.width, height: size.height), display: true)
        panel.orderFrontRegardless()
    }

    func hide() { panel.orderOut(nil) }
}
