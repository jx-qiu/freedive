import AppKit
import FreefallCore

/// Only app names and visibility leave the native client. The agent routes keys
/// to a process independently of the user's frontmost app.
struct DesktopObservation: Encodable {
    let keyboard_target: String?
    let frontmost_app: String?
    let target_visibility: String?
    let visible_apps: [String]?

    static func read(display: DisplayGeometry, keyboardPID: pid_t?) -> Self {
        let target = keyboardPID.flatMap { NSRunningApplication(processIdentifier: $0) }
        let windows = CGWindowListCopyWindowInfo([.optionOnScreenOnly, .excludeDesktopElements],
                                                 kCGNullWindowID) as? [[String: Any]]
        return Self(display: CGRect(x: display.x, y: display.y, width: display.widthPt, height: display.heightPt),
                    windows: windows, frontmost: Apps.frontmost?.localizedName,
                    keyboard: target.flatMap { app in
                        guard !app.isTerminated, let name = app.localizedName ?? app.bundleIdentifier else { return nil }
                        return (app.processIdentifier, name, app.isHidden)
                    })
    }

    init(display: CGRect, windows: [[String: Any]]?, frontmost: String?,
         keyboard: (pid: pid_t, name: String, hidden: Bool)?) {
        frontmost_app = frontmost
        keyboard_target = keyboard?.name
        guard let windows else {
            visible_apps = nil
            target_visibility = keyboard.map { $0.hidden ? "hidden" : "unknown" }
            return
        }

        // Quartz lists windows front to back, including fully covered ones.
        var uncovered = [display]
        var visible = [String]()
        var visibility = "no window on display"
        let ownPID = ProcessInfo.processInfo.processIdentifier
        for window in windows {
            guard window[kCGWindowLayer as String] as? Int == 0,
                  let pid = window[kCGWindowOwnerPID as String] as? pid_t, pid != ownPID,
                  let b = window[kCGWindowBounds as String] as? [String: CGFloat],
                  let x = b["X"], let y = b["Y"], let w = b["Width"], let h = b["Height"] else { continue }
            let rect = CGRect(x: x, y: y, width: w, height: h)
            let alpha = window[kCGWindowAlpha as String] as? CGFloat ?? 1
            guard alpha > 0, display.intersects(rect) else { continue }
            let isTarget = pid == keyboard?.pid
            guard uncovered.contains(where: { $0.intersects(rect) }) else {
                if isTarget && visibility != "visible" { visibility = "covered" }
                continue
            }
            if isTarget { visibility = "visible" }
            let name = isTarget ? keyboard?.name : window[kCGWindowOwnerName as String] as? String
            if let name, !visible.contains(name) { visible.append(name) }
            if alpha == 1 { uncovered = uncovered.flatMap { $0.subtracting(rect) } }
        }
        visible_apps = visible
        target_visibility = keyboard.map { $0.hidden ? "hidden" : visibility }
    }
}

private extension CGRect {
    /// The exposed area around a window consists of up to four disjoint strips.
    func subtracting(_ window: CGRect) -> [CGRect] {
        let cut = intersection(window)
        if cut.isEmpty { return [self] }
        return [
            CGRect(x: minX, y: minY, width: width, height: cut.minY - minY),
            CGRect(x: minX, y: cut.maxY, width: width, height: maxY - cut.maxY),
            CGRect(x: minX, y: cut.minY, width: cut.minX - minX, height: cut.height),
            CGRect(x: cut.maxX, y: cut.minY, width: maxX - cut.maxX, height: cut.height)
        ].filter { !$0.isEmpty }
    }
}
