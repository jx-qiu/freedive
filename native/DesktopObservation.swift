import AppKit
import FreefallCore
import ScreenCaptureKit

/// A window image has its own pixel grid and may be on any display. Keep the
/// original mapping in the client rather than trusting coordinates from the wire.
struct WindowTarget {
    let pid: pid_t
    let id: CGWindowID
    let bounds: CGRect
    let mapping: Mapping

    init(pid: pid_t, id: CGWindowID, bounds: CGRect, width: Int, height: Int) {
        self.pid = pid
        self.id = id
        self.bounds = bounds
        mapping = Mapping(shotW: width, shotH: height, display: DisplayGeometry(
            id: id, x: bounds.minX, y: bounds.minY, widthPt: bounds.width, heightPt: bounds.height,
            scale: Double(width) / bounds.width))
    }

    func parse(_ line: String) -> ParsedLine? {
        let prefix = "window \(id) "
        guard line.hasPrefix(prefix) else { return nil }
        let parsed = CommandParser.parse(String(line.dropFirst(prefix.count)), width: mapping.shotW, height: mapping.shotH)
        switch parsed?.command {
        case .move, .click, .double, .scroll, .drag, .delta, .holdAt: return parsed
        default: return nil
        }
    }

    func matches(_ windows: [[String: Any]], focus: CGRect?, pinned: CGWindowID? = nil) -> Bool {
        DesktopObservation.windowID(windows, pid: pid, focus: focus, pinned: pinned, expectedBounds: bounds) == id
    }
}

struct ObservationRequest: Decodable {
    let detail_window: CGWindowID?
}

/// The agent routes keys independently of the user's frontmost app.
struct DesktopObservation: Encodable {
    let keyboard_target: String?
    let frontmost_app: String?
    let target_visibility: String?

    var held: [String] = []
    var pending = 0
    var keyboard_window: Data?
    var window_captured: Double?
    var window_capture_ms: Double?
    var window_source: String?
    var window_grid: [Int]?
    var window_id: CGWindowID?

    static func windows() -> [[String: Any]]? {
        CGWindowListCopyWindowInfo([.optionOnScreenOnly, .excludeDesktopElements], kCGNullWindowID) as? [[String: Any]]
    }

    @MainActor
    static func read(display: DisplayGeometry, keyboardPID: pid_t?, focus: CGRect?, pinned: CGWindowID?,
                     clock: SessionClock, capture: WindowCapture, request: ObservationRequest?) async -> (Self, WindowTarget?) {
        let target = keyboardPID.flatMap { NSRunningApplication(processIdentifier: $0) }
        let windows = Self.windows()
        var state = Self(display: CGRect(x: display.x, y: display.y, width: display.widthPt, height: display.heightPt),
                         windows: windows, frontmost: Apps.frontmost?.localizedName,
                         keyboard: target.flatMap { app in
                             guard !app.isTerminated, let name = app.localizedName ?? app.bundleIdentifier else { return nil }
                             return (app.processIdentifier, name, app.isHidden)
                         }, focus: focus, pinned: pinned)
        let start = clock.now()
        guard let pid = keyboardPID, state.keyboard_target != nil, state.target_visibility != "hidden",
              let windows, let id = windowID(windows, pid: pid, focus: focus, pinned: pinned) else {
            capture.stop()
            return (state, nil)
        }
        if let (sample, target) = await capture.read(pid: pid, id: id, windows: windows, clock: clock, request: request) {
            state.keyboard_window = sample.jpeg
            state.window_captured = sample.captured
            state.window_capture_ms = clock.ms(since: start)
            state.window_source = sample.source
            state.window_grid = [target.mapping.shotW, target.mapping.shotH]
            state.window_id = id
            return (state, target)
        }
        return (state, nil)
    }

    /// A click selects an exact window. Only an app without a selection uses
    /// Accessibility focus or WindowServer's front-to-back order.
    static func windowID(_ windows: [[String: Any]], pid: pid_t, focus: CGRect?,
                         pinned: CGWindowID? = nil, expectedBounds: CGRect? = nil) -> CGWindowID? {
        for window in windows {
            guard window[kCGWindowLayer as String] as? Int == 0,
                  window[kCGWindowOwnerPID as String] as? pid_t == pid,
                  (window[kCGWindowAlpha as String] as? CGFloat ?? 1) > 0,
                  let id = window[kCGWindowNumber as String] as? CGWindowID,
                  pinned == nil || pinned == id,
                  let bounds = window[kCGWindowBounds as String] as? NSDictionary,
                  let rect = CGRect(dictionaryRepresentation: bounds) else { continue }
            if pinned == nil, let focus {
                guard focus.insetBy(dx: -2, dy: -2).contains(rect),
                      rect.insetBy(dx: -2, dy: -2).contains(focus) else { continue }
            }
            if let expectedBounds, rect != expectedBounds { return nil }
            return id
        }
        return nil
    }

    init(display: CGRect, windows: [[String: Any]]?, frontmost: String?,
         keyboard: (pid: pid_t, name: String, hidden: Bool)?, focus: CGRect? = nil, pinned: CGWindowID? = nil) {
        frontmost_app = frontmost
        keyboard_target = keyboard?.name
        guard let keyboard else {
            target_visibility = nil
            return
        }
        if keyboard.hidden {
            target_visibility = "hidden"
            return
        }
        guard let windows else {
            target_visibility = "unknown"
            return
        }
        // Another window owned by the same process can be on this display.
        if pinned == nil, let focus, !focus.isEmpty, !focus.intersects(display) {
            target_visibility = "on another display"
            return
        }

        // Quartz lists windows front to back, including fully covered ones.
        var uncovered = [display]
        var visibility = "no window on display"
        let ownPID = ProcessInfo.processInfo.processIdentifier
        for window in windows {
            guard window[kCGWindowLayer as String] as? Int == 0,
                  let pid = window[kCGWindowOwnerPID as String] as? pid_t, pid != ownPID,
                  let b = window[kCGWindowBounds as String] as? [String: CGFloat],
                  let x = b["X"], let y = b["Y"], let w = b["Width"], let h = b["Height"] else { continue }
            let rect = CGRect(x: x, y: y, width: w, height: h)
            let alpha = window[kCGWindowAlpha as String] as? CGFloat ?? 1
            guard alpha > 0, !rect.isEmpty else { continue }
            let isTarget = pid == keyboard.pid && (pinned == nil || window[kCGWindowNumber as String] as? CGWindowID == pinned)
            guard display.intersects(rect) else {
                if isTarget && visibility == "no window on display" { visibility = "on another display" }
                continue
            }
            guard uncovered.contains(where: { $0.intersects(rect) }) else {
                if isTarget { visibility = "covered" }
                continue
            }
            if isTarget {
                visibility = "visible"
                break
            }
            if alpha == 1 { uncovered = uncovered.flatMap { $0.subtracting(rect) } }
        }
        target_visibility = visibility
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
