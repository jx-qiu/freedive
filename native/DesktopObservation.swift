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

    func matches(_ windows: [[String: Any]], focus: CGRect?) -> Bool {
        DesktopObservation.windowID(windows, pid: pid, focus: focus, expectedBounds: bounds) == id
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
    let visible_apps: [String]?

    var keyboard_window: Data?
    var window_captured: Double?
    var window_capture_ms: Double?
    var window_grid: [Int]?
    var window_id: CGWindowID?

    static func windows() -> [[String: Any]]? {
        CGWindowListCopyWindowInfo([.optionOnScreenOnly, .excludeDesktopElements], kCGNullWindowID) as? [[String: Any]]
    }

    static func read(display: DisplayGeometry, keyboardPID: pid_t?, focus: CGRect?,
                     clock: SessionClock, detail: CGWindowID?) async -> (Self, WindowTarget?) {
        let target = keyboardPID.flatMap { NSRunningApplication(processIdentifier: $0) }
        let windows = Self.windows()
        var state = Self(display: CGRect(x: display.x, y: display.y, width: display.widthPt, height: display.heightPt),
                         windows: windows, frontmost: Apps.frontmost?.localizedName,
                         keyboard: target.flatMap { app in
                             guard !app.isTerminated, let name = app.localizedName ?? app.bundleIdentifier else { return nil }
                             return (app.processIdentifier, name, app.isHidden)
                         }, focus: focus)
        if let pid = keyboardPID, state.keyboard_target != nil, state.target_visibility != "hidden",
           let id = windowID(windows ?? [], pid: pid, focus: focus),
           let (jpeg, target, captured, duration) = try? await snapshot(pid: pid, id: id, clock: clock, detail: id == detail) {
            state.keyboard_window = jpeg
            state.window_captured = captured
            state.window_capture_ms = duration
            state.window_grid = [target.mapping.shotW, target.mapping.shotH]
            state.window_id = id
            return (state, target)
        }
        return (state, nil)
    }

    /// Match Accessibility focus in global points. Without AX, use WindowServer's
    /// front-to-back order within the target app, including covered windows.
    static func windowID(_ windows: [[String: Any]], pid: pid_t, focus: CGRect?, expectedBounds: CGRect? = nil) -> CGWindowID? {
        for window in windows {
            guard window[kCGWindowLayer as String] as? Int == 0,
                  window[kCGWindowOwnerPID as String] as? pid_t == pid,
                  (window[kCGWindowAlpha as String] as? CGFloat ?? 1) > 0,
                  let id = window[kCGWindowNumber as String] as? CGWindowID,
                  let bounds = window[kCGWindowBounds as String] as? NSDictionary,
                  let rect = CGRect(dictionaryRepresentation: bounds) else { continue }
            if let focus {
                guard focus.insetBy(dx: -2, dy: -2).contains(rect),
                      rect.insetBy(dx: -2, dy: -2).contains(focus) else { continue }
            }
            if let expectedBounds, rect != expectedBounds { return nil }
            return id
        }
        return nil
    }

    private static func snapshot(pid: pid_t, id: CGWindowID, clock: SessionClock,
                                 detail: Bool) async throws -> (Data, WindowTarget, Double, Double)? {
        let content = try await SCShareableContent.excludingDesktopWindows(true, onScreenWindowsOnly: true)
        guard let window = content.windows.first(where: {
            $0.windowID == id && $0.owningApplication?.processID == pid
        }), !window.frame.isEmpty else { return nil }
        let filter = SCContentFilter(desktopIndependentWindow: window)
        let cfg = SCStreamConfiguration()
        let (width, height) = Mapping.frameSize(widthPt: window.frame.width, heightPt: window.frame.height,
                                                scale: Double(filter.pointPixelScale), maxEdge: 1280)
        // Both resolutions use the same input grid.
        (cfg.width, cfg.height) = detail ? Mapping.frameSize(widthPt: window.frame.width,
            heightPt: window.frame.height, scale: Double(filter.pointPixelScale), maxEdge: 2560) : (width, height)
        cfg.showsCursor = false
        cfg.ignoreShadowsSingleWindow = true
        let start = clock.now()
        let image = try await SCScreenshotManager.captureImage(contentFilter: filter, configuration: cfg)
        let captured = clock.now()
        guard let jpeg = NSBitmapImageRep(cgImage: image).representation(using: .jpeg, properties: [.compressionFactor: 0.9])
        else { return nil }
        return (jpeg, WindowTarget(pid: pid, id: id, bounds: window.frame, width: width, height: height),
                captured, (captured - start) * 1000)
    }

    init(display: CGRect, windows: [[String: Any]]?, frontmost: String?,
         keyboard: (pid: pid_t, name: String, hidden: Bool)?, focus: CGRect? = nil) {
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
            guard alpha > 0, !rect.isEmpty else { continue }
            let isTarget = pid == keyboard?.pid
            guard display.intersects(rect) else {
                if isTarget && visibility == "no window on display" { visibility = "on another display" }
                continue
            }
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
        target_visibility = keyboard.map { target in
            if target.hidden { return "hidden" }
            // Another window owned by the same process can be on this display.
            if let focus, !focus.isEmpty, !focus.intersects(display) { return "on another display" }
            return visibility
        }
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
