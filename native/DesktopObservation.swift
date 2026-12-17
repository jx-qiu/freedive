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

    func center(of rect: CGRect) -> [Int]? {
        let p = CGPoint(x: rect.midX, y: rect.midY)
        guard !rect.isEmpty, bounds.contains(p) else { return nil }
        return [Int((p.x - bounds.minX) * CGFloat(mapping.shotW) / bounds.width),
                Int((p.y - bounds.minY) * CGFloat(mapping.shotH) / bounds.height)]
    }
}

/// A bounded map of visible controls. Read names, not editable field values.
struct Control: Encodable {
    let center: [Int]
    let role: String
    let name: String
    let checked: Bool?
    let focused: Bool?
    var scroll: String?

    // Keep short, complete labels with their positions. A truncated value
    // could be mistaken for a different name or number.
    static func caption(_ value: String?) -> String? {
        guard let value, value.utf8.count <= 128 else { return nil }
        let text = value.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !text.isEmpty, text.count <= 64, text.rangeOfCharacter(from: .controlCharacters) == nil else { return nil }
        return text
    }

    static func position(_ value: Double, low: Double, high: Double, vertical: Bool) -> String? {
        // Some AX scrollbars use normalized values but report both limits as zero.
        let upper = low == 0 && high == 0 ? 1 : high
        guard low < upper, value >= low, value <= upper else { return nil }
        if value == low { return vertical ? "top" : "left" }
        if value == upper { return vertical ? "bottom" : "right" }
        let fraction = (value - low) / (upper - low)
        guard fraction.isFinite else { return nil }
        return "\(vertical ? "vertical" : "horizontal") \(Int((fraction * 100).rounded()))%"
    }

    static func scrollPosition(_ node: AXNode, vertical: Bool) -> String? {
        let key = vertical ? kAXVerticalScrollBarAttribute : kAXHorizontalScrollBarAttribute
        guard let bar = node.node(key), bar.enabled, bar.role == kAXScrollBarRole,
              let value = (bar.attr(kAXValueAttribute) as? NSNumber)?.doubleValue else { return nil }
        return position(value, low: (bar.attr(kAXMinValueAttribute) as? NSNumber)?.doubleValue ?? 0,
                        high: (bar.attr(kAXMaxValueAttribute) as? NSNumber)?.doubleValue ?? 1, vertical: vertical)
    }

    static func visible(in window: AXNode, target: WindowTarget, focus: AXNode?) -> [Self] {
        let deadline = ProcessInfo.processInfo.systemUptime + 0.08
        var result = [Self]()
        var captions = [Self]()
        var pending = [(window, target.bounds)]
        var remaining = 800
        while let (node, clip) = pending.popLast(), remaining > 0, result.count < 36 || captions.count < 64,
              ProcessInfo.processInfo.systemUptime < deadline {
            remaining -= 1
            let role = node.role
            if role == "AXStaticText" {
                if captions.count < 64, let rect = node.frame, clip.contains(rect),
                   let point = target.center(of: rect), !node.isSecure, let text = caption(node.value) {
                    captions.append(Self(center: point, role: "StaticText", name: text, checked: nil, focused: nil))
                }
                continue
            }
            if ["AXImage", "AXMenu", "AXMenuBar"].contains(role) { continue }
            if AXNode.textRoles.contains(role) || AXNode.pressRoles.contains(role) {
                guard result.count < 36, !node.isSecure, node.enabled, let rect = node.frame,
                      clip.contains(CGPoint(x: rect.midX, y: rect.midY)),
                      let point = target.center(of: rect) else { continue }
                var label = node.title
                if label.isEmpty { label = node.label }
                if label.isEmpty, AXNode.textRoles.contains(role) {
                    label = node.string(kAXPlaceholderValueAttribute) ?? ""
                }
                let toggle = role == "AXCheckBox" || role == "AXRadioButton"
                let checked = toggle ? (node.attr(kAXValueAttribute) as? NSNumber)?.boolValue : nil
                let focused = focus.map { CFEqual($0.element, node.element) } == true
                result.append(Self(center: point, role: String(role.dropFirst(2)),
                                   name: String(label.prefix(64)), checked: checked, focused: focused ? true : nil))
                continue
            }
            var viewport = clip
            if role == "AXScrollArea", let frame = node.frame {
                viewport = clip.intersection(frame)
                if viewport.isEmpty { continue }
                let positions = [true, false].compactMap { scrollPosition(node, vertical: $0) }
                if result.count < 36, !positions.isEmpty, let point = target.center(of: viewport) {
                    result.append(Self(center: point, role: "ScrollArea", name: "", checked: nil,
                                       focused: nil, scroll: positions.joined(separator: ", ")))
                }
            }
            let children = node.attr(kAXVisibleChildrenAttribute) as? [AXUIElement]
            let nodes = children.map { $0.map(AXNode.init) } ?? node.children
            pending += nodes.prefix(remaining).reversed().map { ($0, viewport) }
        }
        return result + captions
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
    var window_edited: Bool?
    var keyboard_focus: String?
    var text_selection: [String: Int]?
    var controls: [Control]?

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
            let app = AXNode.application(pid: pid)
            if let window = app.node(kAXFocusedWindowAttribute), let rect = window.frame,
               rect.insetBy(dx: -2, dy: -2).contains(target.bounds),
               target.bounds.insetBy(dx: -2, dy: -2).contains(rect) {
                state.window_edited = window.attr(kAXEditedAttribute) as? Bool
                let focused = app.focused
                if let field = focused, !field.isSecure {
                    state.keyboard_focus = field.role
                    if field.isText, let range = Executor.AXTextField(field).readRange(),
                       range.location != NSNotFound, range.location >= 0, range.length >= 0 {
                        // Offsets are in the AX text coordinate system. Never
                        // request the selected string or contents of the field.
                        var info = ["start": range.location, "length": range.length]
                        if let count = field.attr(kAXNumberOfCharactersAttribute) as? NSNumber {
                            info["total"] = count.intValue
                        }
                        if let line = field.attr(kAXInsertionPointLineNumberAttribute) as? NSNumber {
                            info["line_index"] = line.intValue
                        }
                        state.text_selection = info
                    }
                }
                state.controls = Control.visible(in: window, target: target, focus: focused)
            }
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
        // Keep the same command and accessibility grid at both resolutions.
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
