import AppKit
@testable import FreefallClient
import FreefallCore

// Opt-in proof of concept. The reference image must come from the exact
// window, with no shadow. No screen-wide capture or automatic retry.
struct LiveTrial {
    let target: Target
    let point: CGPoint
    let reference: URL
    let mode: String

    init(_ args: [String]) throws {
        guard args.count == 7, ["--inspect", "--focus", "--click", "--key", "--key-click"].contains(args[0]),
              let pid = pid_t(args[1]), let id = CGWindowID(args[2]),
              let x = Double(args[4]), let y = Double(args[5]),
              NSRunningApplication(processIdentifier: pid)?.bundleIdentifier == args[3],
              CGPreflightScreenCaptureAccess(), AXIsProcessTrusted()
        else { throw ProbeError("expected MODE PID WINDOW BUNDLE LOCAL_X LOCAL_Y REFERENCE_PNG") }
        target = try Target.lookup(pid: pid, id: id)
        point = CGPoint(x: target.frame.minX + x, y: target.frame.minY + y)
        reference = URL(fileURLWithPath: args[6])
        mode = args[0]
    }

    func preview() throws {
        guard let image = NSBitmapImageRep(data: try Data(contentsOf: reference))?.cgImage,
              target.frame.insetBy(dx: 90, dy: 40).contains(point) else { throw ProbeError("invalid reference") }
        let proc = Process()
        proc.executableURL = URL(fileURLWithPath: "/usr/sbin/screencapture")
        let file = reference.deletingLastPathComponent().appendingPathComponent(UUID().uuidString + ".png")
        proc.arguments = ["-x", "-o", "-l", String(target.id), file.path]
        defer { try? FileManager.default.removeItem(at: file) }
        try proc.run()
        proc.waitUntilExit()
        guard proc.terminationStatus == 0, let current = NSBitmapImageRep(data: try Data(contentsOf: file))?.cgImage,
              current.width == image.width, current.height == image.height else { throw ProbeError("capture failed or resized") }
        let sx = CGFloat(image.width) / target.frame.width, sy = CGFloat(image.height) / target.frame.height
        let crop = CGRect(x: (point.x - target.frame.minX - 90) * sx, y: (point.y - target.frame.minY - 40) * sy,
                          width: 180 * sx, height: 80 * sy).integral
        func pixels(_ src: CGImage) throws -> [UInt8] {
            guard let roi = src.cropping(to: crop) else { throw ProbeError("capture region") }
            var bytes = [UInt8](repeating: 0, count: roi.width * roi.height * 4)
            try bytes.withUnsafeMutableBytes { b in
                guard let ctx = CGContext(data: b.baseAddress, width: roi.width, height: roi.height, bitsPerComponent: 8,
                    bytesPerRow: roi.width * 4, space: CGColorSpaceCreateDeviceRGB(), bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue)
                    else { throw ProbeError("invalid capture") }
                ctx.draw(roi, in: CGRect(origin: .zero, size: crop.size))
            }
            return bytes
        }
        guard try pixels(image) == pixels(current) else { throw ProbeError("reference pixels changed") }
        print("target patch matched")
    }

    func foregroundWindow(_ pid: pid_t) throws -> AXUIElement {
        let app = AXUIElementCreateApplication(pid)
        AXUIElementSetMessagingTimeout(app, 0.1)
        var value: CFTypeRef?
        guard AXUIElementCopyAttributeValue(app, kAXFocusedWindowAttribute as CFString, &value) == .success,
              let value, CFGetTypeID(value) == AXUIElementGetTypeID() else { throw ProbeError("no focused window") }
        return value as! AXUIElement
    }

    func checkLocalState(_ stage: String, expected: Bool) throws {
        let app = AXUIElementCreateApplication(target.pid)
        AXUIElementSetMessagingTimeout(app, 0.08)
        var value: CFTypeRef?
        guard AXUIElementCopyAttributeValue(app, kAXFrontmostAttribute as CFString, &value) == .success,
              let flag = value as? Bool else { throw ProbeError("unknown local activation") }
        print(stage, "target AXFrontmost", flag)
        if flag != expected { throw ProbeError("unexpected local activation") }
    }

    func windowsAbove() throws -> [CGWindowID] {
        guard let rows = CGWindowListCopyWindowInfo([.optionOnScreenOnly, .excludeDesktopElements], 0) as? [[String:Any]]
        else { throw ProbeError("no window list") }
        var ids = [CGWindowID]()
        for row in rows {
            guard let id = row[kCGWindowNumber as String] as? CGWindowID,
                  row[kCGWindowLayer as String] as? Int == 0 else { continue }
            if id == target.id { return ids }
            ids.append(id)
        }
        throw ProbeError("window off screen")
    }

    func inactiveSession() -> Bool {
        guard let session = CGSessionCopyCurrentDictionary() as? [String:Any] else { return true }
        return session["CGSSessionScreenIsLocked"] as? Bool == true ||
            session["kCGSSessionOnConsoleKey"] as? Bool != true ||
            session["kCGSessionLoginDoneKey"] as? Bool != true
    }

    func idle() -> Bool {
        guard let p = CGEvent(source: nil)?.location, !target.frame.contains(p),
              NSEvent.pressedMouseButtons == 0, !inactiveSession() else { return false }
        let activity: [CGEventType] = [.keyDown, .keyUp, .flagsChanged, .leftMouseDown, .leftMouseUp,
                                       .rightMouseDown, .rightMouseUp, .scrollWheel, .mouseMoved]
        return activity.allSatisfy { CGEventSource.secondsSinceLastEventType(.combinedSessionState, eventType: $0) > 0.5 }
    }

    private func ready() throws -> Watch {
        let until = Date(timeIntervalSinceNow: 20)
        while true {
            guard Date() < until else { throw ProbeError("desktop busy") }
            RunLoop.current.run(until: Date(timeIntervalSinceNow: 0.10))
            guard idle() else { continue }
            let attempt = try Watch(excluding: target.pid)
            attempt.observe(0.35)
            if attempt.moved || attempt.changed || !idle() { continue }
            try preview()
            attempt.observe(0.03)
            if !attempt.moved && !attempt.changed && idle() { return attempt }
        }
    }

    func run() throws {
        let watch = try ready()
        defer { watch.report() }
        let window = try foregroundWindow(watch.initial.front)
        let above = try windowsAbove()
        func check(_ beforeInput: Bool) throws {
            guard CFEqual(window, try foregroundWindow(watch.initial.front)), try windowsAbove() == above,
                  try Target.lookup(pid: target.pid, id: target.id).frame == target.frame,
                  NSWorkspace.shared.frontmostApplication?.processIdentifier == watch.initial.front,
                  !inactiveSession() else { throw ProbeError("changed desktop or window ordering") }
            if beforeInput && (!idle() || watch.moved) { throw ProbeError("physical input or pointer change") }
            try watch.check()
        }
        try check(true)
        print("foreground window and ordering stable, mode", mode)
        if mode == "--inspect" { return }
        let focus = SyntheticFocus(pid: target.pid, window: target.id)
        try checkLocalState("before", expected: false)
        if mode == "--key-click" {
            let executor = target.executor()
            defer { executor.releaseAll() }
            let grid = WindowTarget(pid: target.pid, id: target.id, bounds: target.frame,
                                    width: Int(target.frame.width), height: Int(target.frame.height))
            guard let p = grid.mapping.toShot(point.x, point.y) else { throw ProbeError("point outside window") }
            try check(true)
            let result = executor.execute(.click(x: p.x, y: p.y, button: .left, count: 1), mapping: grid.mapping)
            guard result.ok else { throw ProbeError(result.error ?? "executor failure") }
            watch.observe(0.13)
            try check(false)
            try checkLocalState("during", expected: true)
        } else {
            try focus.whileActive {
                watch.observe(0.09)
                try checkLocalState("during", expected: true)
                try check(true)
                if mode == "--key" { try focus.selectWindow() }
                if mode == "--click" { try target.click(point) }
                watch.observe(0.13)
                try check(false)
            }
        }
        watch.observe(0.30)
        try check(false)
        try checkLocalState("after", expected: false)
        print("foreground window and ordering stable after cleanup")
    }
}
