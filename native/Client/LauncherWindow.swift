import AppKit
import ApplicationServices

/// Only the interactive controller may put away its own launching window.
/// Never follow focus into a different application or choose another window on resume.
@MainActor
final class LauncherWindow {
    private var minimized: AXUIElement?

    private static func foregroundAncestor() -> pid_t? {
        guard let foreground = NSWorkspace.shared.frontmostApplication?.processIdentifier else { return nil }
        var pid = getppid()
        while pid > 1 {
            if pid == foreground { return pid }
            var path = [CTL_KERN, KERN_PROC, KERN_PROC_PID, pid]
            var info = kinfo_proc()
            var size = MemoryLayout<kinfo_proc>.size
            guard sysctl(&path, 4, &info, &size, nil, 0) == 0, size > 0 else { break }
            pid = info.kp_eproc.e_ppid
        }
        return nil
    }

    func minimize() {
        guard DesktopAccess.current(), let host = Self.foregroundAncestor() else { return }
        let app = AXUIElementCreateApplication(host)
        var value: CFTypeRef?
        guard AXUIElementCopyAttributeValue(app, kAXFocusedWindowAttribute as CFString, &value) == .success,
              let value, CFGetTypeID(value) == AXUIElementGetTypeID(),
              NSWorkspace.shared.frontmostApplication?.processIdentifier == host else { return }
        let window = value as! AXUIElement
        if AXUIElementSetAttributeValue(window, kAXMinimizedAttribute as CFString, kCFBooleanTrue) == .success {
            minimized = window
        }
    }

    func restore() {
        if let window = minimized {
            AXUIElementSetAttributeValue(window, kAXMinimizedAttribute as CFString, kCFBooleanFalse)
            minimized = nil
        }
    }
}
