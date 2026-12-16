import AppKit

/// The application hosting the instruction stream is never an input target.
/// Follow the process tree across the shell, make and the login process.
final class ControlHost {
    static func find() -> ControlHost? {
        var pid = getppid()
        while pid > 1 {
            if let app = NSRunningApplication(processIdentifier: pid),
               app.activationPolicy == .regular, let url = app.bundleURL {
                return ControlHost(pid: pid, url: url)
            }
            var path = [CTL_KERN, KERN_PROC, KERN_PROC_PID, pid]
            var info = kinfo_proc()
            var size = MemoryLayout<kinfo_proc>.size
            guard sysctl(&path, 4, &info, &size, nil, 0) == 0, size > 0 else { break }
            pid = info.kp_eproc.e_ppid
        }
        return nil
    }

    let pid: pid_t
    let url: URL
    private var workspace: NSRunningApplication?

    init(pid: pid_t, url: URL) {
        self.pid = pid
        self.url = url.standardizedFileURL
    }

    /// Called on the serial input queue. Use the launch result, never a lookup
    /// by bundle path, which would pick the original process again.
    func openSeparateInstance() -> pid_t? {
        if let workspace, !workspace.isTerminated { return workspace.processIdentifier }
        let config = NSWorkspace.OpenConfiguration()
        config.activates = false
        config.createsNewApplicationInstance = true
        // A second instance must not restore the controller's saved windows.
        config.arguments = ["-ApplePersistenceIgnoreState", "YES"]
        let ready = DispatchSemaphore(value: 0)
        var opened: NSRunningApplication?
        NSWorkspace.shared.openApplication(at: url, configuration: config) { app, _ in
            opened = app
            ready.signal()
        }
        let deadline = DispatchTime.now() + 5
        guard ready.wait(timeout: deadline) == .success, let app = opened,
              !app.isTerminated, app.processIdentifier != pid else { return nil }
        // LaunchServices can return a PID before the first window is ready.
        // Wait only on first launch, within the existing open timeout.
        let target = AXNode.application(pid: app.processIdentifier)
        while DispatchTime.now() < deadline, !app.isTerminated {
            if target.node(kAXFocusedWindowAttribute) != nil { break }
            Thread.sleep(forTimeInterval: 0.03)
        }
        guard !app.isTerminated else { return nil }
        workspace = app
        return app.processIdentifier
    }
}
