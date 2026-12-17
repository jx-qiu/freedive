import AppKit

/// Identify the shell's GUI host once. A request to open that same app needs
/// a separate foreground instance so text cannot become a new agent instruction.
@MainActor
final class InputApplications {
    private let host: NSRunningApplication?
    private var separate: NSRunningApplication?

    init() {
        var pid = getppid()
        while pid > 1 {
            if let app = NSRunningApplication(processIdentifier: pid), app.activationPolicy == .regular {
                host = app
                return
            }
            var path = [CTL_KERN, KERN_PROC, KERN_PROC_PID, pid]
            var info = kinfo_proc()
            var size = MemoryLayout<kinfo_proc>.size
            guard sysctl(&path, 4, &info, &size, nil, 0) == 0, size > 0 else { break }
            pid = info.kp_eproc.e_ppid
        }
        host = nil
    }

    var promptActive: Bool { host?.isActive == true }

    func open(_ name: String) async throws {
        let workspace = NSWorkspace.shared
        let running = workspace.runningApplications.first {
            $0.localizedName?.caseInsensitiveCompare(name) == .orderedSame ||
            $0.executableURL?.lastPathComponent.caseInsensitiveCompare(name) == .orderedSame
        }
        var url = running?.bundleURL ?? workspace.urlForApplication(withBundleIdentifier: name)
        if url == nil { url = await Self.installed(name) }
        guard let url, url.pathExtension.lowercased() == "app" else { throw InputError.application }
        try Task.checkCancellation()
        let isolate = host?.bundleURL?.standardizedFileURL == url.standardizedFileURL
        let app: NSRunningApplication
        if isolate, let separate, !separate.isTerminated {
            app = separate
            app.activate()
        } else {
            let config = NSWorkspace.OpenConfiguration()
            config.activates = true
            if isolate {
                config.createsNewApplicationInstance = true
                config.arguments = ["-ApplePersistenceIgnoreState", "YES"]
            }
            app = try await workspace.openApplication(at: url, configuration: config)
            guard app != host else { throw InputError.instructionPrompt }
            if isolate { separate = app }
        }
        // LaunchServices can return before the app actually has keyboard focus.
        let deadline = ContinuousClock.now + .seconds(5)
        while !app.isActive {
            guard !app.isTerminated, ContinuousClock.now < deadline else { throw InputError.application }
            try await Task.sleep(for: .milliseconds(25))
        }
    }

    // Run the installed-app scan off the event loop. Match app names, including
    // the localized names shown in Finder, never arbitrary files or folders.
    private nonisolated static func installed(_ name: String) async -> URL? {
        let fm = FileManager.default
        let folders = ["/Applications", "/Applications/Utilities", "/System/Applications",
                       "/System/Applications/Utilities", "/System/Library/CoreServices",
                       fm.homeDirectoryForCurrentUser.path + "/Applications"]
        let apps = folders.flatMap { folder in
            (try? fm.contentsOfDirectory(at: URL(fileURLWithPath: folder), includingPropertiesForKeys: nil)) ?? []
        }.filter { $0.pathExtension.lowercased() == "app" }
        func matches(_ candidate: String) -> Bool {
            let stem = candidate.lowercased().hasSuffix(".app") ? String(candidate.dropLast(4)) : candidate
            return [stem, candidate].contains { $0.caseInsensitiveCompare(name) == .orderedSame }
        }
        return apps.first { matches($0.lastPathComponent) }
            ?? apps.first { matches(fm.displayName(atPath: $0.path)) }
    }
}
