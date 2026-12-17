import AppKit

@MainActor
enum InputApplications {
    static func open(_ name: String) async throws {
        let workspace = NSWorkspace.shared
        let running = workspace.runningApplications.first {
            $0.localizedName?.caseInsensitiveCompare(name) == .orderedSame ||
            $0.executableURL?.lastPathComponent.caseInsensitiveCompare(name) == .orderedSame
        }
        var url = running?.bundleURL ?? workspace.urlForApplication(withBundleIdentifier: name)
        if url == nil { url = await Self.installed(name) }
        guard let url, url.pathExtension.lowercased() == "app" else { throw InputError.application }
        try Task.checkCancellation()
        let config = NSWorkspace.OpenConfiguration()
        config.activates = true
        let app = try await workspace.openApplication(at: url, configuration: config)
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
