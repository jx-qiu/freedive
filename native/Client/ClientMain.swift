import AppKit

@main
struct ClientMain {
    @MainActor static func main() {
        let args = CommandLine.arguments.dropFirst()
        if args.first == "doctor" {
            let recording = CGPreflightScreenCaptureAccess()
            let posting = CGPreflightPostEventAccess()
            let monitoring = CGPreflightListenEventAccess()
            for (label, ok) in [("Screen Recording", recording), ("Accessibility (post events)", posting),
                                ("Input Monitoring", monitoring)] {
                print("\(label) · \(ok ? "OK" : "check permission")")
            }
            print("Displays · \(Display.connected().count) connected · \(Display.active().count) active")
            if !DesktopAccess.current() { print("Capture paused until the desktop is active and unlocked") }
            exit(recording && posting && monitoring ? 0 : 1)
        }

        guard let mode = args.first, ["--execute", "--preview", "--fixture"].contains(mode),
              args.count == 1 || (mode == "--execute" && Array(args.dropFirst()) == ["--overlay"]) else {
            fputs("Usage: SkydiveClient doctor | --execute [--overlay] | --preview | --fixture\n", stderr)
            exit(2)
        }
        let app = NSApplication.shared
        app.setActivationPolicy(.accessory)
        let client = Client(live: mode == "--execute", fixture: mode == "--fixture", overlay: args.contains("--overlay"))
        // Take the same release path on a terminal interrupt and a clean pipe close.
        let signals = [SIGINT, SIGTERM, SIGHUP, SIGPIPE].map { number in
            signal(number, SIG_IGN)
            let source = DispatchSource.makeSignalSource(signal: number, queue: .main)
            source.setEventHandler { client.close() }
            source.resume()
            return source
        }
        client.start()
        DispatchQueue.global(qos: .userInitiated).async {
            while let line = readLine() {
                guard let request = try? JSONDecoder().decode(Request.self, from: Data(line.utf8)) else { break }
                DispatchQueue.main.async { client.receive(request) }
            }
            DispatchQueue.main.async { client.close() }
        }
        withExtendedLifetime(signals) { app.run() }
    }
}
