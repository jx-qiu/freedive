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
            let active = Display.active().count
            let unlocked = DesktopAccess.current()
            print("Displays · \(Display.connected().count) connected · \(active) active")
            if !recording || !posting || !monitoring {
                print("Enable missing permissions in System Settings → Privacy & Security.")
            }
            if active == 0 || !unlocked { print("Wake the display and unlock your Mac.") }
            exit(recording && posting && monitoring && active > 0 && unlocked ? 0 : 1)
        }

        let modes = ["--controller", "--stream", "--stream-preview", "--stream-fixture"]
        guard let mode = args.first, modes.contains(mode),
              args.count == 1 || (mode == "--stream" && Array(args.dropFirst()) == ["--overlay"]) else {
            fputs("Usage: SkydiveClient doctor | \(modes.joined(separator: " | "))\n", stderr)
            exit(2)
        }
        let app = NSApplication.shared
        app.setActivationPolicy(.accessory)
        if mode == "--controller" {
            let launcher = LauncherWindow()
            func close() {
                launcher.restore()
                exit(0)
            }
            func send(_ reply: String) {
                do { try FileHandle.standardOutput.write(contentsOf: InstructionPanel.line(reply)) }
                catch { close() }
                if reply == "/quit" { close() }
            }
            let panel = InstructionPanel(reply: send)
            serve(start: {
                launcher.minimize()
                send("ready")
            }, receive: panel.present, close: close)
            return
        }
        let client = Client(live: mode == "--stream", fixture: mode == "--stream-fixture",
                            overlay: args.contains("--overlay"))
        serve(start: client.start, receive: client.receive, close: client.close)
    }

    @MainActor private static func serve<Message: Decodable>(start: () -> Void,
        receive: @escaping @MainActor (Message) -> Void, close: @escaping @MainActor () -> Void) {
        // Take the same release path on a terminal interrupt and a clean pipe close.
        let signals = [SIGINT, SIGTERM, SIGHUP, SIGPIPE].map { number in
            signal(number, SIG_IGN)
            let source = DispatchSource.makeSignalSource(signal: number, queue: .main)
            source.setEventHandler { close() }
            source.resume()
            return source
        }
        start()
        DispatchQueue.global(qos: .userInitiated).async {
            while let line = readLine() {
                guard let request = try? JSONDecoder().decode(Message.self, from: Data(line.utf8)) else { break }
                DispatchQueue.main.async { receive(request) }
            }
            DispatchQueue.main.async { close() }
        }
        withExtendedLifetime(signals) { NSApplication.shared.run() }
    }
}
