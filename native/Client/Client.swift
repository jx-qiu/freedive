import AppKit
import ScreenCaptureKit

struct ClientError: Error {
    let message: String
    init(_ message: String) { self.message = message }
}

struct Request: Decodable {
    let op: String
    var id: Int?
    var display: UInt32?
    var sourceDisplay: UInt32?
    var seq: Int?
    var line: String?
    var message: String?
    var inspection: Inspection?
    var original: Bool?
}

/// Headers and their binary payloads form a single ordered message on the pipe.
private let output = DispatchQueue(label: "skydive.output")
func send(_ fields: [String: Any], images: [Data] = [], written: (@Sendable () -> Void)? = nil) {
    var data = try! JSONSerialization.data(withJSONObject: fields)
    data.append(10)
    let header = data
    output.async {
        let stream = FileHandle.standardOutput
        do {
            try stream.write(contentsOf: header)
            for data in images { try stream.write(contentsOf: data) }
        } catch {
            // ClientMain handles SIGPIPE on the main actor and releases held inputs.
            raise(SIGPIPE)
        }
        written?()
    }
}

@MainActor
final class Client {
    private let fixture: Bool
    private let live: Bool
    private let streaming: Bool
    private var video: VideoOutput?
    private var displayChanges: NSObjectProtocol?
    private let executor: InputExecutor
    private let panel: StatusPanel?
    private var captures: [Capture] = []
    private var access: DesktopAccess?
    private var tap: Takeover?
    private var startup: Task<Void, Never>?
    private var observation: Task<Void, Never>?
    private var worker: Task<Void, Never>?
    private var queue: [(request: Request, received: Double)] = []
    private var finished = false
    private var active = false

    init(live: Bool, fixture: Bool, overlay: Bool, streaming: Bool) {
        self.live = live
        self.fixture = fixture
        self.streaming = streaming
        executor = InputExecutor(live: live)
        panel = overlay ? StatusPanel() : nil
    }

    func start() {
        if !fixture {
            access = DesktopAccess(onLock: { [weak self] in self?.pause() },
                onUnlock: { send(["event": "unlocked"]) })
            access?.start()
        }
        begin()
    }

    private func begin() {
        guard !finished, access?.check() != false else { return }
        active = true
        if fixture {
            do {
                captures = try streaming ? Capture.videoFixture() : Capture.fixture()
                if streaming { try startVideo() }
            } catch { stop("Cannot start video fixture: \(error)") }
            return
        }
        if live {
            guard CGPreflightPostEventAccess() else {
                stop("Enable Accessibility to control the Mac")
                return
            }
            panel?.show("freedive  ·  Move mouse to pause")
            tap = Takeover { [weak self] in
                guard self?.active == true, self?.access?.check() != false else { return }
                self?.pause("Physical input detected.")
            }
            do { try tap?.start() }
            catch { stop("Enable Input Monitoring for physical takeover"); return }
        }
        startup = Task {
            do {
                let content = try await SCShareableContent.excludingDesktopWindows(false, onScreenWindowsOnly: false)
                try Task.checkCancellation()
                let own = content.applications.filter { $0.processID == getpid() }
                let displays = activeDisplays()
                guard !displays.isEmpty else { throw ClientError("No active display") }
                for display in displays {
                    let capture = Capture(display, streaming: streaming)
                    guard let source = content.displays.first(where: { $0.displayID == capture.display.id }) else {
                        throw ClientError("Display unavailable")
                    }
                    capture.onLoss = { [weak client = self] lost in
                        guard let client, client.captures.contains(where: { $0 === lost }),
                              client.access?.check() != false else { return }
                        client.pause("Display capture interrupted.")
                    }
                    try await capture.start(source, excluding: own)
                    if Task.isCancelled { capture.stop(); return }
                    captures.append(capture)
                }
                if streaming { try startVideo() }
                startup = nil
            } catch {
                if !Task.isCancelled, access?.check() != false {
                    stop((error as? ClientError)?.message ?? "Display capture failed. Check Screen Recording in make doctor.")
                }
            }
        }
    }

    private func startVideo() throws {
        if !fixture {
            guard validLayout() else { return }
            displayChanges = NotificationCenter.default.addObserver(
                forName: NSApplication.didChangeScreenParametersNotification, object: nil, queue: .main
            ) { [weak self] _ in
                MainActor.assumeIsolated { _ = self?.validLayout() }
            }
        }
        video = try VideoOutput(captures: captures, fixture: fixture,
            inputs: { [weak self] in
                guard let self else { return ([], 0) }
                return (self.executor.held, self.queue.count + (self.worker == nil ? 0 : 1))
            }, onFailure: { [weak self] in self?.stop($0) })
    }

    private func cancelInputs() {
        worker?.cancel()
        worker = nil
        queue.removeAll()
        executor.releaseAll()
    }

    private func clear() {
        active = false
        if let displayChanges { NotificationCenter.default.removeObserver(displayChanges) }
        displayChanges = nil
        video?.stop()
        video = nil
        tap?.stop()
        tap = nil
        startup?.cancel()
        startup = nil
        observation?.cancel()
        observation = nil
        cancelInputs()
        for capture in captures { capture.stop() }
        captures.removeAll()
        panel?.hide()
    }

    private func pause(_ reason: String? = nil) {
        guard !finished else { return }
        clear()
        var event = ["event": "paused"]
        event["reason"] = reason
        send(event)
    }

    func stop(_ reason: String) {
        guard !finished else { return }
        finished = true
        clear()
        send(["event": "stopped", "reason": reason])
    }

    func close() {
        clear()
        output.async { exit(0) }
    }

    private func activeDisplays() -> [Display] {
        streaming ? Display.active().map(\.videoGrid) : Display.active()
    }

    private func validLayout() -> Bool {
        guard fixture || captures.map(\.display) == activeDisplays() else {
            pause("Display layout changed.")
            return false
        }
        return true
    }

    func receive(_ request: Request) {
        guard !finished else { return }
        if request.op == "pause" {
            pause(request.message ?? "Paused by user.")
            return
        }
        if request.op == "resume" {
            if !active, access?.resume() != false { begin() }
            return
        }
        if request.op == "report" {
            finished = true
            clear()
            panel?.onClick = { [weak self] in self?.close() }
            panel?.show(request.message ?? "", report: true)
            send(["event": "reported"])
            return
        }
        guard active, access?.check() != false else { return }
        switch request.op {
        case "cancel":
            cancelInputs()
            if let id = request.id { send(["event": "cancelled", "through": id]) }
        case "observe" where !streaming:
            observation = Task {
                do {
                    while !Task.isCancelled {
                        if startup == nil, try await snapshot(request) { return }
                        try await Task.sleep(for: .milliseconds(5))
                    }
                } catch {
                    if !Task.isCancelled { pause("Display capture interrupted.") }
                }
            }
        case "input":
            if streaming, video?.accepts(request) != true {
                pause("Invalid input observation.")
                return
            }
            guard request.line != nil, request.id != nil, queue.count < 12 else {
                stop("Input queue full")
                return
            }
            queue.append((request, CACurrentMediaTime()))
            video?.record()
            pump()
        default:
            stop("Invalid client request")
        }
    }

    private func snapshot(_ request: Request) async throws -> Bool {
        guard active, access?.check() != false, validLayout() else { return true }
        var screens: [[String: Any]] = []
        var images: [Data] = []
        let original = request.original == true
        for capture in captures {
            guard let sample = try capture.read() else { return false }
            let display = capture.display
            // The masked benchmark needs source pixels before applying its privacy mask.
            let jpeg = original ? try await sample.originalJPEG() : sample.jpeg
            var detail = Data()
            // A resumed display may have a different capture grid.
            if let region = request.inspection, region.display == display.id,
               region.width == display.shotWidth, region.height == display.shotHeight {
                detail = try await sample.detailJPEG(region)
            }
            try Task.checkCancellation()
            screens.append(["id": display.id, "x": display.x, "y": display.y,
                            "width": display.width, "height": display.height,
                            "shotWidth": display.shotWidth, "shotHeight": display.shotHeight,
                            "viewWidth": original ? display.shotWidth : Int(capture.viewSize.width),
                            "viewHeight": original ? display.shotHeight : Int(capture.viewSize.height),
                            "seq": sample.seq, "captured": sample.captured, "encodeMS": sample.encodeMS,
                            "bytes": jpeg.count, "detailBytes": detail.count])
            images.append(jpeg)
            images.append(sample.thumbnail)
            if !detail.isEmpty { images.append(detail) }
        }
        guard active, access?.check() != false else { return true }
        var state: [String: Any] = ["event": "observation", "sent": CACurrentMediaTime(),
                                    "displays": screens, "held": executor.held,
                                    "pending": queue.count + (worker == nil ? 0 : 1)]
        if !fixture, let point = CGEvent(source: nil)?.location {
            state["cursor"] = captures.compactMap { $0.display.pixel(at: point) }.first
        }
        send(state, images: images)
        return true
    }

    private func pump() {
        guard worker == nil, !queue.isEmpty, active, access?.check() != false, validLayout() else { return }
        guard captures.allSatisfy({ $0.available }) else {
            pause("Display capture interrupted.")
            return
        }
        let (item, received) = queue.removeFirst()
        let display = captures.first { $0.display.id == item.display }?.display
        worker = Task {
            guard !Task.isCancelled else { return }
            let started = CACurrentMediaTime()
            var result: [String: Any] = ["event": "result", "id": item.id!,
                                         "received": received, "started": started]
            do {
                try await executor.execute(item.line!, display: display)
            } catch {
                if Task.isCancelled { return }
                // Never send exception details such as application URLs or filenames.
                result["error"] = (error as? InputError)?.rawValue ?? "execution"
            }
            guard !Task.isCancelled else { return }
            result["finished"] = CACurrentMediaTime()
            worker = nil
            if let video {
                result["held"] = executor.held
                result["seq"] = item.seq
                result["sourceDisplay"] = item.sourceDisplay
                video.record(through: item.id)
            }
            send(result)
            pump()
        }
    }
}
