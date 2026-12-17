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
    var line: String?
    var message: String?
}

/// Keep JPEG writes off the main thread so the event tap can always preempt input.
private let output = DispatchQueue(label: "skydive.output")
private func send(_ fields: [String: Any], images: [Data] = []) {
    var data = try! JSONSerialization.data(withJSONObject: fields)
    data.append(10)
    let header = data
    output.async {
        let stream = FileHandle.standardOutput
        stream.write(header)
        for jpeg in images { stream.write(jpeg) }
    }
}

@MainActor
final class Client {
    private let fixture: Bool
    private let live: Bool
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

    init(live: Bool, fixture: Bool, overlay: Bool) {
        self.live = live
        self.fixture = fixture
        executor = InputExecutor(live: live)
        panel = overlay ? StatusPanel() : nil
    }

    func start() {
        if !fixture {
            access = DesktopAccess(onLock: { [weak self] in self?.lock() },
                onUnlock: { send(["event": "unlocked"]) })
            access?.start()
        }
        begin()
    }

    private func begin() {
        guard !finished, access?.check() != false else { return }
        active = true
        if fixture {
            captures = Capture.fixture()
            return
        }
        if live {
            guard CGPreflightPostEventAccess() else {
                stop("Enable Accessibility to control the Mac")
                return
            }
            panel?.show("Skydive  ·  Move mouse to stop")
            tap = Takeover { [weak self] in
                guard self?.active == true, self?.access?.check() != false else { return }
                self?.stop("Physical input detected. Enter /resume to continue.")
            }
            do { try tap?.start() }
            catch { stop("Enable Input Monitoring for physical takeover"); return }
        }
        startup = Task {
            do {
                let content = try await SCShareableContent.excludingDesktopWindows(false, onScreenWindowsOnly: false)
                try Task.checkCancellation()
                let own = content.applications.filter { $0.processID == getpid() }
                let screens = Display.active().map(Capture.init)
                guard !screens.isEmpty else { throw ClientError("No active display") }
                for capture in screens {
                    guard let source = content.displays.first(where: { $0.displayID == capture.display.id }) else {
                        throw ClientError("Display unavailable")
                    }
                    capture.onLoss = { [weak self] lost in
                        guard let self, self.captures.contains(where: { $0 === lost }),
                              self.access?.check() != false else { return }
                        self.stop("Display capture interrupted")
                    }
                    try await capture.start(source, excluding: own)
                    if Task.isCancelled { capture.stop(); return }
                    captures.append(capture)
                }
                startup = nil
            } catch {
                if !Task.isCancelled, access?.check() != false {
                    stop("Display capture failed. Check Screen Recording in make doctor.")
                }
            }
        }
    }

    private func cancelInputs() {
        worker?.cancel()
        worker = nil
        queue.removeAll()
        executor.releaseAll()
    }

    private func clear() {
        active = false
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

    private func lock() {
        guard !finished else { return }
        clear()
        send(["event": "locked"])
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

    private func validLayout() -> Bool {
        guard fixture || captures.map(\.display) == Display.active() else {
            stop("Display layout changed. Enter /resume to capture the new layout.")
            return false
        }
        return true
    }

    func receive(_ request: Request) {
        guard !finished else { return }
        if request.op == "resume" {
            if access?.resume() == true { begin() }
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
        case "observe":
            observation = Task {
                do {
                    while !Task.isCancelled {
                        if startup == nil, try snapshot() { return }
                        try await Task.sleep(for: .milliseconds(5))
                    }
                } catch {
                    if !Task.isCancelled { stop("Display capture interrupted") }
                }
            }
        case "input":
            guard request.line != nil, request.id != nil, queue.count < 12 else {
                stop("Input queue full")
                return
            }
            queue.append((request, CACurrentMediaTime()))
            pump()
        default:
            stop("Invalid client request")
        }
    }

    private func snapshot() throws -> Bool {
        guard active, access?.check() != false, validLayout() else { return true }
        var screens: [[String: Any]] = []
        var images: [Data] = []
        for capture in captures {
            guard let sample = try capture.read() else { return false }
            let display = capture.display
            screens.append(["id": display.id, "x": display.x, "y": display.y,
                            "width": display.width, "height": display.height,
                            "shotWidth": display.shotWidth, "shotHeight": display.shotHeight,
                            "seq": sample.seq, "captured": sample.captured, "bytes": sample.jpeg.count])
            images.append(sample.jpeg)
        }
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
            stop("Display capture interrupted")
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
            send(result)
            worker = nil
            pump()
        }
    }
}
