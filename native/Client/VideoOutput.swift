import AppKit

struct InputState: Equatable {
    let held: [String]
    let pending: Int
    let through: Int
    let cursor: [Int]?

    static let empty = InputState(held: [], pending: 0, through: 0, cursor: nil)
}

/// Display samples can arrive after a newer action has completed. Never attach
/// that action's receipt or cursor position to pixels that predate it.
struct InputHistory {
    private var changes: [(time: Double, state: InputState)] = []

    mutating func record(_ state: InputState, at time: Double) {
        guard changes.last?.state != state else { return }
        changes.append((time, state))
        if changes.count > 256 { changes.removeFirst() }
    }

    func state(at time: Double) -> InputState {
        changes.last(where: { $0.time <= time })?.state ?? .empty
    }
}

struct VideoStamp {
    let captured: Double
    let through: Int
    let sent: Double
    var held: [String] = []

    func shouldSend(after previous: VideoStamp?) -> Bool {
        guard let previous else { return true }
        // A timed release changes held inputs without advancing through.
        return captured > previous.captured || through > previous.through
            || held != previous.held || sent - previous.sent >= 0.1
    }
}

@MainActor
final class VideoOutput {
    private let captures: [Capture]
    private let fixture: Bool
    private let inputs: () -> ([String], Int)
    private var history = InputHistory()
    private var through = 0
    private var sequences: [UInt32: Int] = [:]
    private var tasks: [Task<Void, Never>] = []

    init(captures: [Capture], fixture: Bool, inputs: @escaping () -> ([String], Int),
         onFailure: @escaping (String) -> Void) throws {
        self.captures = captures
        self.fixture = fixture
        self.inputs = inputs
        let encoders = try captures.map { try VideoEncoder(display: $0.display) }
        let displays = captures.map { capture -> [String: Any] in
            let d = capture.display
            return ["id": d.id, "x": d.x, "y": d.y, "width": d.width, "height": d.height,
                    "shotWidth": d.shotWidth, "shotHeight": d.shotHeight]
        }
        send(["event": "layout", "displays": displays])
        tasks.append(Task {
            while !Task.isCancelled {
                record()
                try? await Task.sleep(for: .milliseconds(10))
            }
        })
        for (capture, encoder) in zip(captures, encoders) {
            tasks.append(Task {
                do { try await publish(capture, encoder: encoder) }
                catch {
                    if !Task.isCancelled { onFailure((error as? ClientError)?.message ?? "Video capture failed.") }
                }
            })
        }
    }

    func stop() {
        for task in tasks { task.cancel() }
        tasks.removeAll()
    }

    func accepts(_ request: Request) -> Bool {
        guard let source = request.sourceDisplay, let seq = request.seq,
              let last = sequences[source], request.display == nil || request.display == source else { return false }
        return seq > 0 && seq <= last
    }

    func record(through completed: Int? = nil) {
        if let completed { through = completed }
        let (held, pending) = inputs()
        var cursor: [Int]?
        if fixture {
            cursor = [11, 640, 400]
        } else if let point = CGEvent(source: nil)?.location {
            cursor = captures.compactMap { $0.display.pixel(at: point) }.first
        }
        let state = InputState(held: held, pending: pending, through: through, cursor: cursor)
        history.record(state, at: CACurrentMediaTime())
    }

    /// One encode and pipe write in flight per display. A slow reader skips
    /// raw captures, never an encoded frame needed by the next P-frame.
    private func publish(_ capture: Capture, encoder: VideoEncoder) async throws {
        let id = capture.display.id
        var previous: VideoStamp?
        while !Task.isCancelled {
            let now = CACurrentMediaTime()
            guard let frame = capture.latestVideo else {
                try await Task.sleep(for: .milliseconds(6))
                continue
            }
            let confirmed = fixture ? now : frame.confirmed
            let state = history.state(at: confirmed)
            let stamp = VideoStamp(captured: frame.captured, through: state.through, sent: now, held: state.held)
            guard stamp.shouldSend(after: previous) else {
                try await Task.sleep(for: .milliseconds(6))
                continue
            }
            guard let unit = try await encoder.encode(frame.pixels, time: now) else {
                try await Task.sleep(for: .milliseconds(6))
                continue
            }
            try Task.checkCancellation()
            previous = stamp
            sequences[id, default: 0] += 1
            var fields: [String: Any] = [
                "event": "video", "display": id, "seq": sequences[id]!,
                "captured": frame.captured, "confirmed": confirmed,
                "bytes": unit.bytes.count, "key": unit.key,
                "held": state.held, "pending": state.pending, "through": state.through,
                "encodeMS": (CACurrentMediaTime() - now) * 1000,
            ]
            fields["cursor"] = state.cursor
            await withCheckedContinuation { continuation in
                send(fields, payload: unit.bytes) { continuation.resume() }
            }
        }
    }
}
