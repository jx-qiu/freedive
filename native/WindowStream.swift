import FreefallCore
import ScreenCaptureKit

struct WindowSample {
    let jpeg: Data
    let captured: Double
    let source: String
}

/// All access is on the capture queue. Each binding has its own slot, so
/// delayed callbacks from a previous window can never wake a new reader.
final class WindowSamples: @unchecked Sendable {
    private(set) var latest: WindowSample?
    private var previous: Data?
    private var waiter: (cutoff: Double, preferChangeUntil: Double, receive: (WindowSample?) -> Void)?

    func publish(_ sample: WindowSample) {
        if let latest, latest.captured >= sample.captured { return }
        latest = sample
        select()
    }

    func read(after: Double?, now: Double, receive: @escaping (WindowSample?) -> Void) {
        // A fresh timestamp alone can precede the app's first redraw. Prefer
        // changed pixels for two frame periods, measured from input posting.
        let interval = 2.0 / 30
        expire()
        waiter = (max(after ?? 0, now - interval), (after ?? -interval) + interval, receive)
        select()
    }

    private func select() {
        guard let waiter, let latest, latest.captured > waiter.cutoff,
              latest.captured >= waiter.preferChangeUntil || latest.jpeg != previous else { return }
        previous = latest.jpeg
        self.waiter = nil
        waiter.receive(latest)
    }

    func expire() {
        let pending = waiter
        waiter = nil
        pending?.receive(nil)
    }
}

/// Encode while the agent is acting or generating. Only the selected JPEG
/// crosses the loopback socket, even when the window animates continuously.
final class WindowStream: NSObject, SCStreamOutput, SCStreamDelegate {
    let target: WindowTarget
    let filter: SCContentFilter
    let clock: SessionClock
    private let queue = DispatchQueue(label: "skydive.window.frames", qos: .userInitiated)
    private let samples = WindowSamples()
    private let ci = CIContext()
    private var capture: SCStream?

    init(window: SCWindow, pid: pid_t, clock: SessionClock) {
        self.clock = clock
        let filter = SCContentFilter(desktopIndependentWindow: window)
        self.filter = filter
        let (width, height) = Mapping.frameSize(widthPt: window.frame.width, heightPt: window.frame.height,
                                                scale: Double(filter.pointPixelScale), maxEdge: 1280)
        target = WindowTarget(pid: pid, id: window.windowID,
                              bounds: window.frame, width: width, height: height)
    }

    private func configuration(detail: Bool) -> SCStreamConfiguration {
        let cfg = SCStreamConfiguration()
        (cfg.width, cfg.height) = detail ? Mapping.frameSize(widthPt: target.bounds.width,
            heightPt: target.bounds.height, scale: Double(filter.pointPixelScale), maxEdge: 2560)
            : (target.mapping.shotW, target.mapping.shotH)
        cfg.showsCursor = false
        cfg.ignoreShadowsSingleWindow = true
        cfg.minimumFrameInterval = CMTime(value: 1, timescale: 30)
        cfg.queueDepth = 3
        cfg.pixelFormat = kCVPixelFormatType_32BGRA
        return cfg
    }

    @MainActor
    func start() async throws {
        let stream = SCStream(filter: filter, configuration: configuration(detail: false), delegate: self)
        capture = stream
        try stream.addStreamOutput(self, type: .screen, sampleHandlerQueue: queue)
        try await stream.startCapture()
    }

    func stop() {
        guard let stream = capture else { return }
        capture = nil
        queue.async { [samples] in samples.expire() }
        Task { try? await stream.stopCapture() }
    }

    func stream(_ stream: SCStream, didOutputSampleBuffer buffer: CMSampleBuffer, of type: SCStreamOutputType) {
        guard type == .screen, buffer.isValid,
              let info = (CMSampleBufferGetSampleAttachmentsArray(buffer, createIfNecessary: false)
                          as? [[SCStreamFrameInfo: Any]])?.first,
              let ticks = (info[.displayTime] as? NSNumber)?.uint64Value, let captured = clock.at(hostTicks: ticks),
              let raw = info[.status] as? Int, let status = SCFrameStatus(rawValue: raw) else { return }
        // Only a real idle notification can advance the time for unchanged pixels.
        if status == .idle, let previous = samples.latest {
            samples.publish(WindowSample(jpeg: previous.jpeg, captured: captured, source: "idle"))
        } else if status == .complete, let pixels = buffer.imageBuffer,
                  CVPixelBufferGetWidth(pixels) == target.mapping.shotW,
                  CVPixelBufferGetHeight(pixels) == target.mapping.shotH,
                  let jpeg = ScreenCapturer.jpeg(pixels, quality: 0.9, context: ci) {
            samples.publish(WindowSample(jpeg: jpeg, captured: captured, source: "stream"))
        }
    }

    func next(after: Double?) async -> WindowSample? {
        await withCheckedContinuation { continuation in
            queue.async { [samples, queue, clock] in
                let timeout = DispatchWorkItem { samples.expire() }
                samples.read(after: after, now: clock.now()) { sample in
                    timeout.cancel()
                    continuation.resume(returning: sample)
                }
                if !timeout.isCancelled {
                    queue.asyncAfter(deadline: .now() + .milliseconds(100), execute: timeout)
                }
            }
        }
    }

    func snapshot(detail: Bool) async throws -> WindowSample? {
        let start = clock.now()
        let image = try await SCScreenshotManager.captureImage(contentFilter: filter, configuration: configuration(detail: detail))
        guard let jpeg = ScreenCapturer.jpeg(image, quality: 0.9) else { return nil }
        return WindowSample(jpeg: jpeg, captured: start, source: detail ? "detail" : "fallback")
    }
}

/// The session owns one binding across turns. A stop also invalidates pending
/// shareable-content lookups, including those interrupted by desktop lock.
final class WindowCapture {
    private var active: WindowStream?
    private var generation = 0

    func stop() {
        generation += 1
        active?.stop()
        active = nil
    }

    @MainActor
    func read(pid: pid_t, id: CGWindowID, windows: [[String: Any]], clock: SessionClock,
              request: ObservationRequest?) async -> (WindowSample, WindowTarget)? {
        if active?.target.pid != pid || active?.target.id != id ||
            active?.target.matches(windows, focus: active?.target.bounds) != true {
            stop()
            let ticket = generation
            guard let content = try? await SCShareableContent.excludingDesktopWindows(true, onScreenWindowsOnly: true),
                  generation == ticket, let window = content.windows.first(where: {
                      $0.windowID == id && $0.owningApplication?.processID == pid
                  }), !window.frame.isEmpty else { return nil }
            let stream = WindowStream(window: window, pid: pid, clock: clock)
            active = stream
            do {
                try await stream.start()
            } catch {
                guard active === stream else { return nil }
                stop()
                guard let sample = try? await stream.snapshot(detail: request?.detail_window == id) else { return nil }
                return (sample, stream.target)
            }
            guard active === stream else { return nil }
        }
        guard let stream = active else { return nil }
        let detail = request?.detail_window == id
        if !detail, let fresh = await stream.next(after: request?.after) {
            guard active === stream else { return nil }
            return (fresh, stream.target)
        }
        // A stalled stream gets a fresh one-shot image and rebinds next turn.
        guard active === stream else { return nil }
        let sample = try? await stream.snapshot(detail: detail)
        guard active === stream else { return nil }
        if !detail { stop() }
        guard let sample else { return nil }
        return (sample, stream.target)
    }
}
