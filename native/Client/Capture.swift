import CoreImage
import ScreenCaptureKit

/// ScreenCaptureKit can confirm that pixels stayed unchanged. Keep the original
/// capture timestamp distinct from the last such confirmation.
struct VideoFrame {
    let pixels: CVPixelBuffer
    let captured: Double
    var confirmed: Double
}

final class Capture: NSObject, SCStreamOutput, SCStreamDelegate {
    let display: Display
    private let queue = DispatchQueue(label: "skydive.capture", qos: .userInitiated)
    private let lock = NSLock()
    private var video: VideoFrame?
    private var failed = false
    private var stream: SCStream?
    var onLoss: (@MainActor (Capture) -> Void)?

    var available: Bool { lock.withLock { !failed && video != nil } }
    var latestVideo: VideoFrame? { lock.withLock { video } }

    init(_ display: Display) {
        self.display = display
    }

    func start(_ source: SCDisplay, excluding own: [SCRunningApplication]) async throws {
        let filter = SCContentFilter(display: source, excludingApplications: own, exceptingWindows: [])
        let cfg = SCStreamConfiguration()
        cfg.width = display.shotWidth
        cfg.height = display.shotHeight
        cfg.showsCursor = true
        cfg.minimumFrameInterval = CMTime(value: 1, timescale: 30)
        cfg.queueDepth = 4
        cfg.pixelFormat = kCVPixelFormatType_32BGRA
        let stream = SCStream(filter: filter, configuration: cfg, delegate: self)
        self.stream = stream
        try stream.addStreamOutput(self, type: .screen, sampleHandlerQueue: queue)
        try await stream.startCapture()
    }

    func stop() {
        if let stream { stream.stopCapture(completionHandler: nil) }
        stream = nil
    }

    func stream(_ stream: SCStream, didStopWithError error: Error) {
        invalidate(stopped: true)
    }

    private func invalidate(stopped: Bool) {
        let lost = lock.withLock {
            let lost = video != nil
            video = nil
            failed = failed || stopped
            return lost || stopped
        }
        if lost { Task { @MainActor in onLoss?(self) } }
    }

    func stream(_ stream: SCStream, didOutputSampleBuffer buffer: CMSampleBuffer, of type: SCStreamOutputType) {
        guard buffer.isValid,
              let info = (CMSampleBufferGetSampleAttachmentsArray(buffer, createIfNecessary: false)
                          as? [[SCStreamFrameInfo: Any]])?.first,
              let raw = info[.status] as? Int, let status = SCFrameStatus(rawValue: raw) else { return }
        let captured: Double
        if let time = info[.displayTime] as? NSNumber, time.uint64Value > 0 {
            captured = CMClockMakeHostTimeFromSystemUnits(time.uint64Value).seconds
        } else if buffer.presentationTimeStamp.isNumeric, buffer.presentationTimeStamp.seconds > 0 {
            captured = buffer.presentationTimeStamp.seconds
        } else {
            captured = CACurrentMediaTime()
        }
        if status == .idle {
            lock.withLock {
                if let prior = video?.confirmed, captured > prior { video?.confirmed = captured }
            }
            return
        }
        if status == .blank || status == .suspended || status == .stopped {
            invalidate(stopped: status == .stopped)
            return
        }
        guard status == .complete, let pixels = buffer.imageBuffer,
              CVPixelBufferGetWidth(pixels) == display.shotWidth,
              CVPixelBufferGetHeight(pixels) == display.shotHeight else { return }
        lock.withLock { video = VideoFrame(pixels: pixels, captured: captured, confirmed: captured) }
    }

    static func videoFixture() throws -> [Capture] {
        let renderer = CIContext()
        return try [Display(id: 11, x: 0, y: 0, width: 640, height: 400, shotWidth: 1280, shotHeight: 800),
                    Display(id: 22, x: -800, y: -60, width: 800, height: 600, shotWidth: 800, shotHeight: 600)]
            .map { display in
                var pixels: CVPixelBuffer?
                let attrs = [kCVPixelBufferIOSurfacePropertiesKey: [:] as [String: Any]] as CFDictionary
                guard CVPixelBufferCreate(nil, display.shotWidth, display.shotHeight, kCVPixelFormatType_32BGRA,
                                          attrs, &pixels) == kCVReturnSuccess, let pixels else {
                    throw ClientError("Cannot allocate fixture display")
                }
                let image = CIImage(color: display.id == 11 ? .red : .blue)
                renderer.render(image, to: pixels)
                let capture = Capture(display)
                let time = CACurrentMediaTime()
                capture.video = VideoFrame(pixels: pixels, captured: time, confirmed: time)
                return capture
            }
    }
}
