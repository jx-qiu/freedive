import CoreImage
import ScreenCaptureKit

/// One slot per display, continuously updated by ScreenCaptureKit. The pipe
/// carries only the samples selected at an observation boundary.
struct Sample {
    var seq: Int
    var captured: Double
    let jpeg: Data
}

final class Capture: NSObject, SCStreamOutput, SCStreamDelegate {
    let display: Display
    private let queue = DispatchQueue(label: "skydive.capture", qos: .userInitiated)
    private let context = CIContext()
    private let lock = NSLock()
    private var latest: Sample?
    private var failed = false
    private var stream: SCStream?
    var onLoss: (@MainActor (Capture) -> Void)?

    var available: Bool { lock.withLock { !failed && latest != nil } }

    init(_ display: Display) { self.display = display }

    func start(_ source: SCDisplay, excluding own: [SCRunningApplication]) async throws {
        let filter = SCContentFilter(display: source, excludingApplications: own, exceptingWindows: [])
        let cfg = SCStreamConfiguration()
        cfg.width = display.shotWidth
        cfg.height = display.shotHeight
        cfg.showsCursor = true
        cfg.minimumFrameInterval = CMTime(value: 1, timescale: 30)
        cfg.queueDepth = 3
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
            let lost = latest != nil
            latest = nil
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
        let captured = (info[.displayTime] as? NSNumber).map {
            CMClockMakeHostTimeFromSystemUnits($0.uint64Value).seconds
        } ?? CACurrentMediaTime()
        if status == .idle {
            lock.withLock { latest?.captured = captured }
            return
        }
        if status == .blank || status == .suspended || status == .stopped {
            invalidate(stopped: status == .stopped)
            return
        }
        guard status == .complete, let pixels = buffer.imageBuffer,
              CVPixelBufferGetWidth(pixels) == display.shotWidth,
              CVPixelBufferGetHeight(pixels) == display.shotHeight,
              let jpeg = encode(CIImage(cvPixelBuffer: pixels)) else { return }
        lock.withLock { latest = Sample(seq: (latest?.seq ?? 0) + 1, captured: captured, jpeg: jpeg) }
    }

    private func encode(_ image: CIImage) -> Data? {
        context.jpegRepresentation(of: image, colorSpace: CGColorSpaceCreateDeviceRGB(),
                                    options: [kCGImageDestinationLossyCompressionQuality as CIImageRepresentationOption: 0.9])
    }

    func read() throws -> Sample? {
        try lock.withLock {
            if failed { throw ClientError("Display capture stopped") }
            return latest
        }
    }

    /// Exercise the same transport, geometry and FIFO without capturing a desktop.
    static func fixture() -> [Capture] {
        [Display(id: 11, x: 0, y: 0, width: 640, height: 400, shotWidth: 1280, shotHeight: 800),
         Display(id: 22, x: -800, y: -60, width: 800, height: 600, shotWidth: 800, shotHeight: 600)]
            .map { display in
                let source = Capture(display)
                let image = CIImage(color: .gray).cropped(to: CGRect(x: 0, y: 0, width: display.shotWidth, height: display.shotHeight))
                source.latest = Sample(seq: 1, captured: CACurrentMediaTime(), jpeg: source.encode(image)!)
                return source
            }
    }
}
