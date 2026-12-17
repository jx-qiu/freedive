import CoreImage
import ScreenCaptureKit

/// One slot per display, continuously updated by ScreenCaptureKit. The pipe
/// carries only the samples selected at an observation boundary.
struct Sample {
    let seq: Int
    var captured: Double
    let source: CIImage
    let jpeg, thumbnail: Data
    let encodeMS: Double

    init(seq: Int, captured: Double, image: CIImage, size: CGSize) throws {
        self.seq = seq
        self.captured = captured
        self.source = image
        let start = CACurrentMediaTime()
        let preview = ImageRenderer.resize(image, to: size)
        jpeg = try ImageRenderer.jpeg(preview)
        thumbnail = ImageRenderer.thumbnail(preview)
        encodeMS = (CACurrentMediaTime() - start) * 1000
    }

    // Render occasional extra views off the main actor so takeover stays responsive.
    func detailJPEG(_ region: Inspection) async throws -> Data {
        try ImageRenderer.detail(source, region)
    }

    func originalJPEG() async throws -> Data {
        try ImageRenderer.jpeg(source)
    }
}

final class Capture: NSObject, SCStreamOutput, SCStreamDelegate {
    let display: Display
    private let queue = DispatchQueue(label: "skydive.capture", qos: .userInitiated)
    let viewSize: CGSize
    private let lock = NSLock()
    private var latest: Sample?
    private var failed = false
    private var stream: SCStream?
    var onLoss: (@MainActor (Capture) -> Void)?

    var available: Bool { lock.withLock { !failed && latest != nil } }

    init(_ display: Display, displayCount: Int) {
        self.display = display
        let size = CGSize(width: display.shotWidth, height: display.shotHeight)
        viewSize = ImageRenderer.fit(size, tiles: min(768, 1536 / displayCount))
    }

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
              CVPixelBufferGetHeight(pixels) == display.shotHeight else { return }
        let seq = lock.withLock { (latest?.seq ?? 0) + 1 }
        do {
            let sample = try Sample(seq: seq, captured: captured, image: CIImage(cvPixelBuffer: pixels), size: viewSize)
            lock.withLock { latest = sample }
        } catch { invalidate(stopped: true) }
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
                let source = Capture(display, displayCount: 2)
                let image = CIImage(color: .gray).cropped(to: CGRect(x: 0, y: 0, width: display.shotWidth, height: display.shotHeight))
                source.latest = try! Sample(seq: 1, captured: CACurrentMediaTime(), image: image, size: source.viewSize)
                return source
            }
    }
}
