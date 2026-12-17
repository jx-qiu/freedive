import CoreImage
import Testing
@testable import SkydiveClient

struct ImageRendererTests {
    @Test func displayBudgetsPreserveAspectAndNeverUpscale() {
        func fit(_ w: Int, _ h: Int, _ tiles: Int) -> CGSize {
            ImageRenderer.fit(CGSize(width: w, height: h), tiles: tiles)
        }
        #expect(fit(2560, 1663, 512) == CGSize(width: 887, height: 576))
        #expect(fit(1440, 2560, 512) == CGSize(width: 540, height: 960))
        #expect(fit(2560, 1440, 512) == CGSize(width: 960, height: 540))
        #expect(fit(2560, 1663, 768) == CGSize(width: 1084, height: 704))
        #expect(fit(320, 200, 768) == CGSize(width: 320, height: 200))
    }

    @Test func previewAndInspectionUseTheSameTopLeftOrigin() throws {
        // Core Image uses bottom-left coordinates. The small white area must
        // appear at the top right in the JPEG and fill the requested crop.
        let base = CIImage(color: .black).cropped(to: CGRect(x: 0, y: 0, width: 2560, height: 1663))
        let white = CIImage(color: .white).cropped(to: CGRect(x: 1920, y: 1263, width: 640, height: 400))
        let sample = try Sample(seq: 1, captured: 1, image: white.composited(over: base),
                                size: CGSize(width: 887, height: 576))
        let preview = try #require(CIImage(data: sample.jpeg))
        #expect(preview.extent.size == CGSize(width: 887, height: 576))
        #expect(sample.thumbnail.count == 128 * 80)
        #expect(sample.thumbnail.filter { $0 > 220 }.count > 500)
        #expect(sample.thumbnail.filter { $0 < 20 }.count > 9000)
        let region = Inspection(display: 1, width: 2560, height: 1663, left: 1920, top: 0, right: 2560, bottom: 400)
        let detail = try ImageRenderer.detail(sample.source, region)
        let decoded = try #require(CIImage(data: detail))
        #expect(decoded.extent.size == CGSize(width: 640, height: 400))
        #expect(ImageRenderer.thumbnail(decoded).allSatisfy { $0 > 245 })
        let full = Inspection(display: 1, width: 2560, height: 1663, left: 0, top: 0, right: 2560, bottom: 1663)
        let larger = try ImageRenderer.detail(sample.source, full)
        let hd = try #require(CIImage(data: larger))
        #expect(hd.extent.size == ImageRenderer.fit(base.extent.size, tiles: 2048))
        #expect(hd.extent.width > preview.extent.width)
    }
}
