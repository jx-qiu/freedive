import CoreImage
import Metal

/// All image geometry in the pipe uses a top-left origin in capture pixels.
struct Inspection: Decodable {
    let display: UInt32
    let width, height: Int
    let left, top, right, bottom: Int
}

struct ImageRenderer {
    // Share the Metal command queue and compiled kernels between displays.
    private static let context: CIContext = {
        let options: [CIContextOption: Any] = [.cacheIntermediates: false]
        if let gpu = MTLCreateSystemDefaultDevice() {
            return CIContext(mtlDevice: gpu, options: options)
        }
        return CIContext(options: options)
    }()
    private static let rgb = CGColorSpace(name: CGColorSpace.sRGB)!
    private static let gray = CGColorSpace(name: CGColorSpace.genericGrayGamma2_2)!
    static let thumbnailSize = CGSize(width: 128, height: 80)

    /// Match agent.vision.fit, including partial tiles and portrait displays.
    static func fit(_ size: CGSize, tiles: Int) -> CGSize {
        func fits(_ scale: CGFloat) -> Bool {
            ceil(size.width * scale / 32) * ceil(size.height * scale / 32) <= CGFloat(tiles)
        }
        if fits(1) { return size }
        var low: CGFloat = 0, high: CGFloat = 1
        for _ in 0..<20 {
            let mid = (low + high) / 2
            if fits(mid) { low = mid } else { high = mid }
        }
        return CGSize(width: max(1, (size.width * low).rounded(.toNearestOrEven)),
                      height: max(1, (size.height * low).rounded(.toNearestOrEven)))
    }

    static func resize(_ image: CIImage, to size: CGSize) -> CIImage {
        let rect = image.extent
        let origin = image.transformed(by: CGAffineTransform(translationX: -rect.minX, y: -rect.minY))
        if rect.size == size { return origin }
        let scale = CGAffineTransform(scaleX: size.width / rect.width, y: size.height / rect.height)
        // Clamp sampling at the edge and enforce exact integral JPEG dimensions.
        return origin.clampedToExtent().transformed(by: scale, highQualityDownsample: true)
            .cropped(to: CGRect(origin: .zero, size: size))
    }

    static func jpeg(_ image: CIImage) throws -> Data {
        guard let bytes = context.jpegRepresentation(of: image, colorSpace: rgb,
                options: [kCGImageDestinationLossyCompressionQuality as CIImageRepresentationOption: 0.9])
        else { throw ClientError("JPEG encoding failed") }
        return bytes
    }

    static func thumbnail(_ image: CIImage) -> Data {
        let thumb = resize(image, to: thumbnailSize)
        let rowBytes = Int(thumbnailSize.width)
        var data = Data(count: rowBytes * Int(thumbnailSize.height))
        data.withUnsafeMutableBytes { bytes in
            context.render(thumb, toBitmap: bytes.baseAddress!, rowBytes: rowBytes,
                           bounds: thumb.extent, format: .L8, colorSpace: gray)
        }
        return data
    }

    static func detail(_ image: CIImage, _ region: Inspection) throws -> Data {
        let rect = CGRect(x: region.left, y: Int(image.extent.height) - region.bottom,
                          width: region.right - region.left, height: region.bottom - region.top)
        guard !rect.isEmpty, image.extent.contains(rect) else { throw ClientError("Invalid crop") }
        return try jpeg(resize(image.cropped(to: rect), to: fit(rect.size, tiles: 2048)))
    }
}
