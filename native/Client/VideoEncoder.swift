import Foundation
import VideoToolbox

/// One H.264 access unit. WebRTC expects Annex B rather than VideoToolbox's
/// length-prefixed NAL units. Repeat the parameter sets at every sync sample
/// so a receiver can join an already-running capture.
struct AccessUnit {
    let bytes: Data
    let key: Bool

    init(_ sample: CMSampleBuffer) throws {
        guard let block = sample.dataBuffer, let format = sample.formatDescription else {
            throw ClientError("Empty H.264 output")
        }
        let attachments = CMSampleBufferGetSampleAttachmentsArray(sample, createIfNecessary: false)
            as? [[String: Any]]
        key = attachments?.first?[kCMSampleAttachmentKey_NotSync as String] as? Bool != true
        let start: [UInt8] = [0, 0, 0, 1]
        var data = Data()
        if key {
            var count = 0
            var index = 0
            repeat {
                var parameter: UnsafePointer<UInt8>?
                var length = 0
                var prefix: Int32 = 0
                guard CMVideoFormatDescriptionGetH264ParameterSetAtIndex(format, parameterSetIndex: index,
                        parameterSetPointerOut: &parameter, parameterSetSizeOut: &length,
                        parameterSetCountOut: &count, nalUnitHeaderLengthOut: &prefix) == noErr,
                      let parameter, prefix == 4 else { throw ClientError("Invalid H.264 parameter set") }
                data.append(contentsOf: start)
                data.append(parameter, count: length)
                index += 1
            } while index < count
        }
        // Copy once, then rewrite each four-byte length to a start code in place.
        let length = CMBlockBufferGetDataLength(block)
        let offset = data.count
        data.count += length
        try data.withUnsafeMutableBytes { (raw: UnsafeMutableRawBufferPointer) in
            guard length > 0, let base = raw.baseAddress?.advanced(by: offset),
                  CMBlockBufferCopyDataBytes(block, atOffset: 0, dataLength: length, destination: base) == noErr
            else { throw ClientError("Cannot read H.264 access unit") }
            var pos = 0
            while pos < length {
                guard pos + 4 <= length else { throw ClientError("Truncated H.264 header") }
                let n = Int(UInt32(bigEndian: base.loadUnaligned(fromByteOffset: pos, as: UInt32.self)))
                guard n > 0, pos + 4 + n <= length else { throw ClientError("Invalid H.264 NAL length") }
                base.storeBytes(of: UInt32(1).bigEndian, toByteOffset: pos, as: UInt32.self)
                pos += 4 + n
            }
        }
        bytes = data
    }
}

final class VideoEncoder {
    private let session: VTCompressionSession

    init(display: Display) throws {
        let spec = [kVTVideoEncoderSpecification_RequireHardwareAcceleratedVideoEncoder: true,
                    kVTVideoEncoderSpecification_EnableLowLatencyRateControl: true] as CFDictionary
        var created: VTCompressionSession?
        let status = VTCompressionSessionCreate(allocator: nil, width: Int32(display.shotWidth),
            height: Int32(display.shotHeight), codecType: kCMVideoCodecType_H264, encoderSpecification: spec,
            imageBufferAttributes: nil, compressedDataAllocator: nil, outputCallback: nil, refcon: nil,
            compressionSessionOut: &created)
        guard status == noErr, let created else { throw ClientError("Cannot start H.264 encoder (\(status))") }
        session = created
        // Limit sustained bandwidth. The first IDR can exceed the bitrate target.
        let properties: [CFString: Any] = [
            kVTCompressionPropertyKey_RealTime: true,
            kVTCompressionPropertyKey_AllowFrameReordering: false,
            kVTCompressionPropertyKey_ProfileLevel: kVTProfileLevel_H264_ConstrainedBaseline_AutoLevel,
            kVTCompressionPropertyKey_MaxKeyFrameIntervalDuration: 1,
            kVTCompressionPropertyKey_ExpectedFrameRate: 30,
            kVTCompressionPropertyKey_AverageBitRate: 6_000_000,
            kVTCompressionPropertyKey_DataRateLimits: [480_000, 0.4],
        ]
        let configured = VTSessionSetProperties(session, propertyDictionary: properties as CFDictionary)
        guard configured == noErr else { throw ClientError("Cannot configure H.264 encoder (\(configured))") }
    }

    deinit { VTCompressionSessionInvalidate(session) }

    func encode(_ pixels: CVPixelBuffer, time: Double) async throws -> AccessUnit? {
        let pts = CMTime(seconds: time, preferredTimescale: 90_000)
        return try await withCheckedThrowingContinuation { continuation in
            let status = VTCompressionSessionEncodeFrame(session, imageBuffer: pixels,
                presentationTimeStamp: pts, duration: .invalid, frameProperties: nil, infoFlagsOut: nil
            ) { code, flags, sample in
                if flags.contains(.frameDropped) {
                    continuation.resume(returning: nil)
                } else if code == noErr, let sample {
                    continuation.resume(with: Result { try AccessUnit(sample) })
                } else {
                    continuation.resume(throwing: ClientError("H.264 output failed (\(code))"))
                }
            }
            if status != noErr { continuation.resume(throwing: ClientError("H.264 encoding failed (\(status))")) }
        }
    }
}
