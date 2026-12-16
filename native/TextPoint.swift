import Foundation
import Vision

// A label asks for one unambiguous hit. An empty query asks for a bounded
// list of visible text centers on the supplied image.
let input = FileHandle.standardInput.readDataToEndOfFile()
guard let split = input.firstIndex(of: 10),
      let label = String(data: input[..<split], encoding: .utf8) else { exit(1) }
let request = VNRecognizeTextRequest()
request.usesLanguageCorrection = false
request.automaticallyDetectsLanguage = true
do {
    try VNImageRequestHandler(data: input[(split + 1)...], options: [:]).perform([request])
} catch { exit(1) }

if label.isEmpty {
    struct Line: Encodable {
        let x, y: Double
        let text: String
    }
    let lines = (request.results ?? []).compactMap { observation -> Line? in
        guard let text = observation.topCandidates(1).first, text.confidence >= 0.5,
              !text.string.isEmpty, text.string.count <= 48 else { return nil }
        let box = observation.boundingBox
        return Line(x: box.midX, y: 1 - box.midY, text: text.string)
    }
    FileHandle.standardOutput.write(try JSONEncoder().encode(Array(lines.prefix(32))))
    exit(0)
}

// Vision and the model can disagree on spaces within a compact label.
let pattern = label.split(whereSeparator: \.isWhitespace)
    .map { NSRegularExpression.escapedPattern(for: String($0)) }
    .joined(separator: "\\s*")
let options: String.CompareOptions = [.regularExpression, .caseInsensitive]

var point: CGPoint?
for observation in request.results ?? [] {
    guard let text = observation.topCandidates(1).first,
          let range = text.string.range(of: pattern, options: options) else { continue }
    guard point == nil, text.string[range.upperBound...].range(of: pattern, options: options) == nil,
          let box = try text.boundingBox(for: range)?.boundingBox else { exit(2) }
    point = CGPoint(x: box.midX, y: 1 - box.midY)
}
guard let point else { exit(3) }
print(point.x, point.y)
