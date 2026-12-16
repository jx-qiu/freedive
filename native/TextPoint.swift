import Foundation
import Vision

// Resolve a unique visible substring on the exact JPEG the model saw.
// Only the selected point leaves this process.
let input = FileHandle.standardInput.readDataToEndOfFile()
guard let split = input.firstIndex(of: 10),
      let label = String(data: input[..<split], encoding: .utf8), !label.isEmpty else { exit(1) }
// Vision and the model can disagree on spaces within a compact label.
let pattern = label.split(whereSeparator: \.isWhitespace)
    .map { NSRegularExpression.escapedPattern(for: String($0)) }
    .joined(separator: "\\s*")
let options: String.CompareOptions = [.regularExpression, .caseInsensitive]
let request = VNRecognizeTextRequest()
request.usesLanguageCorrection = false
request.automaticallyDetectsLanguage = true
try VNImageRequestHandler(data: input[(split + 1)...], options: [:]).perform([request])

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
