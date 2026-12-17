import CoreGraphics

/// Capture pixels use a local top-left origin. Quartz uses global points, including
/// negative origins for displays arranged above or to the left of the main one.
struct Display: Codable, Equatable {
    let id: UInt32
    let x, y, width, height: Double
    let shotWidth, shotHeight: Int

    static func connected() -> [Display] {
        var count: UInt32 = 0
        CGGetOnlineDisplayList(0, nil, &count)
        var ids = [UInt32](repeating: 0, count: Int(count))
        guard CGGetOnlineDisplayList(count, &ids, &count) == .success else { return [] }
        let main = CGMainDisplayID()
        return ids.prefix(Int(count)).filter { CGDisplayMirrorsDisplay($0) == kCGNullDirectDisplay }
            .sorted { ($0 != main ? 1 : 0, $0) < ($1 != main ? 1 : 0, $1) }
            .compactMap { id in
                let r = CGDisplayBounds(id)
                guard !r.isEmpty else { return nil }
                let mode = CGDisplayCopyDisplayMode(id)
                let scale = min(2560 / max(r.width, r.height), Double(mode?.pixelWidth ?? Int(r.width)) / r.width)
                return Display(id: id, x: r.minX, y: r.minY, width: r.width, height: r.height,
                               shotWidth: Int((r.width * scale).rounded()), shotHeight: Int((r.height * scale).rounded()))
            }
    }

    static func active() -> [Display] {
        connected().filter { CGDisplayIsActive($0.id) != 0 }
    }

    /// 4:2:0 H.264 needs even dimensions. Map Quartz using the actual encoded grid.
    var videoGrid: Display {
        Display(id: id, x: x, y: y, width: width, height: height,
                shotWidth: shotWidth & ~1, shotHeight: shotHeight & ~1)
    }

    func toGlobal(x: Int, y: Int) -> CGPoint {
        CGPoint(x: self.x + (Double(x) + 0.5) * width / Double(shotWidth),
                y: self.y + (Double(y) + 0.5) * height / Double(shotHeight))
    }

    func scaleDelta(dx: Int, dy: Int) -> (Int, Int) {
        (Int((Double(dx) * width / Double(shotWidth)).rounded()),
         Int((Double(dy) * height / Double(shotHeight)).rounded()))
    }

    func pixel(at point: CGPoint) -> [Int]? {
        let dx = point.x - x, dy = point.y - y
        guard dx >= 0, dx < width, dy >= 0, dy < height else { return nil }
        return [Int(id), Int(dx * Double(shotWidth) / width), Int(dy * Double(shotHeight) / height)]
    }
}

let eventTag: Int64 = 0x534b5944495645
