import Foundation
import Testing
@testable import SkydiveClient

struct VideoTests {
    @Test func idleDisplaySendsFirstConfirmationAfterInputImmediately() {
        let first = VideoStamp(captured: 1, through: 0, sent: 1)
        #expect(first.shouldSend(after: nil))
        #expect(!VideoStamp(captured: 1, through: 0, sent: 1.01).shouldSend(after: first))
        let fresh = VideoStamp(captured: 1, through: 1, sent: 1.01)
        #expect(fresh.shouldSend(after: first))
        #expect(!VideoStamp(captured: 1, through: 1, sent: 1.02).shouldSend(after: fresh))
        #expect(VideoStamp(captured: 1, through: 1, sent: 1.12).shouldSend(after: fresh))
        #expect(VideoStamp(captured: 1.02, through: 1, sent: 1.03).shouldSend(after: fresh))
        let held = VideoStamp(captured: 1, through: 1, sent: 1.04, held: ["w"])
        #expect(VideoStamp(captured: 1, through: 1, sent: 1.05).shouldSend(after: held))
    }

    @Test func timelineUsesInputStateAtDisplayTime() {
        var history = InputHistory()
        let pressing = InputState(held: ["w"], pending: 1, through: 0, cursor: [11, 100, 50])
        let released = InputState(held: [], pending: 0, through: 1, cursor: [22, 300, 200])
        history.record(pressing, at: 2)
        history.record(released, at: 3)
        #expect(history.state(at: 1) == .empty)
        #expect(history.state(at: 2) == pressing)
        #expect(history.state(at: 2.99) == pressing)
        #expect(history.state(at: 3) == released)
    }

    @Test func evenVideoGridStillTargetsTheEntireDisplay() {
        let display = Display(id: 22, x: -901, y: 0, width: 901, height: 599,
                              shotWidth: 1801, shotHeight: 1199).videoGrid
        #expect(display.shotWidth == 1800)
        #expect(display.shotHeight == 1198)
        let point = display.toGlobal(x: 1799, y: 1197)
        #expect(point.x < 0 && point.x > -1)
        #expect(point.y < 599 && point.y > 598)
        #expect(display.pixel(at: point) == [22, 1799, 1197])
    }

    @Test func videoFixtureEmitsIndependentAnnexBKeyframes() async throws {
        for capture in try Capture.videoFixture() {
            #expect(capture.available)
            let frame = try #require(capture.latestVideo)
            #expect(frame.captured == frame.confirmed)
            let encoder = try VideoEncoder(display: capture.display)
            for time in [1.0, 1.1, 2.2] {
                let encoded = try await encoder.encode(frame.pixels, time: time)
                let unit = try #require(encoded)
                #expect(unit.bytes.starts(with: [0, 0, 0, 1]))
                if time != 1.1 {
                    #expect(unit.key)
                    #expect(unit.bytes[4] & 31 == 7)  // SPS included at each random access point.
                    let next = try #require(unit.bytes.range(of: Data([0, 0, 0, 1]), in: 4..<unit.bytes.count))
                    #expect(unit.bytes[next.upperBound] & 31 == 8)  // PPS.
                }
            }
        }
    }
}
