import CoreGraphics
import Testing
@testable import SkydiveClient

struct DesktopTests {
    @Test func mixedScalesAndNegativeOriginsRoundTrip() {
        let main = Display(id: 7, x: 0, y: 0, width: 1440, height: 900, shotWidth: 2560, shotHeight: 1600)
        let left = Display(id: 2, x: -1280, y: -100, width: 1280, height: 800, shotWidth: 1280, shotHeight: 800)
        #expect(left.pixel(at: .zero) == nil)
        #expect(main.pixel(at: .zero) == [7, 0, 0])
        #expect(left.pixel(at: .init(x: -1, y: 100)) == [2, 1279, 200])
        #expect(main.pixel(at: .init(x: -1, y: 100)) == nil)
        for display in [main, left] {
            for (x,y) in [(0,0), (452,210), (display.shotWidth-1, display.shotHeight-1)] {
                #expect(display.pixel(at: display.toGlobal(x: x, y: y)) == [Int(display.id), x, y])
            }
        }
    }

    @Test func takeoverIgnoresOnlyTaggedInputAndReleases() {
        for type: CGEventType in [.keyDown, .flagsChanged, .mouseMoved, .otherMouseDragged, .rightMouseDown, .scrollWheel] {
            #expect(Takeover.interrupts(type, tag: 0))
            #expect(!Takeover.interrupts(type, tag: eventTag))
        }
        #expect(!Takeover.interrupts(.keyUp, tag: 0))
    }

    @Test func lockClearsSessionUntilExplicitHandshake() {
        var available = true
        var events: [String] = []
        let access = DesktopAccess(available: { available },
            onLock: { events.append("lock") }, onUnlock: { events.append("unlock") })
        #expect(access.check())
        #expect(access.resume()) // A manual pause can end while the desktop is active.
        available = false
        #expect(!access.check())
        #expect(!access.resume())
        access.poll()
        available = true
        access.poll()
        #expect(!access.check())
        #expect(access.resume())
        #expect(access.check())
        #expect(events == ["lock", "unlock"])
    }
}
