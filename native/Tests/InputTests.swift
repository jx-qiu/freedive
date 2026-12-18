import AppKit
import Testing
@testable import SkydiveClient

@MainActor
struct InputTests {
    // A 2x display arranged above and to the left of the main display.
    private let secondary = Display(id: 17, x: -800, y: -600, width: 800, height: 600,
                                    shotWidth: 1600, shotHeight: 1200)

    private func waitForHeld(_ executor: InputExecutor, _ expected: [String]) async throws {
        let deadline = ContinuousClock.now + .seconds(2)
        while executor.held != expected && ContinuousClock.now < deadline {
            try await Task.sleep(for: .milliseconds(5))
        }
        try #require(executor.held == expected)
    }

    @Test func systemPointerCoordinatesAndTaggedEvents() async throws {
        var posted = [CGEvent]()
        let executor = InputExecutor(live: false) { posted.append($0) }
        try await executor.execute("double 32 20", display: secondary)
        try await executor.execute("click 32 20 right", display: secondary)
        try await executor.execute("scroll 32 20 -40 80", display: secondary)
        #expect(posted.map(\.type) == [.mouseMoved, .leftMouseDown, .leftMouseUp, .leftMouseDown,
            .leftMouseUp, .mouseMoved, .rightMouseDown, .rightMouseUp, .mouseMoved, .scrollWheel])
        #expect(posted.allSatisfy { $0.location == CGPoint(x: -783.75, y: -589.75) })
        #expect(posted.allSatisfy { $0.getIntegerValueField(.eventSourceUserData) == eventTag })
        #expect(posted[3].getIntegerValueField(.mouseEventClickState) == 2)
        #expect(posted[9].getIntegerValueField(.scrollWheelEventDeltaAxis1) == -2)
        #expect(posted[9].getIntegerValueField(.scrollWheelEventDeltaAxis2) == 1)
        #expect(executor.held.isEmpty)
    }

    @Test func relativeDeltasSurviveAnEdgeAndHoldingAButton() async throws {
        var posted = [CGEvent]()
        let executor = InputExecutor(live: false) { posted.append($0) }
        try await executor.execute("hold shift", display: nil)
        try await executor.execute("hold mouse 10 20 middle", display: secondary)
        try await executor.execute("delta 0 48 -100 28", display: secondary)
        #expect(executor.held == ["shift", "mouse3"])
        let drag = try #require(posted.last)
        #expect(drag.type == .otherMouseDragged)
        #expect(drag.getIntegerValueField(.mouseEventDeltaX) == -50)
        #expect(drag.getIntegerValueField(.mouseEventDeltaY) == 14)
        #expect(drag.flags.contains(.maskShift))
        try await executor.execute("release mouse middle", display: nil)
        #expect(posted.last?.type == .otherMouseUp)
        #expect(posted.last?.location == drag.location)
        #expect(executor.held == ["shift"])
        executor.releaseAll()
        #expect(posted.last?.type == .flagsChanged)
        #expect(posted.last?.flags.contains(.maskShift) == false)
        #expect(executor.held.isEmpty)
    }

    @Test func dragEndsAtItsDestination() async throws {
        var posted = [CGEvent]()
        let executor = InputExecutor(live: false) { posted.append($0) }
        try await executor.execute("drag 30 60 1500 1100", display: secondary)
        #expect(posted[1].type == .leftMouseDown)
        #expect(posted.dropFirst(2).dropLast().allSatisfy { $0.type == .leftMouseDragged })
        #expect(posted.last?.type == .leftMouseUp)
        #expect(posted.last?.location == secondary.toGlobal(x: 1500, y: 1100))
        #expect(executor.held.isEmpty)
    }

    @Test func typingPreservesSpacesAndUsesUnicodeOnlyWhenNeeded() async throws {
        var posted = [CGEvent]()
        let executor = InputExecutor(live: false) { posted.append($0) }
        let text = "  /😀 "
        try await executor.execute("type " + text, display: nil)
        #expect(posted.count == text.count * 2)
        let layout = KeyboardLayout.current()
        for (index, character) in text.enumerated() {
            let down = posted[index * 2], up = posted[index * 2 + 1]
            #expect(down.type == .keyDown && up.type == .keyUp)
            #expect(down.getIntegerValueField(.eventSourceUserData) == eventTag)
            if let stroke = layout.printable[String(character)] {
                #expect(down.getIntegerValueField(.keyboardEventKeycode) == Int64(stroke.code))
                #expect(down.flags == stroke.flags)
            } else {
                var units = [UniChar](repeating: 0, count: 20)
                var count = 0
                down.keyboardGetUnicodeString(maxStringLength: 20, actualStringLength: &count, unicodeString: &units)
                #expect(String(utf16CodeUnits: units, count: count) == String(character))
            }
        }
        #expect(executor.held.isEmpty)
    }

    @Test func foregroundShortcutsAndPersistentKeys() async throws {
        var posted = [CGEvent]()
        let executor = InputExecutor(live: false) { posted.append($0) }
        try await executor.execute("press cmd+tab", display: nil)
        #expect(posted.map { $0.getIntegerValueField(.keyboardEventKeycode) } == [55, 48, 48, 55])
        #expect(posted[1].flags.contains(.maskCommand))
        #expect(!posted[3].flags.contains(.maskCommand))
        try await executor.execute("hold ctrl", display: nil)
        try await executor.execute("hold ctrl+shift+w+space 100", display: nil)
        #expect(executor.held == ["ctrl", "shift", "w", "space"])
        try await executor.execute("move 10 20", display: secondary)
        #expect(posted.last?.flags.contains([.maskControl, .maskShift]) == true)
        try await waitForHeld(executor, ["ctrl"])
        await #expect(throws: InputError.keyHeld) { try await executor.execute("type x", display: nil) }
        try await executor.execute("release ctrl", display: nil)
        #expect(executor.held.isEmpty)
    }

    @Test func overlappingChordsKeepTheLatestDeadlineForSharedKeys() async throws {
        var posted = [CGEvent]()
        let executor = InputExecutor(live: false) { posted.append($0) }
        try await executor.execute("hold shift+w 100", display: nil)
        try await executor.execute("hold shift+space 5000", display: nil)
        try await executor.execute("hold shift+right 100", display: nil)
        #expect(executor.held == ["shift", "w", "space", "right"])
        try await waitForHeld(executor, ["shift", "space"])
        #expect(posted.filter { $0.type == .flagsChanged }.count == 1)
        #expect(posted.last?.flags.contains(.maskShift) == true)
        executor.releaseAll()
        #expect(executor.held.isEmpty)
    }

    @Test func timedButtonReleasesAtTheLastDragPoint() async throws {
        var posted = [CGEvent]()
        let executor = InputExecutor(live: false) { posted.append($0) }
        try await executor.execute("hold mouse 50 60 left 100", display: secondary)
        try await executor.execute("move 200 300", display: secondary)
        #expect(executor.held == ["mouse1"])
        try await waitForHeld(executor, [])
        #expect(posted.map(\.type) == [.mouseMoved, .leftMouseDown, .leftMouseDragged, .leftMouseUp])
        #expect(posted.last?.location == secondary.toGlobal(x: 200, y: 300))
    }

    @Test func explicitDownKeepsATimedKeyPressedUntilUp() async throws {
        var posted = [CGEvent]()
        let executor = InputExecutor(live: false) { posted.append($0) }
        try await executor.execute("hold w+space 100", display: nil)
        try await executor.execute("hold w", display: nil)
        try await waitForHeld(executor, ["w"])
        try await executor.execute("release w", display: nil)
        #expect(posted.map(\.type) == [.keyDown, .keyDown, .keyUp, .keyUp])
        #expect(executor.held.isEmpty)
    }

    @Test func earlyReleaseDoesNotLeaveTimersOnNewPresses() async throws {
        var posted = [CGEvent]()
        let executor = InputExecutor(live: false) { posted.append($0) }
        try await executor.execute("hold space 100", display: nil)
        try await executor.execute("hold mouse 10 20 right 100", display: secondary)
        try await executor.execute("release space", display: nil)
        try await executor.execute("release mouse right", display: nil)
        #expect(executor.held.isEmpty)
        #expect(posted.suffix(2).map(\.type) == [.keyUp, .rightMouseUp])
        try await executor.execute("hold space", display: nil)
        try await executor.execute("hold mouse 30 40 right", display: secondary)
        // Wait past both original deadlines using an independent timed key.
        try await executor.execute("hold tab 200", display: nil)
        try await waitForHeld(executor, ["space", "mouse2"])
        #expect(posted.filter { $0.type == .rightMouseUp }.count == 1)
        try await executor.execute("open Example Application", display: nil)
        #expect(executor.held.isEmpty)
    }

    @Test func cancellationReleasesAllInputsDuringGesture() async throws {
        var posted = [CGEvent]()
        let executor = InputExecutor(live: false) { posted.append($0) }
        try await executor.execute("hold space 5000", display: nil)
        let gesture = Task { try await executor.execute("drag 50 60 100 120", display: secondary) }
        try await waitForHeld(executor, ["space", "mouse1"])
        gesture.cancel()
        await #expect(throws: CancellationError.self) { try await gesture.value }
        #expect(executor.held.isEmpty)
        #expect(posted.suffix(2).map(\.type) == [.leftMouseUp, .keyUp])
    }

    @Test func previewNeverLaunchesAnAppOrUsesAnImplicitDisplay() async throws {
        var posted = [CGEvent]()
        let executor = InputExecutor(live: false) { posted.append($0) }
        try await executor.execute("open Example Application", display: nil)
        await #expect(throws: InputError.invalidCommand) { try await executor.execute("wait 100", display: nil) }
        await #expect(throws: InputError.invalidCommand) { try await executor.execute("open /tmp", display: nil) }
        await #expect(throws: InputError.invalidCommand) { try await executor.execute("click 1 2", display: nil) }
        await #expect(throws: InputError.invalidCommand) { try await executor.execute("click 1600 0", display: secondary) }
        await #expect(throws: InputError.invalidCommand) { try await executor.execute("type a\npress enter", display: nil) }
        #expect(posted.isEmpty)
    }
}
