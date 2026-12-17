import AppKit
import CoreGraphics
import Foundation
import Testing
@testable import FreefallClient
@testable import FreefallCore

@Suite struct PointerTests {
    // Record the focus notifications separately from the user's requested input.
    private final class FocusRecorder {
        let focus = BackgroundFocus()
        var owners: FocusOwners? = FocusOwners(front: 7, keyboard: 7)
        var start = 1
        var log = [String]()

        init() {
            focus.owners = { [unowned self] in self.owners }
            focus.identity = { [unowned self] in ProcessIdentity(pid: $0, startSec: self.start, startUsec: 0) }
            focus.notify = { [unowned self] target, subtype in
                self.log.append((subtype == .applicationActivated ? "on " : "off ") + String(target.window))
            }
            focus.select = { [unowned self] in self.log.append("key " + String($0.window)) }
        }
    }

    @Test func backgroundRoutesEveryInteractionThroughTheEventPoster() throws {
        let recorder = FocusRecorder()
        let poster = RecordingPoster()
        let executor = FreefallClient.Executor(mode: .background, poster: poster)
        let pid: pid_t = 900001
        executor.backgroundFocus = recorder.focus
        executor.windowPID = { _ in pid }
        let bounds = CGRect(x: -300, y: -120, width: 300, height: 120)
        let target = WindowTarget(pid: pid, id: 9, bounds: bounds, width: 300, height: 120)
        executor.currentWindows = { [[kCGWindowLayer as String: 0, kCGWindowOwnerPID as String: pid,
                                      kCGWindowNumber as String: target.id, kCGWindowBounds as String: bounds.dictionaryRepresentation]] }
        func check(_ line: String, _ kinds: [OSEvent.Kind], window: Bool = false) throws {
            poster.clear()
            let cmd = try #require(CommandParser.parseInput(line)?.command)
            let result = executor.execute(cmd, mapping: target.mapping, window: window ? target : nil)
            #expect(result.ok && result.via == "pid-events")
            #expect(poster.log.map(\.0.kind) == kinds)
            #expect(poster.log.map(\.0) == result.planned)
        }

        #expect(executor.inputBackend == "pid-events")
        try check("move 50 60", [.mouseMove])
        try check("scroll 50 60 0 80", [.mouseMove, .scroll])
        #expect(recorder.log.isEmpty)
        try check("click 50 60", [.mouseMove, .mouseDown, .mouseUp])
        #expect(poster.log.allSatisfy { $0.1 == .window(pid, 9, origin: bounds.origin) })
        try check("press cmd+a", [.keyDown, .keyDown, .keyUp, .keyUp])
        #expect(poster.log.compactMap(\.0.key) == ["cmd", "a", "a", "cmd"])
        try check("type  😀", [.keyDown, .keyUp, .unicode])
        #expect(poster.log.compactMap(\.0.keyCode) == [49, 49])
        #expect(poster.log.last?.0.text == "😀")
        try check("press enter", [.keyDown, .keyUp])
        try check("press escape", [.keyDown, .keyUp])
        try check("hold shift", [.keyDown])
        try check("hold mouse 50 60 left", [.mouseMove, .mouseDown], window: true)
        try check("move 70 70", [.mouseDrag], window: true)
        #expect(recorder.log == ["on 9", "key 9"])
        executor.releaseAll()
        #expect(executor.held.isEmpty)
        #expect(recorder.log == ["on 9", "key 9", "off 9"])
        try check("click 50 60", [.mouseMove, .mouseDown, .mouseUp], window: true)
        executor.releaseAll()
        #expect(recorder.log.suffix(3) == ["on 9", "key 9", "off 9"])
    }

    @Test func keyboardStaysOnTheClickedWindowWithinOneProcess() throws {
        let recorder = FocusRecorder()
        let poster = RecordingPoster()
        let executor = FreefallClient.Executor(mode: .background, poster: poster)
        let pid: pid_t = 900001
        executor.backgroundFocus = recorder.focus
        executor.windowPID = { _ in pid }
        func window(_ id: CGWindowID, _ x: Int) -> WindowTarget {
            WindowTarget(pid: pid, id: id, bounds: CGRect(x: x, y: 0, width: 200, height: 100),
                         width: 200, height: 100)
        }
        let a = window(9, 0), b = window(10, 250)
        func row(_ w: WindowTarget) -> [String: Any] {
            [kCGWindowLayer as String: 0, kCGWindowOwnerPID as String: w.pid, kCGWindowNumber as String: w.id,
             kCGWindowBounds as String: w.bounds.dictionaryRepresentation]
        }
        executor.currentWindows = { [row(a), row(b)] }
        let click = Command.click(x: 20, y: 20, button: .left, count: 1)
        for target in [a, b] {
            #expect(executor.execute(click, mapping: target.mapping).ok)
        }
        #expect(executor.execute(.type(text: "b"), mapping: nil).ok)
        #expect(recorder.log.last == "key 10")
        #expect(executor.execute(click, mapping: a.mapping, window: a).error == "stale_keyboard_window")
        executor.releaseAll()
        executor.pauseTarget()
        executor.resumeTarget()
        #expect(executor.execute(.press(keys: ["return"]), mapping: nil).ok)
        #expect(recorder.log.last == "key 10")
        poster.clear()
        executor.currentWindows = { [row(a)] }
        #expect(executor.execute(.type(text: "missing"), mapping: nil).error == "stale_keyboard_window")
        executor.currentWindows = { [row(a), row(b)] }
        recorder.start += 1
        #expect(!executor.execute(.type(text: "reused"), mapping: nil).ok)
        #expect(poster.log.isEmpty)
    }

    @Test func failedDeactivationCanBeRetriedBeforeChangingTargets() throws {
        let recorder = FocusRecorder()
        let focus = recorder.focus
        let a = SyntheticFocus(pid: 900001, window: 9)
        let b = SyntheticFocus(pid: 900002, window: 10)
        try focus.prepare(a, holding: false, cancel: nil)
        let owners = recorder.owners
        recorder.owners = nil
        focus.end()
        #expect(recorder.log == ["on 9", "key 9"])
        recorder.owners = owners
        focus.end()
        focus.end()
        #expect(recorder.log == ["on 9", "key 9", "off 9"])

        try focus.prepare(a, holding: false, cancel: nil)
        let notify = focus.notify
        focus.notify = { _, _ in throw FocusError.activation }
        focus.end()
        #expect(throws: FocusError.activation) { try focus.prepare(b, holding: false, cancel: nil) }
        focus.notify = notify
        try focus.prepare(b, holding: false, cancel: nil)
        #expect(recorder.log.suffix(3) == ["off 9", "on 10", "key 10"])
    }

    @Test func backgroundFocusTracksWindowChangesAndRealTakeover() throws {
        let recorder = FocusRecorder()
        let a = SyntheticFocus(pid: 900001, window: 9)
        let b = SyntheticFocus(pid: a.pid, window: 10)
        let real = SyntheticFocus(pid: 7, window: 15)
        let focus = recorder.focus
        try focus.prepare(real, holding: false, cancel: nil)
        #expect(recorder.log.isEmpty)
        try focus.prepare(a, holding: false, cancel: nil)
        try focus.prepare(a, holding: true, cancel: nil)
        #expect(throws: FocusError.changed) { try focus.prepare(b, holding: true, cancel: nil) }
        try focus.prepare(b, holding: false, cancel: nil)
        #expect(recorder.log == ["on 9", "key 9", "off 9", "on 10", "key 10"])
        recorder.owners = FocusOwners(front: 7, keyboard: b.pid)
        focus.end()
        #expect(recorder.log.last == "key 10")
        recorder.owners = FocusOwners(front: 7, keyboard: 7)
        try focus.prepare(a, holding: false, cancel: nil)
        focus.userActivated(a.pid)
        focus.end()
        #expect(recorder.log.last == "key 9")
        try focus.prepare(b, holding: false, cancel: nil)
        recorder.start += 1
        #expect(throws: FocusError.changed) { try focus.prepare(b, holding: false, cancel: nil) }
        #expect(recorder.log.last == "key 10")
    }

    @Test func cancelledOrFailedFocusNeverDispatchesTheRequestedClick() throws {
        let recorder = FocusRecorder()
        let poster = RecordingPoster()
        let executor = FreefallClient.Executor(mode: .background, poster: poster)
        executor.backgroundFocus = recorder.focus
        let bounds = CGRect(x: 0, y: 0, width: 240, height: 180)
        let pid: pid_t = 900001
        let grid = WindowTarget(pid: pid, id: 12, bounds: bounds, width: 240, height: 180)
        executor.windowPID = { _ in pid }
        executor.currentWindows = { [[kCGWindowLayer as String: 0, kCGWindowOwnerPID as String: pid,
                                      kCGWindowNumber as String: grid.id, kCGWindowBounds as String: bounds.dictionaryRepresentation]] }
        let click = Command.click(x: 60, y: 90, button: .left, count: 1)
        let cancel = DispatchSemaphore(value: 0)
        recorder.focus.select = { _ in cancel.signal() }
        #expect(!executor.execute(click, mapping: grid.mapping, window: nil, cancel: cancel).ok)
        recorder.focus.select = { _ in throw FocusError.selection }
        #expect(executor.execute(click, mapping: grid.mapping).error == "window_selection_failed")
        recorder.owners = nil
        #expect(executor.execute(click, mapping: grid.mapping).error == "focus_owner_unavailable")
        #expect(recorder.log == ["on 12", "off 12", "on 12", "off 12"])
        #expect(poster.log.isEmpty && executor.targetPID(at: nil) == nil)
    }

    @Test func typingUsesExactLayoutCodesAndFallsBackInPlace() throws {
        // A layout with a non-ANSI letter, shifted punctuation and an Option symbol.
        let layout = KeyboardLayout.buildTable { code, modifiers in
            switch (code, modifiers) {
            case (12, 0): return "a"
            case (12, 2): return "A"
            case (26, 2): return "/"
            case (30, 8): return "]"
            case (49, 0): return " "
            default: return nil
            }
        }
        var held = HeldState()
        let events = try EventPlanner.plan(.type(text: "aA/世😀] "), mapping: nil, held: &held, typingLayout: layout)
        let down = events.filter { $0.kind == .keyDown }
        #expect(down.compactMap(\.key) == ["a", "A", "/", "]", " "])
        #expect(down.compactMap(\.keyCode) == [12, 12, 26, 30, 49])
        let shift = Keys.flags(for: ["shift"])
        #expect(down.map(\.flags) == [0, shift, shift, Keys.flags(for: ["option"]), 0])
        var expected = down.flatMap { stroke -> [OSEvent] in
            var up = stroke
            up.kind = .keyUp
            return [stroke, up]
        }
        expected.insert(contentsOf: [OSEvent(.unicode, text: "世"), OSEvent(.unicode, text: "😀")], at: 6)
        #expect(events == expected)
        #expect(held.isEmpty)
    }

    @Test func literalTextArrivesUnchanged() {
        for text in ["  a  ", "#1", "‘text’", ":hi", "`code`", "\"quoted\"", "a\\nb", "你好"] {
            #expect(CommandParser.parseInput("type " + text)?.command == .type(text: text))
        }
        #expect(CommandParser.parseInput("open Example App")?.command == .open(target: "Example App"))
        #expect(CommandParser.parseInput("type a\npress enter") == nil)
        #expect(CommandParser.parseInput("press enter")?.command == .press(keys: ["return"]))
    }

    @Test func windowSlotReturnsLatestFrameWithoutWaitingForRedraw() {
        let frames = WindowSamples()
        func push(_ time: Double) {
            frames.publish(WindowSample(jpeg: Data([1]), captured: time, source: "stream"))
        }
        var received = [Double]()
        func read(_ now: Double) {
            frames.read(now: now) { received.append($0?.captured ?? -1) }
        }
        push(1.0)
        push(0.99)
        read(1.01)
        read(1.02)
        #expect(received == [1.0, 1.0])
        read(1.12)  // stale source
        push(1.11)
        #expect(received == [1.0, 1.0, 1.11])
        read(1.30)
        frames.expire()
        #expect(received.last == -1)
    }

    @Test func applicationNamesNeverResolveToFolderAliases() {
        let executor = FreefallClient.Executor(mode: .dryRun, poster: RecordingPoster())
        for name in ["Home", "Music"] {
            let path = "/System/Applications/\(name).app"
            if FileManager.default.fileExists(atPath: path) {
                #expect(executor.resolveOpen(name) == .app(path: path))
            }
        }
        if case .folder = executor.resolveOpen("Downloads") {
            Issue.record("The open action only accepts application names")
        }
    }

    @Test func windowEventsCarryBothGlobalAndLocalCoordinates() throws {
        let poster = CGEventPoster()
        let point = CGPoint(x: -602, y: -91)
        let event = try #require(CGEvent(mouseEventSource: nil, mouseType: .leftMouseDown,
                                         mouseCursorPosition: point, mouseButton: .left))
        poster.route(event, to: .window(900001, 81, origin: CGPoint(x: -720, y: -200)), at: point)
        #expect(event.location == point)
        for field: UInt32 in [51, 91, 92] {
            #expect(event.getIntegerValueField(CGEventField(rawValue: field)!) == 81)
        }
        if CGEventPoster.setWindowLocation != nil,
           let symbol = dlsym(UnsafeMutableRawPointer(bitPattern: -2), "CGEventGetWindowLocation") {
            typealias GetLocation = @convention(c) (CGEvent) -> CGPoint
            let location = unsafeBitCast(symbol, to: GetLocation.self)
            #expect(location(event) == CGPoint(x: 118, y: 109))
        }
    }

    @Test func controllerDoesNotReceiveInputOrBecomeKeyboardTarget() {
        let poster = RecordingPoster()
        let executor = FreefallClient.Executor(mode: .background, poster: poster)
        executor.controller = ControlHost(pid: 900001, url: URL(fileURLWithPath: "/Applications/Console.app"))
        executor.windowPID = { _ in 900001 }
        let display = DisplayGeometry(id: 1, x: 0, y: 0, widthPt: 300, heightPt: 100, scale: 2)
        let mapping = Mapping(shotW: 600, shotH: 200, display: display)
        let click = executor.execute(.click(x: 120, y: 80, button: .left, count: 1), mapping: mapping)
        #expect(click.error == "instruction_window")
        #expect(executor.targetPID(at: nil) == nil)
        #expect(!executor.execute(.type(text: "test"), mapping: mapping).ok)
        #expect(!executor.execute(.press(keys: ["enter"]), mapping: mapping).ok)
        #expect(poster.log.isEmpty)
    }

    @Test func keyboardFollowsClicksAndOpensOnly() {
        let poster = RecordingPoster()
        let executor = FreefallClient.Executor(mode: .background, poster: poster)
        let a: pid_t = 900001, b: pid_t = 900002
        let display = DisplayGeometry(id: 1, x: 0, y: 0, widthPt: 300, heightPt: 100, scale: 2)
        let mapping = Mapping(shotW: 600, shotH: 200, display: display)
        executor.windowPID = { p in p.x < 100 ? a : (p.x < 200 ? b : nil) }

        // Every event, including key releases, must stay on the expected process.
        func send(_ command: Command, to pid: pid_t?) {
            poster.clear()
            let result = executor.execute(command, mapping: mapping)
            if let pid {
                #expect(result.ok)
                #expect(!poster.log.isEmpty)
                #expect(poster.log.allSatisfy { $0.1 == .process(pid) })
            } else {
                #expect(!result.ok)
                #expect(poster.log.isEmpty)
            }
        }

        let key = Command.press(keys: ["cmd", "l"])
        send(key, to: nil)
        send(.click(x: 120, y: 80, button: .left, count: 1), to: a)
        send(.move(x: 300, y: 80), to: b)
        #expect(executor.targetPID(at: nil) == a)
        send(key, to: a)
        send(.scroll(x: 300, y: 80, dx: 0, dy: 120), to: b)
        #expect(executor.targetPID(at: nil) == a)
        send(.type(text: "query"), to: a)
        send(.click(x: 300, y: 80, button: .left, count: 1), to: b)
        send(key, to: b)
        send(.click(x: 540, y: 80, button: .left, count: 1), to: nil)
        #expect(executor.targetPID(at: nil) == nil)
        send(key, to: nil)

        executor.resolveOpen = { .app(path: "/Applications/\($0).app") }
        var activations: [Bool] = []
        executor.performOpen = { target, activate in
            activations.append(activate)
            switch target {
            case .app(path: "/Applications/A.app"), .link: return .success(a)
            case .app(path: "/Applications/B.app"): return .success(b)
            default: return .failure(.failed)
            }
        }
        for (name, pid) in [("A", a), ("B", b), ("https://example.org", a)] {
            poster.clear()
            #expect(executor.execute(.open(target: name), mapping: nil).ok)
            #expect(executor.targetPID(at: nil) == pid)
            #expect(poster.log.isEmpty)
            send(key, to: pid)
        }
        poster.clear()
        #expect(executor.execute(.open(target: "Missing"), mapping: nil).error == "open_failed")
        #expect(executor.targetPID(at: nil) == nil)
        #expect(poster.log.isEmpty)
        #expect(activations == [false, false, false, false])
        send(key, to: nil)

        // A focus switch during inference must invalidate the observed window.
        send(.click(x: 120, y: 80, button: .left, count: 1), to: a)
        executor.observedWindow = AXNode.application(pid: b)
        send(.type(text: "stale input"), to: nil)
        send(key, to: nil)
        send(.click(x: 300, y: 80, button: .left, count: 1), to: b)
        send(key, to: b)
    }

    @Test func targetSnapshotPrefersFocusedWindowOverStackingOrder() {
        let first = CGRect(x: 20, y: 10, width: 400, height: 300)
        let second = first.offsetBy(dx: -640, dy: 0)
        func window(_ id: CGWindowID, _ pid: pid_t, _ rect: CGRect) -> [String: Any] {
            [kCGWindowLayer as String: 0, kCGWindowOwnerPID as String: pid, kCGWindowNumber as String: id,
             kCGWindowBounds as String: rect.dictionaryRepresentation]
        }
        let windows = [window(1, 9, second), window(2, 8, first), window(3, 8, second)]
        #expect(DesktopObservation.windowID(windows, pid: 8, focus: nil) == 2)
        #expect(DesktopObservation.windowID(windows, pid: 8, focus: second) == 3)
        #expect(DesktopObservation.windowID(windows, pid: 8, focus: second.offsetBy(dx: 1, dy: 0)) == 3)
        #expect(DesktopObservation.windowID(windows, pid: 8, focus: first.offsetBy(dx: 70, dy: 0)) == nil)
        let target = WindowTarget(pid: 8, id: 3, bounds: second, width: 800, height: 600)
        #expect(target.matches(windows, focus: second))
        #expect(!target.matches(windows, focus: first))
        #expect(!target.matches(windows, focus: nil))
        #expect(target.matches(windows, focus: first, pinned: 3))
        #expect(!target.matches(windows, focus: second, pinned: 2))
        #expect(DesktopObservation.windowID(windows, pid: 8, focus: first, pinned: 4) == nil)
        #expect(!target.matches([window(4, 8, second)], focus: second))
        #expect(!target.matches([window(3, 8, second.offsetBy(dx: 1, dy: 0))], focus: second))
    }

    @Test func windowPointerUsesTheCapturedGridAndNeverTargetsACoveringApp() throws {
        let poster = RecordingPoster()
        let executor = FreefallClient.Executor(mode: .background, poster: poster)
        let pid: pid_t = 900001, other: pid_t = 900002
        let bounds = CGRect(x: -450, y: -900, width: 600, height: 400)
        let target = WindowTarget(pid: pid, id: 81, bounds: bounds, width: 1200, height: 800)
        func window(_ number: CGWindowID, _ owner: pid_t) -> [String: Any] {
            [kCGWindowLayer as String: 0, kCGWindowOwnerPID as String: owner, kCGWindowNumber as String: number,
             kCGWindowBounds as String: bounds.dictionaryRepresentation]
        }
        executor.currentWindows = { [window(15, other), window(81, pid)] }
        executor.windowPID = { _ in other }
        executor.resolveOpen = { _ in .app(path: "/tmp/Test.app") }
        executor.performOpen = { _, _ in .success(pid) }
        #expect(executor.execute(.open(target: "Test"), mapping: nil).ok)

        for action in ["move 100 300", "click 100 300", "double 100 300", "scroll 100 300 0 90",
                       "click 100 300 right", "drag 100 300 800 700", "delta 100 300 -20 40",
                       "hold mouse 100 300 left 1", "hold mouse 100 300 right 5000"] {
            let cmd = try #require(target.parse("window 81 " + action)?.command)
            let result = executor.execute(cmd, mapping: target.mapping, window: target)
            #expect(result.ok)
            // Pixel centers in the 2× image are rounded to tenths of a point.
            #expect(result.cursor == CGPoint(x: -399.8, y: -749.8))
            #expect(!poster.log.isEmpty)
            #expect(poster.log.allSatisfy { $0.1 == .window(pid, 81, origin: bounds.origin) })
            let events = poster.log.map(\.0)
            switch cmd {
            case .drag:
                #expect(events.contains { $0.kind == .mouseDrag })
                #expect(events.last?.kind == .mouseUp)
                #expect(events.last?.x == -49.8 && events.last?.y == -549.8)
            case .delta:
                #expect(events.count == 1 && events.first?.kind == .mouseMove)
                #expect(events.first?.dx == -10 && events.first?.dy == 20)
            case .holdAt(_, _, let button, let ms):
                #expect(events.map(\.kind) == [.mouseMove, .mouseDown, .sleep, .mouseUp])
                #expect(events[1].button == button && events[2].ms == ms && events[3].button == button)
            case .click(_, _, let button, _):
                #expect(events[1].button == button && events.last?.button == button)
            default: break
            }
            #expect(executor.held.isEmpty)
            #expect(executor.targetPID(at: nil) == pid)
            poster.clear()
        }
        for line in ["window 82 click 0 0", "window 81 click 1200 0", "window 81 move 0 800",
                     "window 81 press enter", "window 81 drag 0 0 1200 2", "window 81 click #2",
                     "window 81 hold mouse 0 0 left 5001", "window 81 hold mouse 1 1 right 0",
                     "window 81 hold mouse -1 0 left 100", "window 81 hold a 10", "window 81 delta 0 0 4097 1"] {
            #expect(target.parse(line) == nil)
        }
        let click = try #require(target.parse("window 81 click 1 2")?.command)
        executor.currentWindows = { [window(81, other)] }
        #expect(executor.execute(click, mapping: target.mapping, window: target).error == "stale_keyboard_window")
        executor.currentWindows = { [window(81, pid)] }
        executor.observedWindow = AXNode.application(pid: other)
        #expect(executor.execute(click, mapping: target.mapping, window: target).error == "stale_keyboard_window")
        #expect(poster.log.isEmpty)
    }

    @Test func keyboardHoldsOverlapAndReleaseInReverse() throws {
        let poster = RecordingPoster()
        let executor = FreefallClient.Executor(mode: .background, poster: poster)
        executor.resolveOpen = { _ in .app(path: "/tmp/Test.app") }
        executor.performOpen = { _, _ in .success(900001) }
        #expect(executor.execute(.open(target: "Test"), mapping: nil).ok)
        let chord = try #require(CommandParser.parse("hold shift+w+space 420")?.command)
        #expect(executor.execute(chord, mapping: nil).ok)
        let events = poster.log.map(\.0)
        #expect(events.map(\.kind) == [.keyDown, .keyDown, .keyDown, .sleep, .keyUp, .keyUp, .keyUp])
        #expect(events.compactMap(\.key) == ["shift", "w", "space", "space", "w", "shift"])
        #expect(events[3].ms == 420 && events[4].flags == Keys.flags(for: ["shift"]))
        #expect(events.last?.flags == 0 && executor.held.isEmpty)
        for line in ["press 1", "press cmd+shift+7", "press ctrl+option+left", "press w", "hold a+d 5000"] {
            let cmd = try #require(CommandParser.parse(line)?.command)
            #expect(executor.execute(cmd, mapping: nil).ok)
            #expect(executor.held.isEmpty)
        }
        #expect(poster.log.allSatisfy { $0.1 == .process(900001) })
        for line in ["hold w 0", "hold shift+space 5001", "hold x -1", "hold w+w 20", "hold unknown 20"] {
            #expect(CommandParser.parse(line)?.command == nil)
        }
    }

    @Test func persistentInputsSurviveMovesTapsAndIndependentReleases() throws {
        let poster = RecordingPoster()
        let executor = FreefallClient.Executor(mode: .background, poster: poster)
        executor.windowPID = { _ in 900001 }
        let display = DisplayGeometry(id: 1, x: 0, y: 0, widthPt: 300, heightPt: 100, scale: 1)
        let mapping = Mapping(shotW: 300, shotH: 100, display: display)
        func send(_ line: String) throws {
            let cmd = try #require(CommandParser.parseInput(line)?.command)
            #expect(executor.execute(cmd, mapping: mapping).ok)
        }
        try send("click 20 20")
        try send("hold shift")
        try send("hold w")
        try send("hold mouse 20 20 left")
        #expect(executor.held.keys == ["shift", "w"])
        #expect(executor.held.button == .left)
        poster.clear()
        try send("move 23 24")
        try send("delta 30 24 7 0")
        try send("release mouse right")
        #expect(executor.held.button == .left)
        try send("press shift+a")
        #expect(executor.held.keys == ["shift", "w"])
        try send("release mouse left")
        #expect(executor.held.button == nil)
        #expect(poster.log.map(\.0.kind) == [.mouseDrag, .mouseDrag, .keyDown, .keyUp, .mouseUp])
        #expect(poster.log.allSatisfy { $0.0.flags == Keys.flags(for: ["shift"]) })
        #expect(poster.log[1].0.dx == 7)
        try send("release w")
        try send("release shift")
        #expect(executor.held.isEmpty)
        #expect(poster.log.allSatisfy { $0.1 == .process(900001) })

        try send("hold cmd")
        #expect(!executor.execute(.hold(key: "q"), mapping: mapping).ok)
        poster.clear()
        #expect(executor.execute(.type(text: "q"), mapping: mapping).error == "release_keys_first")
        #expect(poster.log.isEmpty && executor.held.keys == ["cmd"])
        try send("hold mouse 30 24 middle")
        poster.clear()
        executor.releaseAll()
        #expect(executor.held.isEmpty && executor.pressedAt == nil)
        #expect(poster.log.map(\.0.kind) == [.mouseDrag, .mouseUp, .keyUp])
        #expect(poster.log.last?.0.key == "cmd")
    }

    @Test func cancelledGesturesReleaseAtTheOriginalDestination() throws {
        final class StopPoster: EventPoster {
            var log: [(OSEvent, PostTarget)] = []
            let cancel = DispatchSemaphore(value: 0)
            func post(_ event: OSEvent, to target: PostTarget) throws {
                log.append((event, target))
                if event.kind == .mouseDown || (event.kind == .keyDown && (event.key == "w" || event.key == " ")) {
                    cancel.signal()
                }
            }
        }
        let poster = StopPoster()
        let executor = FreefallClient.Executor(mode: .background, poster: poster)
        let bounds = CGRect(x: -350, y: -70, width: 300, height: 200)
        let target = WindowTarget(pid: 900001, id: 31, bounds: bounds, width: 300, height: 200)
        executor.currentWindows = { [[kCGWindowLayer as String: 0, kCGWindowOwnerPID as String: target.pid,
                                     kCGWindowNumber as String: target.id, kCGWindowBounds as String: bounds.dictionaryRepresentation]] }
        executor.resolveOpen = { _ in .app(path: "/tmp/Test.app") }
        executor.performOpen = { _, _ in .success(target.pid) }
        for line in ["hold shift+w 5000", "hold mouse 12 13 right 5000", "drag 20 20 90 90", "type  rest"] {
            #expect(executor.execute(.open(target: "Test"), mapping: nil).ok)
            poster.log.removeAll()
            let cmd = try #require(CommandParser.parseInput(line)?.command)
            let window = cmd.point == nil ? nil : target
            let start = DispatchTime.now()
            let result = executor.execute(cmd, mapping: target.mapping, window: window, cancel: poster.cancel)
            #expect(!result.ok)
            #expect(DispatchTime.now() < start + 1)
            #expect(executor.held.isEmpty && executor.pressedAt == nil)
            if window != nil {
                #expect(poster.log.allSatisfy { $0.1 == .window(target.pid, target.id, origin: target.bounds.origin) })
                #expect(poster.log.last?.0.kind == .mouseUp)
                #expect(poster.log.last?.0.button == poster.log.first(where: { $0.0.kind == .mouseDown })?.0.button)
            } else if case .type = cmd {
                #expect(poster.log.map(\.0.kind) == [.keyDown, .keyUp])
                #expect(poster.log.allSatisfy { $0.0.key == " " && $0.1 == .process(target.pid) })
            } else {
                #expect(poster.log.allSatisfy { $0.1 == .process(target.pid) })
                #expect(poster.log.map(\.0.kind) == [.keyDown, .keyDown, .keyUp, .keyUp])
                #expect(poster.log.compactMap(\.0.key) == ["shift", "w", "w", "shift"])
            }
        }
    }

    @Test func targetVisibilityDoesNotRequireAnAppInventory() throws {
        let display = CGRect(x: 0, y: 0, width: 300, height: 100)
        let editor: pid_t = 900001, browser: pid_t = 900002
        func window(_ pid: pid_t, _ name: String, _ rect: CGRect, alpha: CGFloat = 1) -> [String: Any] {
            [kCGWindowLayer as String: 0, kCGWindowOwnerPID as String: pid,
             kCGWindowOwnerName as String: name, kCGWindowName as String: "Private title",
             kCGWindowBounds as String: rect.dictionaryRepresentation, kCGWindowAlpha as String: alpha]
        }
        func observe(_ windows: [[String: Any]]?, hidden: Bool = false) -> DesktopObservation {
            DesktopObservation(display: display, windows: windows, frontmost: "Browser",
                               keyboard: (editor, "Editor", hidden))
        }
        let behind = window(editor, "Editor", display)
        let (left, right) = display.divided(atDistance: 150, from: .minXEdge)
        let front = window(browser, "Browser", left)
        let covered = observe([front, window(browser, "Browser", right), behind])
        #expect(covered.keyboard_target == "Editor")
        #expect(covered.frontmost_app == "Browser")
        #expect(covered.target_visibility == "covered")
        let partial = observe([window(ProcessInfo.processInfo.processIdentifier, "Overlay", display),
                               window(browser, "Browser", display, alpha: 0), front, behind])
        #expect(partial.target_visibility == "visible")
        #expect(observe([window(browser, "Browser", display, alpha: 0.7), behind]).target_visibility == "visible")
        let offscreen = window(editor, "Editor", display.offsetBy(dx: 300, dy: 0))
        #expect(observe([offscreen]).target_visibility == "on another display")
        #expect(observe([offscreen, behind]).target_visibility == "visible")
        let split = DesktopObservation(display: display, windows: [offscreen, behind], frontmost: "Browser",
                                       keyboard: (editor, "Editor", false), focus: display.offsetBy(dx: 300, dy: 0))
        #expect(split.target_visibility == "on another display")
        #expect(observe([front, window(browser, "Browser", right), behind, offscreen]).target_visibility == "covered")
        #expect(observe([]).target_visibility == "no window on display")
        #expect(observe([], hidden: true).target_visibility == "hidden")
        #expect(observe(nil).target_visibility == "unknown")
        let unset = DesktopObservation(display: display, windows: [front], frontmost: "Browser", keyboard: nil)
        #expect(unset.keyboard_target == nil)
        #expect(unset.target_visibility == nil)
        let data = try JSONEncoder().encode(covered)
        let fields = try #require(JSONSerialization.jsonObject(with: data) as? [String: Any])
        #expect(Set(fields.keys) == ["keyboard_target", "frontmost_app", "target_visibility", "held", "pending"])
        #expect(!String(decoding: data, as: UTF8.self).contains("Private title"))
    }

    @Test func unlockRestoresOnlyALiveKeyboardTarget() {
        let executor = FreefallClient.Executor(mode: .background, poster: RecordingPoster())
        executor.resolveOpen = { .app(path: "/Applications/\($0).app") }
        let live = ProcessInfo.processInfo.processIdentifier
        for pid in [live, 900001] {
            executor.performOpen = { _, _ in .success(pid) }
            #expect(executor.execute(.open(target: "A"), mapping: nil).ok)
            #expect(executor.targetPID(at: nil) == pid)
            executor.pauseTarget()
            #expect(executor.targetPID(at: nil) == nil)
            executor.resumeTarget()
            #expect(executor.targetPID(at: nil) == (pid == live ? live : nil))
        }
    }

    @MainActor @Test func desktopRequiresAnUnlockedConsoleLogin() {
        var info: [String: Any] = ["kCGSSessionOnConsoleKey": true, "kCGSessionLoginDoneKey": true]
        #expect(!DesktopAccess.usable(nil))
        #expect(DesktopAccess.usable(info))
        for key in info.keys {
            var partial = info
            partial[key] = false
            #expect(!DesktopAccess.usable(partial))
            partial[key] = nil
            #expect(!DesktopAccess.usable(partial))
        }
        info["CGSSessionScreenIsLocked"] = true
        #expect(!DesktopAccess.usable(info))
        info["CGSSessionScreenIsLocked"] = false
        #expect(DesktopAccess.usable(info))
    }

    @MainActor @Test func lockedAtStartupWaitsForAnExplicitResume() {
        var available = false
        var events = [String]()
        let access = DesktopAccess(available: { available }, onLock: { events.append("lock") },
                                   onUnlock: { events.append("unlock") })
        #expect(!access.check())
        access.poll()
        #expect(!access.check())
        #expect(!access.resume())
        #expect(events == ["lock"])

        available = true
        #expect(!access.check())
        #expect(!access.resume())
        access.poll()
        access.poll()
        #expect(events == ["lock", "unlock"])
        #expect(!access.check())
        #expect(access.resume())
        #expect(access.check())
    }

    @MainActor @Test func relockingBeforeResumeInvalidatesTheUnlock() {
        var available = true
        var events = [String]()
        let access = DesktopAccess(available: { available }, onLock: { events.append("lock") },
                                   onUnlock: { events.append("unlock") })
        #expect(access.check())
        available = false
        #expect(!access.check())
        available = true
        access.poll()
        available = false
        #expect(!access.resume())
        #expect(!access.check())
        #expect(events == ["lock", "unlock", "lock"])
        available = true
        access.poll()
        #expect(access.resume())
        #expect(access.check())
        #expect(events == ["lock", "unlock", "lock", "unlock"])
    }

    @MainActor private func drain(_ session: ClientSession) async throws {
        for _ in 0..<200 {
            if !session.busy { return }
            try await Task.sleep(nanoseconds: 5_000_000)
        }
        Issue.record("Input queue did not drain")
    }

    @MainActor @Test func waitsCountFromThePreviousCommandAndPreserveHeldInput() async throws {
        var config = SessionConfig()
        config.mode = .dryRun
        config.captureEnabled = false
        let session = ClientSession(config: config)
        var finished = [String]()
        var previous = DispatchTime.now()
        session.events.commandDone = { [unowned session] cmd, result in
            let now = DispatchTime.now()
            #expect(result.ok)
            if cmd.line == "wait 40" {
                #expect(now >= previous + .milliseconds(40))
                #expect(result.planned.isEmpty && result.cursor == nil)
                #expect(session.simulation.held.keys == ["w"])
            }
            previous = now
            finished.append(cmd.line)
        }
        let lines = ["hold w", "wait 40", "wait 40", "release w"]
        for (id, line) in lines.enumerated() {
            session.handle(Envelope(type: EventType.commands, ts: 1, data: [
                "cmds": [["cmd_id": .string(String(id)), "line": .string(line), "mode": "dry-run"]]
            ]))
        }
        try await drain(session)
        #expect(finished == lines)
        #expect(session.simulation.held.isEmpty)
    }

    @MainActor @Test func failedInputPreservesQueuedCommandsAndAcceptsMoreBeforeObservation() async throws {
        var config = SessionConfig()
        config.mode = .dryRun
        config.captureEnabled = false
        let session = ClientSession(config: config)
        var state: JSONValue?
        session.connection.sentTap = { env in
            if env.type == "desktop.observation" { state = env.data }
        }
        func submit(_ line: String) {
            session.handle(Envelope(type: EventType.commands, ts: 1, data: [
                "cmds": [["cmd_id": .string(UUID().uuidString), "line": .string(line), "mode": "dry-run"]]
            ]))
        }
        #expect(session.simulation.execute(.hold(key: "control"), mapping: nil).ok)
        submit("wait 5000")
        submit("press a")
        session.handle(Envelope(type: "desktop.observe", ts: 2))
        #expect(state?["held"] == .array([.string("ctrl")]))
        #expect(state?["pending"] == .number(2))
        session.halt(nack: nil)
        #expect(session.queue.isEmpty && session.inFlight == nil && session.simulation.held.isEmpty)

        #expect(session.simulation.execute(.hold(key: "w"), mapping: nil).ok)
        var finished = [String]()
        session.events.commandDone = { cmd, result in
            finished.append("\(cmd.line) \(result.ok ? "ok" : result.error ?? "failed")")
        }
        submit("press w")
        submit("press b")
        try await drain(session)
        #expect(finished == ["press w key_already_down", "press b ok"])
        #expect(session.simulation.held.keys == ["w"])
        submit("release w")
        try await drain(session)
        #expect(finished.last == "release w ok")
        #expect(session.simulation.held.isEmpty)

        submit("wait 1000")
        #expect(session.inFlight != nil)
        for _ in 0..<13 { submit("press d") }
        #expect(session.stopped && session.queue.isEmpty && session.inFlight == nil)
    }

    @MainActor @Test func taskReportsLeaveOnlyADismissibleCard() throws {
        for (state, heading) in [("paused", "Paused · Your help is needed"), ("done", "Finished")] {
            var config = SessionConfig()
            config.mode = .dryRun
            config.captureEnabled = false
            let overlay = OverlayController()
            let session = ClientSession(config: config, overlay: overlay)
            session.events.task = { [weak session] task in session?.showReport(task) {} }
            var acknowledged = false
            session.connection.sentTap = { event in
                if event.type == "desktop.reported" {
                    acknowledged = session.stopped && session.simulation.held.isEmpty
                }
            }
            #expect(session.simulation.execute(.hold(key: "w"), mapping: nil).ok)
            let message = "Résumé 已保存"
            session.handle(Envelope(type: EventType.taskUpdated, ts: 1, data: [
                "task_id": "job", "state": .string(state), "title": .string(message)
            ]))
            #expect(acknowledged && !overlay.model.visible)
            let store = overlay.drawing.store
            let card = try #require(store.items.first)
            #expect(card.spec.shape == .answer && card.keep)
            #expect(card.spec.text == "# \(heading)\n\(message)")
            store.dismiss(id: card.id)
            #expect(store.items.isEmpty)
            session.connection.sentTap = nil
        }
    }

    @MainActor @Test func commandResultsKeepLocalMetadataInTheClient() {
        let session = ClientSession(config: SessionConfig())
        let command = WireCommand(cmdID: "c1", line: "click 20 30", frameSeq: 1, mode: "background")
        let outcome = ExecOutcome(ok: true, via: "pid-events", postedAt: 2, observed: ["title": "Private"])
        let result = session.commandResult(command, outcome)
        #expect(result.ok && result.cmd_id == "c1" && result.at == 2)
        #expect(result.observed == nil)
    }

    @MainActor @Test func overlayStaysAtItsOwnTarget() {
        let model = BuddyModel()
        model.followPointer = false
        let target = CGPoint(x: 240, y: 80)
        model.fly(to: target)
        let now = BuddyModel.now
        model.advance(pointer: .zero, now: now + 2)
        #expect(model.pose.tip == target)
        model.advance(pointer: CGPoint(x: 850, y: 450), now: now + 3)
        #expect(model.pose.tip == target)
    }

    @MainActor @Test func backgroundIgnoresUserActivityExceptDoubleEscape() {
        var config = SessionConfig()
        config.mode = .background
        config.interruptOnUserInput = false
        let session = ClientSession(config: config)
        session.handle(Envelope(type: EventType.labelUpdated, ts: 0, data: ["label": "Working"]))
        let tap = UserInputTap(clock: session.clock)
        tap.agentBusy = { session.acceptsTakeover }
        tap.onDecision = { decision, _ in session.userInput(decision) }
        for i in 0..<8 {
            let move = ObservedInput(kind: .mouseMove, time: Double(i) * 0.02,
                                     x: Double(i) * 50, y: 100)
            #expect(tap.handle(move) == .ignore)
        }
        #expect(tap.handle(ObservedInput(kind: .mouseDown, time: 1)) == .ignore)
        #expect(tap.handle(ObservedInput(kind: .scroll, time: 1.5)) == .ignore)
        #expect(tap.handle(ObservedInput(kind: .keyDown, keyCode: 0, time: 2)) == .ignore)
        #expect(tap.handle(ObservedInput(kind: .keyDown, keyCode: 53, time: 3)) == .ignore)
        #expect(!session.stopped)
        #expect(tap.handle(ObservedInput(kind: .keyDown, keyCode: 53, time: 3.3)) == .killAll)
        #expect(session.stopped)
    }
}
