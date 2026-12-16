import CoreGraphics
import Foundation
import Testing
@testable import FreefallClient
@testable import FreefallCore

@Suite struct PointerTests {
    @Test func controllerDoesNotReceiveInputOrBecomeKeyboardTarget() {
        let poster = RecordingPoster()
        let executor = FreefallClient.Executor(mode: .background, poster: poster)
        executor.preferAX = false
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
        executor.preferAX = false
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
        #expect(!target.matches([window(4, 8, second)], focus: second))
        #expect(!target.matches([window(3, 8, second.offsetBy(dx: 1, dy: 0))], focus: second))
    }

    @Test func windowPointerUsesTheCapturedGridAndNeverTargetsACoveringApp() throws {
        let poster = RecordingPoster()
        let executor = FreefallClient.Executor(mode: .background, poster: poster)
        executor.preferAX = false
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

        for action in ["move 100 300", "click 100 300", "double 100 300", "scroll 100 300 0 90"] {
            let cmd = try #require(target.parse("window 81 " + action)?.command)
            let result = executor.execute(cmd, mapping: target.mapping, window: target)
            #expect(result.ok)
            // Pixel centers in the 2× image are rounded to tenths of a point.
            #expect(result.cursor == CGPoint(x: -399.8, y: -749.8))
            #expect(!poster.log.isEmpty)
            #expect(poster.log.allSatisfy { $0.1 == .window(pid, 81) })
            #expect(executor.targetPID(at: nil) == pid)
            poster.clear()
        }
        for line in ["window 82 click 0 0", "window 81 click 1200 0", "window 81 move 0 800",
                     "window 81 press enter", "window 81 drag 0 0 2 2", "window 81 click #2"] {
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

    @Test func observationsDistinguishExposedAndCoveredApps() throws {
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
        #expect(covered.visible_apps == ["Browser"])
        #expect(covered.target_visibility == "covered")
        let partial = observe([window(ProcessInfo.processInfo.processIdentifier, "Overlay", display),
                               window(browser, "Browser", display, alpha: 0), front, behind])
        #expect(partial.visible_apps == ["Browser", "Editor"])
        #expect(partial.target_visibility == "visible")
        #expect(observe([window(browser, "Browser", display, alpha: 0.7), behind]).target_visibility == "visible")
        let offscreen = window(editor, "Editor", display.offsetBy(dx: 300, dy: 0))
        #expect(observe([offscreen]).target_visibility == "on another display")
        #expect(observe([offscreen, behind]).target_visibility == "visible")
        let split = DesktopObservation(display: display, windows: [offscreen, behind], frontmost: "Browser",
                                       keyboard: (editor, "Editor", false), focus: display.offsetBy(dx: 300, dy: 0))
        #expect(split.target_visibility == "on another display")
        #expect(split.visible_apps == ["Editor"])
        #expect(observe([front, window(browser, "Browser", right), behind, offscreen]).target_visibility == "covered")
        #expect(observe([]).target_visibility == "no window on display")
        #expect(observe([], hidden: true).target_visibility == "hidden")
        #expect(observe(nil).target_visibility == "unknown")
        #expect(observe(nil).visible_apps == nil)
        let unset = DesktopObservation(display: display, windows: [front], frontmost: "Browser", keyboard: nil)
        #expect(unset.keyboard_target == nil)
        #expect(unset.target_visibility == nil)
        let data = try JSONEncoder().encode(covered)
        let fields = try #require(JSONSerialization.jsonObject(with: data) as? [String: Any])
        #expect(Set(fields.keys) == ["keyboard_target", "frontmost_app", "target_visibility", "visible_apps"])
        #expect(!String(decoding: data, as: UTF8.self).contains("Private title"))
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
