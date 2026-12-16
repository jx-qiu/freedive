import Foundation
import Testing
@testable import FreefallClient
@testable import FreefallCore

@Suite struct PointerTests {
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
        send(key, to: a)
        send(.scroll(x: 300, y: 80, dx: 0, dy: 120), to: b)
        send(.type(text: "query"), to: a)
        send(.click(x: 300, y: 80, button: .left, count: 1), to: b)
        send(key, to: b)
        send(.click(x: 540, y: 80, button: .left, count: 1), to: nil)
        send(key, to: nil)

        executor.resolveOpen = { .app(path: "/Applications/\($0).app") }
        var activations: [Bool] = []
        executor.performOpen = { _, activate in activations.append(activate); return nil }
        executor.runningPID = { $0.hasSuffix("/A.app") ? a : b }
        for (name, pid) in [("A", a), ("B", b)] {
            poster.clear()
            #expect(executor.execute(.open(target: name), mapping: nil).ok)
            #expect(poster.log.isEmpty)
            send(key, to: pid)
        }
        executor.runningPID = { _ in nil }
        poster.clear()
        _ = executor.execute(.open(target: "Missing"), mapping: nil)
        #expect(poster.log.isEmpty)
        #expect(activations == [false, false, false])
        send(key, to: nil)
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
