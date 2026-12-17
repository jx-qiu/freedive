import AppKit
@testable import FreefallClient
import FreefallCore

struct ProbeError: Error, CustomStringConvertible {
    let description: String
    init(_ reason: String) { description = reason }
}

extension SyntheticFocus {
    // Controls that isolate AppKit activation from window selection.
    func whileActive(_ body: () throws -> Void) throws {
        guard let real = FocusOwners.read(), real.front != pid, real.keyboard != pid else { throw FocusError.changed }
        try notify(.applicationActivated)
        let result = Result { try body() }
        guard let now = FocusOwners.read(), now.front != pid, now.keyboard != pid else { throw FocusError.changed }
        try notify(.applicationDeactivated)
        try result.get()
    }
}

struct Target {
    let pid: pid_t
    let id: CGWindowID
    let frame: CGRect

    static func lookup(pid: pid_t, id: CGWindowID) throws -> Target {
        guard let items = CGWindowListCopyWindowInfo(.optionIncludingWindow, id) as? [[String:Any]],
              let row = items.first, row[kCGWindowOwnerPID as String] as? pid_t == pid,
              let box = row[kCGWindowBounds as String] as? [String:CGFloat],
              let frame = CGRect(dictionaryRepresentation: box as CFDictionary)
        else { throw ProbeError("missing target") }
        return Target(pid: pid, id: id, frame: frame)
    }

    func click(_ point: CGPoint) throws {
        guard frame.contains(point) else { throw ProbeError("point outside window") }
        let poster = CGEventPoster()
        let dest = PostTarget.window(pid, id, origin: frame.origin)
        for kind: OSEvent.Kind in [.mouseMove, .mouseDown, .mouseUp] {
            try poster.post(OSEvent(kind, x: point.x, y: point.y), to: dest)
        }
    }

    // Limit all event delivery to the verified process and window. Off-screen
    // fixtures otherwise do not participate in desktop hit testing.
    func executor() -> FreefallClient.Executor {
        let executor = FreefallClient.Executor(mode: .background)
        executor.windowPID = { _ in pid }
        executor.currentWindows = {
            CGWindowListCopyWindowInfo(.optionIncludingWindow, id) as? [[String:Any]]
        }
        return executor
    }
}

final class Watch {
    let initial: FocusOwners
    let location: CGPoint
    var samples = 0
    var changed = false
    var targetAcquiredFocus = false
    let targetPID: pid_t
    var moved = false
    var token: NSObjectProtocol?

    init(excluding pid: pid_t) throws {
        guard let owners = FocusOwners.read(), owners.front == owners.keyboard, owners.front != pid,
              let p = CGEvent(source: nil)?.location else { throw ProbeError("unsafe focus state") }
        initial = owners
        targetPID = pid
        location = p
        token = NSWorkspace.shared.notificationCenter.addObserver(forName: NSWorkspace.didActivateApplicationNotification,
            object: nil, queue: .main) { [weak self] note in
                if let app = note.userInfo?[NSWorkspace.applicationUserInfoKey] as? NSRunningApplication,
                   app.processIdentifier != owners.front {
                    self?.changed = true
                    if app.processIdentifier == pid { self?.targetAcquiredFocus = true }
                }
            }
    }

    deinit {
        if let token { NSWorkspace.shared.notificationCenter.removeObserver(token) }
    }

    func observe(_ seconds: Double) {
        let end = ProcessInfo.processInfo.systemUptime + seconds
        repeat {
            samples += 1
            let state = FocusOwners.read()
            if state != initial { changed = true }
            if state?.front == targetPID || state?.keyboard == targetPID { targetAcquiredFocus = true }
            if CGEvent(source: nil)?.location != location { moved = true }
            RunLoop.current.run(until: Date(timeIntervalSinceNow: 0.002))
        } while ProcessInfo.processInfo.systemUptime < end
    }

    func check() throws {
        if changed || FocusOwners.read() != initial { throw ProbeError("focus changed") }
    }

    func report() {
        print("monitor", samples, "samples, ownerChanged=\(changed) targetAcquiredFocus=\(targetAcquiredFocus) pointerMoved=\(moved)")
    }
}

// The child reports what the page received, independently of the sender.
func exercise(_ target: Target) throws {
    let watch = try Watch(excluding: target.pid)
    defer { watch.report() }
    let focus = SyntheticFocus(pid: target.pid, window: target.id)
    let center = CGPoint(x: target.frame.midX, y: target.frame.midY)
    func settle() throws {
        watch.observe(0.15)
        try watch.check()
    }

    try settle()
    try target.click(center)
    try settle()
    for mode in ["activate-click", "select"] {
        try focus.whileActive {
            try settle()
            if mode != "activate-click" {
                try focus.selectWindow()
                try settle()
            }
            if mode != "select" {
                try target.click(center)
                try settle()
            }
        }
        try settle()
    }
    let executor = target.executor()
    let grid = WindowTarget(pid: target.pid, id: target.id, bounds: target.frame, width: 400, height: 260)
    KeyboardLayout.shared.warmUp()
    defer { executor.releaseAll() }
    let work = DispatchQueue(label: "fixture.exec")
    func run(_ cmd: Command) throws {
        // Use an actual worker thread, as in ClientSession. Keep AppKit's
        // main loop available to service the child and activation observers.
        final class ResultBox: @unchecked Sendable { var out: ExecOutcome? }
        let box = ResultBox()
        let finished = DispatchSemaphore(value: 0)
        work.async {
            box.out = executor.execute(cmd, mapping: grid.mapping)
            finished.signal()
        }
        while finished.wait(timeout: .now()) != .success { watch.observe(0.005) }
        guard let out = box.out else { throw ProbeError("missing result") }
        guard out.ok, out.via == "pid-events" else { throw ProbeError(out.error ?? out.via) }
        try settle()
    }
    try run(.click(x: 200, y: 130, button: .left, count: 1))
    try run(.type(text: "replace this"))
    try run(.press(keys: ["cmd", "a"]))
    try run(.type(text: "Hello 世界"))
    try run(.press(keys: ["return"]))
    try run(.type(text: "/Ab z1"))
    try run(.press(keys: ["return"]))
    try run(.scroll(x: 200, y: 130, dx: 0, dy: 100))
    executor.releaseAll()
    try settle()
}

func verify(_ trace: String) throws {
    let trials = trace.components(separatedBy: "appkit 1\n")
    guard trials.count == 4 else { throw ProbeError("missing activation event") }
    let clicks = trials.map { $0.components(separatedBy: "web click ").count - 1 }
    guard clicks == [0, 0, 0, 1],
          trials[1].contains("active=true key=false"),
          trials[1].contains("active=true key=true"),
          trials[2].contains("active=true key=true"),
          trials[3].contains("web click focused=true trusted=true target=CANVAS"),
          trials[3].contains("web input replace this"),
          trials[3].contains("web enter Hello 世界"),
          trials[3].contains("web canvas /Ab z1 distinct=true paired=true"),
          trials[3].contains("web wheel "),
          trials[3].contains("active=false key=false clicks=1")
    else { throw ProbeError("unexpected WebKit or focus state, clicks=\(clicks)") }
    print("PASS WebKit clicks [baseline, activate+click, select, executor] =", clicks)
    print("PASS typing, Cmd+A, replacement, Return, canvas key pairs, wheel, cleanup")
}

private let rounds = 10

func exerciseEditors(_ a: Target, _ b: Target) throws {
    let watch = try Watch(excluding: a.pid)
    let executor = a.executor()
    defer { executor.releaseAll(); watch.report() }
    // Keep A first even after clicking B, like a background app that never raises B.
    executor.currentWindows = {
        [a, b].flatMap { CGWindowListCopyWindowInfo(.optionIncludingWindow, $0.id) as? [[String:Any]] ?? [] }
    }
    func send(_ cmd: Command, _ grid: Mapping?) throws {
        try watch.check()
        let out = executor.execute(cmd, mapping: grid)
        guard out.ok else { throw ProbeError(out.error ?? "editor input failed") }
    }
    for _ in 0..<rounds {
        for (target, marker) in [(a, "a"), (b, "b")] {
            let grid = WindowTarget(pid: target.pid, id: target.id, bounds: target.frame, width: 400, height: 260)
            try send(.click(x: 180, y: 12, button: .left, count: 1), grid.mapping)
            try send(.type(text: marker), nil)
            watch.observe(0.025)
        }
    }
    watch.observe(0.12)
    guard let focus = executor.backgroundFocus else { throw ProbeError("missing synthetic focus") }
    let owners = focus.owners
    focus.owners = { nil }
    executor.releaseAll()
    focus.owners = owners
    executor.releaseAll()
    watch.observe(0.15)
    try watch.check()
}

func selfTest(twoWindows: Bool = false) throws {
    let child = Process()
    child.executableURL = URL(fileURLWithPath: CommandLine.arguments[0])
    child.arguments = [twoWindows ? "--editors" : "--fixture"]
    let pipe = Pipe()
    child.standardOutput = pipe
    try child.run()
    defer {
        if child.isRunning { child.terminate() }
        child.waitUntilExit()
    }
    let reader = pipe.fileHandleForReading
    func readLine() throws -> String {
        var line = ""
        while let byte = try reader.read(upToCount: 1)?.first {
            if byte == 10 { return line }
            line.append(Character(UnicodeScalar(byte)))
        }
        throw ProbeError("fixture exited")
    }
    while true {
        let line = try readLine()
        print(line)
        let fields = line.split(separator: " ")
        func offscreen(_ id: CGWindowID) throws -> Target {
            let target = try Target.lookup(pid: child.processIdentifier, id: id)
            var displays: UInt32 = 0
            guard CGGetDisplaysWithRect(target.frame, 0, nil, &displays) == .success,
                  displays == 0 else { throw ProbeError("fixture on screen") }
            return target
        }
        if fields.first == "editors", fields.count == 3,
           let a = CGWindowID(fields[1]), let b = CGWindowID(fields[2]), a != b {
            try exerciseEditors(offscreen(a), offscreen(b))
            child.terminate()
            let trace = String(decoding: reader.readDataToEndOfFile(), as: UTF8.self)
            let expected = "A=\(String(repeating: "a", count: rounds)) B=\(String(repeating: "b", count: rounds))"
            print(trace.split(separator: "\n").suffix(3).joined(separator: "\n"))
            guard trace.hasSuffix(expected + " active=true\n" + expected + " active=false\n") else {
                throw ProbeError("unexpected text destination or cleanup")
            }
            print("PASS \(rounds * 2) click/type pairs across two windows and cleanup after missing ownership")
            return
        }
        if fields.first == "target", fields.count == 3, let id = CGWindowID(fields[2]) {
            let target = try offscreen(id)
            try exercise(target)
            child.terminate()
            let trace = String(decoding: reader.readDataToEndOfFile(), as: UTF8.self)
            print(trace)
            return try verify(trace)
        }
    }
}

do {
    if CommandLine.arguments.dropFirst() == ["--fixture"] { fixture(); exit(0) }
    if CommandLine.arguments.dropFirst() == ["--editors"] { fixture(twoWindows: true); exit(0) }
    let app = NSApplication.shared
    guard app.activationPolicy() == .prohibited || app.setActivationPolicy(.prohibited) else { throw ProbeError("driver policy") }
    guard FocusOwners.read() != nil, CGEventPoster.canPost else { throw ProbeError("no posting permission or owner query") }
    if CommandLine.arguments.count == 1 { try selfTest() }
    else if CommandLine.arguments.dropFirst() == ["--two-windows"] { try selfTest(twoWindows: true) }
    else { try LiveTrial(Array(CommandLine.arguments.dropFirst())).run() }
} catch {
    print("stopped:", error)
    exit(1)
}
