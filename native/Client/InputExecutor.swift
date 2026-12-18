// Foreground Quartz input, adapted from Freefall (see docs/FREEFALL-LICENSE.txt).
import AppKit

enum InputError: String, Error {
    case invalidCommand, application, unknownKey, eventCreation, keyHeld, mouseHeld
}

private enum Button: String {
    case left, right, middle

    var name: String {
        switch self {
        case .left: return "mouse1"
        case .right: return "mouse2"
        case .middle: return "mouse3"
        }
    }

    var events: (down: CGEventType, up: CGEventType, drag: CGEventType, button: CGMouseButton) {
        switch self {
        case .left: return (.leftMouseDown, .leftMouseUp, .leftMouseDragged, .left)
        case .right: return (.rightMouseDown, .rightMouseUp, .rightMouseDragged, .right)
        case .middle: return (.otherMouseDown, .otherMouseUp, .otherMouseDragged, .center)
        }
    }
}

@MainActor
final class InputExecutor {
    private let live: Bool
    private let source = CGEventSource(stateID: .privateState)
    private let post: (CGEvent) -> Void
    private var keys: [(name: String, stroke: KeyStroke)] = []
    private var mouse: (button: Button, point: CGPoint)?
    private var deadlines: [String: ContinuousClock.Instant] = [:]
    private var releaseTask: Task<Void, Never>?
    var onTimedRelease: ((Error?) -> Void)?

    init(live: Bool, record: @escaping (CGEvent) -> Void = { _ in }) {
        self.live = live
        post = live ? { $0.post(tap: .cghidEventTap) } : record
        source?.localEventsSuppressionInterval = 0
    }

    var held: [String] { keys.map(\.name) + (mouse.map { [$0.button.name] } ?? []) }

    private var flags: CGEventFlags {
        keys.reduce(into: CGEventFlags()) { flags, key in
            flags.formUnion(KeyboardLayout.modifiers[key.name] ?? key.stroke.flags)
        }
    }

    private func send(_ event: CGEvent, adding extra: CGEventFlags = []) {
        event.setIntegerValueField(.eventSourceUserData, value: eventTag)
        event.flags = flags.union(extra)
        post(event)
    }

    func execute(_ line: String, display: Display?) async throws {
        try Task.checkCancellation()
        guard !line.contains(where: \.isNewline) else { throw InputError.invalidCommand }
        let verb = line.prefix { $0 != " " }
        let rest = String(line.dropFirst(verb.count + 1))
        guard !rest.isEmpty else { throw InputError.invalidCommand }
        let args = rest.split(separator: " ").map(String.init)
        switch (verb, args.count) {
        case ("open", _):
            guard !rest.contains(where: { ":/\\~\"".contains($0) }) else { throw InputError.invalidCommand }
            releaseAll()
            if live { try await InputApplications.open(rest) }
        case ("type", _):
            try await type(rest)
        case ("press", 1):
            try chord(args[0], ms: 0)
        case ("hold", 1):
            try chord(args[0], ms: nil)
        case ("hold", 2):
            try chord(args[0], ms: duration(args[1]))
        case ("release", 1):
            try releaseKey(args[0])
            scheduleRelease()
        case ("release", 2) where args[0] == "mouse":
            guard let button = Button(rawValue: args[1]) else { throw InputError.invalidCommand }
            if mouse?.button == button {
                try releaseMouse()
                scheduleRelease()
            }
        default:
            guard let display else { throw InputError.invalidCommand }
            try await pointer(verb, args, display)
        }
    }

    private func duration(_ value: String) throws -> Int {
        guard let ms = Int(value), (1...5000).contains(ms) else { throw InputError.invalidCommand }
        return ms
    }

    private func pause(_ ms: Int) async throws {
        do { try await Task.sleep(for: .milliseconds(ms)) }
        catch {
            releaseAll()
            throw error
        }
    }

    func releaseAll() {
        releaseTask?.cancel()
        releaseTask = nil
        deadlines.removeAll()
        try? releaseMouse()
        for key in keys.reversed() { try? releaseKey(key.name) }
    }

    // One clock for all timed inputs. Always consult the current deadlines so
    // a cancelled hold cannot release a later press of the same key or button.
    private func scheduleRelease() {
        releaseTask?.cancel()
        guard let next = deadlines.values.min() else {
            releaseTask = nil
            return
        }
        releaseTask = Task { [weak self] in
            do { try await Task.sleep(until: next, clock: .continuous) }
            catch { return }
            guard let self, !Task.isCancelled else { return }
            self.releaseTask = nil
            let now = ContinuousClock.now
            do {
                for name in self.held.reversed() {
                    guard let end = self.deadlines[name], end <= now else { continue }
                    if self.mouse?.button.name == name { try self.releaseMouse() }
                    else { try self.releaseKey(name) }
                }
                self.scheduleRelease()
                self.onTimedRelease?(nil)
            } catch {
                self.releaseAll()
                self.onTimedRelease?(error)
            }
        }
    }

    // A persistent hold, a timed chord and a tap all share the same key state.
    private func chord(_ text: String, ms: Int?) throws {
        let names = text.components(separatedBy: "+")
        guard ms != nil || names.count == 1 else { throw InputError.invalidCommand }
        let layout = KeyboardLayout.current()
        var adding: [(name: String, stroke: KeyStroke)] = []
        var shared: [String: ContinuousClock.Instant] = [:]
        for name in names {
            guard let stroke = layout.stroke(name) else { throw InputError.unknownKey }
            if let held = keys.first(where: { $0.stroke.code == stroke.code }) {
                if ms == 0 && KeyboardLayout.modifiers[name] == nil { throw InputError.keyHeld }
                shared[held.name] = deadlines[held.name]
                continue
            }
            adding.append((name, stroke))
        }
        do {
            for key in adding {
                guard let event = CGEvent(keyboardEventSource: source, virtualKey: key.stroke.code, keyDown: true)
                else { throw InputError.eventCreation }
                keys.append(key)
                send(event)
            }
            if ms == 0 {
                for key in adding.reversed() { try releaseKey(key.name) }
            } else if let ms {
                let end = ContinuousClock.now + .milliseconds(ms)
                for key in adding { deadlines[key.name] = end }
                for (name, previous) in shared { deadlines[name] = max(previous, end) }
                scheduleRelease()
            } else if let name = shared.keys.first {
                // An explicit down keeps the key pressed until up.
                deadlines[name] = nil
                scheduleRelease()
            }
        } catch {
            releaseAll()
            throw error
        }
    }

    private func releaseKey(_ name: String) throws {
        guard let index = keys.firstIndex(where: { $0.name == name }) else { return }
        let key = keys[index]
        guard let event = CGEvent(keyboardEventSource: source, virtualKey: key.stroke.code, keyDown: false)
        else { throw InputError.eventCreation }
        keys.remove(at: index)
        deadlines[name] = nil
        send(event, adding: key.stroke.flags)
    }

    private func type(_ text: String) async throws {
        let layout = KeyboardLayout.current().printable
        // A literal must never turn into a shortcut or release a held key.
        if !keys.isEmpty {
            let heldCodes = Set(keys.map(\.stroke.code))
            if !flags.isEmpty || text.contains(where: { heldCodes.contains(layout[String($0)]?.code ?? 0) }) {
                throw InputError.keyHeld
            }
        }
        for (index, character) in text.enumerated() {
            if index > 0 && index.isMultiple(of: 8) { try await pause(1) }
            let string = String(character)
            if let key = layout[string] {
                try tap(key)
            } else if string.utf16.count <= 20 {
                try tap(KeyStroke(code: 0), unicode: Array(string.utf16))
            } else {
                // Quartz limits the text in one keyboard event to 20 UTF-16 units.
                for scalar in string.unicodeScalars {
                    try tap(KeyStroke(code: 0), unicode: Array(String(scalar).utf16))
                }
            }
        }
    }

    private func tap(_ stroke: KeyStroke, unicode: [UniChar] = []) throws {
        guard let down = CGEvent(keyboardEventSource: source, virtualKey: stroke.code, keyDown: true),
              let up = CGEvent(keyboardEventSource: source, virtualKey: stroke.code, keyDown: false)
        else { throw InputError.eventCreation }
        for event in [down, up] {
            if !unicode.isEmpty {
                unicode.withUnsafeBufferPointer { event.keyboardSetUnicodeString(stringLength: $0.count, unicodeString: $0.baseAddress) }
            }
            send(event, adding: stroke.flags)
        }
    }

    private func pointer(_ verb: Substring, _ args: [String], _ display: Display) async throws {
        func number(_ index: Int) throws -> Int {
            guard let value = Int(args[index]), (-4096...4096).contains(value) else { throw InputError.invalidCommand }
            return value
        }
        func point(_ index: Int) throws -> CGPoint {
            let x = try number(index), y = try number(index + 1)
            guard (0..<display.shotWidth).contains(x), (0..<display.shotHeight).contains(y)
            else { throw InputError.invalidCommand }
            return display.toGlobal(x: x, y: y)
        }
        if mouse != nil && verb != "move" && verb != "delta" { throw InputError.mouseHeld }
        switch (verb, args.count) {
        case ("move", 2):
            try move(point(0))
        case ("delta", 4):
            try move(point(0), delta: display.scaleDelta(dx: number(2), dy: number(3)))
        case ("scroll", 4):
            func lines(_ d: Int) -> Int32 {
                guard d != 0 else { return 0 }
                let n = -Int32((Double(d) / 40).rounded())
                return n == 0 ? (d > 0 ? -1 : 1) : n
            }
            let p = try point(0)
            guard let event = try CGEvent(scrollWheelEvent2Source: source, units: .line, wheelCount: 2,
                                          wheel1: lines(number(3)), wheel2: lines(number(2)), wheel3: 0)
            else { throw InputError.eventCreation }
            try move(p)
            event.location = p
            send(event)
        case ("click", 2), ("click", 3), ("double", 2):
            guard let button = Button(rawValue: args.count == 3 ? args[2] : "left") else { throw InputError.invalidCommand }
            let p = try point(0)
            try move(p)
            for count in Int64(1)...(verb == "double" ? 2 : 1) {
                try mouseDown(button, at: p, count: count)
                try releaseMouse(count: count)
            }
        case ("hold", 4), ("hold", 5):
            guard args[0] == "mouse", let button = Button(rawValue: args[3]) else { throw InputError.invalidCommand }
            let ms = args.count == 5 ? try duration(args[4]) : nil
            let p = try point(1)
            try move(p)
            try mouseDown(button, at: p)
            if let ms {
                deadlines[button.name] = ContinuousClock.now + .milliseconds(ms)
                scheduleRelease()
            }
        case ("drag", 4):
            let a = try point(0), b = try point(2)
            try move(a)
            try mouseDown(.left, at: a)
            defer { try? releaseMouse() }
            try await pause(50)
            for step in 1...8 {
                let t = Double(step) / 8
                try move(CGPoint(x: a.x + (b.x - a.x) * t, y: a.y + (b.y - a.y) * t))
                try await pause(12)
            }
        default: throw InputError.invalidCommand
        }
    }

    private func move(_ point: CGPoint, delta: (Int, Int)? = nil) throws {
        let events = (mouse?.button ?? .left).events
        guard let event = CGEvent(mouseEventSource: source, mouseType: mouse == nil ? .mouseMoved : events.drag,
                                  mouseCursorPosition: point, mouseButton: events.button)
        else { throw InputError.eventCreation }
        if let (dx, dy) = delta {
            event.setIntegerValueField(.mouseEventDeltaX, value: Int64(dx))
            event.setIntegerValueField(.mouseEventDeltaY, value: Int64(dy))
        }
        send(event)
        mouse?.point = point
    }

    private func mouseDown(_ button: Button, at point: CGPoint, count: Int64 = 1) throws {
        guard let event = CGEvent(mouseEventSource: source, mouseType: button.events.down,
                                  mouseCursorPosition: point, mouseButton: button.events.button)
        else { throw InputError.eventCreation }
        event.setIntegerValueField(.mouseEventClickState, value: count)
        send(event)
        mouse = (button, point)
    }

    private func releaseMouse(count: Int64 = 1) throws {
        guard let (button, point) = mouse else { return }
        guard let event = CGEvent(mouseEventSource: source, mouseType: button.events.up,
                                  mouseCursorPosition: point, mouseButton: button.events.button)
        else { throw InputError.eventCreation }
        mouse = nil
        deadlines[button.name] = nil
        event.setIntegerValueField(.mouseEventClickState, value: count)
        send(event)
    }
}
