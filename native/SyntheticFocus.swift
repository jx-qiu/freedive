import AppKit
import FreefallCore

// WindowServer's actual front and keyboard owners, independent of a target's
// local AppKit state. The two can differ during menus, panels or user switches.
struct FocusOwners: Equatable {
    let front: pid_t
    let keyboard: pid_t

    private typealias Front = @convention(c) (UnsafeMutableRawPointer) -> Int32
    private typealias Key = @convention(c) (UnsafeMutableRawPointer, UnsafeMutableRawPointer) -> Int32
    private typealias PID = @convention(c) (UnsafeRawPointer, UnsafeMutablePointer<pid_t>) -> Int32
    private static let frontProc = symbol("_SLPSGetFrontProcess", Front.self)
    private static let keyProc = symbol("SLPSGetKeyFocusProcess", Key.self)
    private static let processID = symbol("GetProcessPID", PID.self)

    static func read() -> FocusOwners? {
        guard let frontProc, let keyProc, let processID else { return nil }
        var f: UInt64 = 0, k: UInt64 = 0, connection = (UInt64(0), UInt64(0))
        var a: pid_t = 0, b: pid_t = 0
        guard frontProc(&f) == 0, keyProc(&k, &connection) == 0,
              processID(&f, &a) == 0, processID(&k, &b) == 0, a > 0, b > 0 else { return nil }
        return FocusOwners(front: a, keyboard: b)
    }
}

private func symbol<T>(_ name: String, _ type: T.Type) -> T? {
    dlsym(UnsafeMutableRawPointer(bitPattern: -2), name).map { unsafeBitCast($0, to: type) }
}

enum FocusError: String, Error, CustomStringConvertible {
    case unknown = "focus_owner_unavailable"
    case changed = "focus_target_changed"
    case activation = "synthetic_activation_failed"
    case selection = "window_selection_failed"

    var description: String { rawValue }
}

struct SyntheticFocus: Equatable {
    let pid: pid_t
    let window: CGWindowID

    func notify(_ subtype: NSEvent.EventSubtype) throws {
        guard let event = NSEvent.otherEvent(with: .appKitDefined, location: .zero,
            modifierFlags: [], timestamp: ProcessInfo.processInfo.systemUptime,
            windowNumber: Int(window), context: nil, subtype: Int16(subtype.rawValue),
            data1: 0, data2: 0)?.cgEvent else { throw FocusError.activation }
        event.setIntegerValueField(.eventSourceUserData, value: Freefall.eventTag)
        event.postToPid(pid)
    }

    // CUA's make_key_window_record, see tests/focus/README.md. AppKit sees
    // a down/up pair with NaN coordinates. This is experimental private ABI.
    func selectWindow() throws {
        typealias Resolve = @convention(c) (pid_t, UnsafeMutableRawPointer) -> Int32
        typealias Send = @convention(c) (UnsafeRawPointer, UnsafeRawPointer) -> Int32
        var psn: UInt64 = 0
        guard let resolve = symbol("GetProcessForPID", Resolve.self),
              let send = symbol("SLPSPostEventRecordTo", Send.self),
              resolve(pid, &psn) == 0, psn != 0 else { throw FocusError.selection }
        var data = [UInt8](repeating: 0, count: 0xf8)
        data[0x04] = 0xf8
        data[0x3a] = 0x10
        data[0x20..<0x30] = ArraySlice(repeating: 0xff, count: 16)
        withUnsafeBytes(of: window.littleEndian) { data.replaceSubrange(0x3c..<0x40, with: $0) }
        for type: UInt8 in [1, 2] {
            data[8] = type
            let code = data.withUnsafeBytes { send(&psn, $0.baseAddress!) }
            guard code == 0 else { throw FocusError.selection }
        }
    }
}

// Owned by the serial input executor. Keep a window key across consecutive
// commands and held inputs. Never activate an app through WindowServer.
final class BackgroundFocus {
    var owners = FocusOwners.read
    var identity = ProcessIdentity.of
    var notify: (SyntheticFocus, NSEvent.EventSubtype) throws -> Void = { try $0.notify($1) }
    var select: (SyntheticFocus) throws -> Void = { try $0.selectWindow() }
    private var active: (target: SyntheticFocus, process: ProcessIdentity, ending: Bool)?

    func userActivated(_ pid: pid_t) {
        if active?.target.pid == pid { active = nil }
    }

    func end() {
        // Stop can run more than once. Preserve the target for the next
        // cleanup or input if ownership or notification delivery failed.
        try? deactivate()
    }

    private func deactivate() throws {
        guard let previous = active else { return }
        let pid = previous.target.pid
        active?.ending = true
        if identity(pid) == previous.process {
            guard let real = owners() else { throw FocusError.unknown }
            if real.front != pid && real.keyboard != pid {
                try notify(previous.target, .applicationDeactivated)
            }
        }
        active = nil
    }

    func prepare(_ target: SyntheticFocus, holding: Bool, cancel: DispatchSemaphore?) throws {
        let pid = target.pid
        if let previous = active {
            if previous.target.pid == pid && identity(pid) != previous.process {
                active = nil
                throw FocusError.changed
            }
            if previous.ending || previous.target != target {
                guard !holding else { throw FocusError.changed }
                try deactivate()
            }
        }
        guard let real = owners() else { throw FocusError.unknown }
        if real.front == pid || real.keyboard == pid {
            userActivated(pid)
            return
        }
        guard active == nil else { return }
        guard let process = identity(pid) else { throw FocusError.changed }
        try notify(target, .applicationActivated)
        active = (target, process, false)
        do {
            try check(target, cancel: cancel)
            try select(target)
            try check(target, cancel: cancel)
        } catch {
            end()
            throw error
        }
    }

    private func check(_ target: SyntheticFocus, cancel: DispatchSemaphore?) throws {
        if cancel?.wait(timeout: .now()) == .success { throw CancellationError() }
        guard let real = owners(), real.front != target.pid, real.keyboard != target.pid,
              identity(target.pid) == active?.process else { throw FocusError.changed }
    }
}
