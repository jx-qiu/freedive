import AppKit

/// Main-queue access to this login's desktop. An unlock only permits a
/// restart. The agent must first discard the interrupted generation.
final class DesktopAccess {
    static func usable(_ session: [String: Any]?) -> Bool {
        session?["kCGSSessionOnConsoleKey"] as? Bool == true &&
        session?["kCGSessionLoginDoneKey"] as? Bool == true &&
        session?["CGSSessionScreenIsLocked"] as? Bool != true
    }

    static func current() -> Bool {
        usable(CGSessionCopyCurrentDictionary() as? [String: Any]) &&
        CGDisplayIsAsleep(CGMainDisplayID()) == 0
    }

    private enum State { case active, locked, ready }
    private var state = State.active
    private let available: () -> Bool
    private let onLock: () -> Void
    private let onUnlock: () -> Void
    private var timer: Timer?
    private var observers: [(NotificationCenter, NSObjectProtocol)] = []

    init(available: @escaping () -> Bool = DesktopAccess.current,
         onLock: @escaping () -> Void, onUnlock: @escaping () -> Void) {
        self.available = available
        self.onLock = onLock
        self.onUnlock = onUnlock
    }

    func start() {
        let workspace = NSWorkspace.shared.notificationCenter
        func observe(_ center: NotificationCenter, _ name: Notification.Name) {
            let token = center.addObserver(forName: name, object: nil, queue: .main) { [weak self] _ in
                self?.suspend()
            }
            observers.append((center, token))
        }
        observe(DistributedNotificationCenter.default(), Notification.Name("com.apple.screenIsLocked"))
        observe(workspace, NSWorkspace.sessionDidResignActiveNotification)
        observe(workspace, NSWorkspace.willSleepNotification)
        observe(workspace, NSWorkspace.screensDidSleepNotification)
        // Frames can stop entirely. Recheck even if a notification was missed.
        timer = Timer.scheduledTimer(withTimeInterval: 0.5, repeats: true) { [weak self] _ in
            self?.poll()
        }
    }

    deinit {
        timer?.invalidate()
        for (center, token) in observers { center.removeObserver(token) }
    }

    private func suspend() {
        guard state != .locked else { return }
        state = .locked
        onLock()
    }

    func check() -> Bool {
        if !available() { suspend() }
        return state == .active
    }

    func poll() {
        if !available() {
            suspend()
        } else if state == .locked {
            state = .ready
            onUnlock()
        }
    }

    func resume() -> Bool {
        guard state == .ready else { return false }
        guard available() else { suspend(); return false }
        state = .active
        return true
    }
}
