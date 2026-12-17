import CoreGraphics
import Foundation

/// A listen-only tap. The agent yields on physical input even during inference.
/// Ignore releases from the Return that started the instruction.
final class Takeover {
    private var tap: CFMachPort?
    private var source: CFRunLoopSource?
    private let interrupt: () -> Void

    init(_ interrupt: @escaping () -> Void) { self.interrupt = interrupt }

    static func interrupts(_ type: CGEventType, tag: Int64) -> Bool {
        tag != eventTag && inputs.contains(type)
    }

    private static let inputs: [CGEventType] = [
        .keyDown, .flagsChanged, .leftMouseDown, .rightMouseDown, .otherMouseDown, .mouseMoved,
        .leftMouseDragged, .rightMouseDragged, .otherMouseDragged, .scrollWheel
    ]

    func start() throws {
        let mask = Self.inputs.reduce(CGEventMask(0)) { $0 | 1 << $1.rawValue }
        let callback: CGEventTapCallBack = { _, type, event, info in
            let owner = Unmanaged<Takeover>.fromOpaque(info!).takeUnretainedValue()
            if type == .tapDisabledByTimeout || type == .tapDisabledByUserInput ||
                Takeover.interrupts(type, tag: event.getIntegerValueField(.eventSourceUserData)) {
                owner.interrupt()
            }
            return Unmanaged.passUnretained(event)
        }
        guard let tap = CGEvent.tapCreate(tap: .cgSessionEventTap, place: .headInsertEventTap,
            options: .listenOnly, eventsOfInterest: mask, callback: callback,
            userInfo: Unmanaged.passUnretained(self).toOpaque()) else {
            throw ClientError("Enable Input Monitoring to allow physical takeover")
        }
        self.tap = tap
        source = CFMachPortCreateRunLoopSource(nil, tap, 0)
        CFRunLoopAddSource(CFRunLoopGetMain(), source, .commonModes)
        CGEvent.tapEnable(tap: tap, enable: true)
    }

    func stop() {
        if let tap { CFMachPortInvalidate(tap) }
        if let source { CFRunLoopRemoveSource(CFRunLoopGetMain(), source, .commonModes) }
        tap = nil
        source = nil
    }
}
