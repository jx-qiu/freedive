// Keyboard layout translation adapted from Freefall (see docs/FREEFALL-LICENSE.txt).
import Carbon
import CoreGraphics
import Foundation

struct KeyStroke: Equatable {
    let code: CGKeyCode
    var flags: CGEventFlags = []
}

struct KeyboardLayout {
    let printable: [String: KeyStroke]
    let shortcuts: [String: KeyStroke]

    static let modifiers: [String: CGEventFlags] = [
        "cmd": .maskCommand, "ctrl": .maskControl, "option": .maskAlternate, "shift": .maskShift
    ]
    private static let named: [String: CGKeyCode] = [
        "cmd": 55, "ctrl": 59, "option": 58, "shift": 56,
        "enter": 36, "tab": 48, "space": 49, "backspace": 51, "escape": 53,
        "forwarddelete": 117, "home": 115, "end": 119, "pageup": 116, "pagedown": 121,
        "left": 123, "right": 124, "down": 125, "up": 126,
        "f1": 122, "f2": 120, "f3": 99, "f4": 118, "f5": 96, "f6": 97,
        "f7": 98, "f8": 100, "f9": 101, "f10": 109, "f11": 103, "f12": 111
    ]
    private static let punctuation = [
        "minus": "-", "equal": "=", "comma": ",", "period": ".", "slash": "/",
        "backslash": "\\", "semicolon": ";", "quote": "'", "backtick": "`"
    ]

    func stroke(_ name: String) -> KeyStroke? {
        if let code = Self.named[name] { return KeyStroke(code: code) }
        return shortcuts[Self.punctuation[name] ?? name]
    }

    // Carbon input sources must be read on the main thread. Snapshot the layout
    // once per command so a layout change cannot split a key-down/key-up pair.
    @MainActor private static var cache: (id: String, layout: KeyboardLayout)?

    @MainActor static func current() -> KeyboardLayout {
        guard let source = TISCopyCurrentKeyboardLayoutInputSource()?.takeRetainedValue(),
              let rawID = TISGetInputSourceProperty(source, kTISPropertyInputSourceID)
        else { return KeyboardLayout(printable: [:], shortcuts: [:]) }
        let id = Unmanaged<CFString>.fromOpaque(rawID).takeUnretainedValue() as String
        if let cache, cache.id == id { return cache.layout }

        let printable = table(source, shortcuts: false)
        var shortcuts = table(source, shortcuts: true)
        // A non-Latin layout may need an ASCII fallback for Cmd+C etc.
        // Using that fallback for literal typing would produce the wrong text.
        if let ascii = TISCopyCurrentASCIICapableKeyboardLayoutInputSource()?.takeRetainedValue() {
            shortcuts.merge(table(ascii, shortcuts: true)) { original, _ in original }
        }
        let layout = KeyboardLayout(printable: printable, shortcuts: shortcuts)
        cache = (id, layout)
        return layout
    }

    @MainActor private static func table(_ source: TISInputSource, shortcuts: Bool) -> [String: KeyStroke] {
        guard let raw = TISGetInputSourceProperty(source, kTISPropertyUnicodeKeyLayoutData) else { return [:] }
        let data = Unmanaged<CFData>.fromOpaque(raw).takeUnretainedValue()
        defer { withExtendedLifetime(data) {} }
        let layout = UnsafeRawPointer(CFDataGetBytePtr(data)).assumingMemoryBound(to: UCKeyboardLayout.self)
        let keyboard = UInt32(LMGetKbdType())
        let shift = UInt32(shiftKey >> 8)
        let option = UInt32(optionKey >> 8)
        let layers: [(UInt32, CGEventFlags)] = [
            (0, []), (shift, .maskShift), (option, .maskAlternate), (shift | option, [.maskShift, .maskAlternate])
        ]
        var result: [String: KeyStroke] = [:]
        // Prefer regular keyboard punctuation over the numeric keypad. Skip
        // dead keys for literal text as they compose with the next character.
        let groups: [[UInt16]] = [Array(0...50) + [93, 94], Array(65..<128)]
        for codes in groups {
            for (modifiers, flags) in layers {
                for code in codes {
                    var dead: UInt32 = 0
                    var chars = [UniChar](repeating: 0, count: 4)
                    var count = 0
                    let status = UCKeyTranslate(layout, code, UInt16(kUCKeyActionDown), modifiers, keyboard,
                                                shortcuts ? OptionBits(kUCKeyTranslateNoDeadKeysMask) : 0,
                                                &dead, chars.count, &count, &chars)
                    guard status == noErr, dead == 0, count == 1, chars[0] >= 0x20 else { continue }
                    let char = String(utf16CodeUnits: chars, count: 1)
                    let key = shortcuts ? char.lowercased() : char
                    if result[key] == nil { result[key] = KeyStroke(code: code, flags: flags) }
                }
            }
        }
        return result
    }
}
