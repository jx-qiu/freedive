// Native benchmark only. Report a fixture marker's vertical inset and the kind
// of field holding focus. No labels, field contents or control map leave here.
import AppKit
import ApplicationServices

private extension AXUIElement {
    func read(_ key: String) -> CFTypeRef? {
        var result: CFTypeRef?
        guard AXUIElementCopyAttributeValue(self, key as CFString, &result) == .success else { return nil }
        return result
    }

    func element(_ key: String) -> AXUIElement? {
        guard let value = read(key), CFGetTypeID(value) == AXUIElementGetTypeID() else { return nil }
        return (value as! AXUIElement)
    }

    var frame: CGRect? {
        var p = CGPoint.zero, size = CGSize.zero
        guard let pos = read(kAXPositionAttribute), let dim = read(kAXSizeAttribute),
              CFGetTypeID(pos) == AXValueGetTypeID(), CFGetTypeID(dim) == AXValueGetTypeID(),
              AXValueGetValue(pos as! AXValue, .cgPoint, &p),
              AXValueGetValue(dim as! AXValue, .cgSize, &size) else { return nil }
        return CGRect(origin: p, size: size)
    }
}

// The active Safari tab must expose a visible button or checkbox belonging to
// the test page. During setup only the header is accepted.
func markerY(_ markers: Set<String>, in window: AXUIElement, bounds: CGRect, height: Int) -> Int {
    var pending = [(window, bounds)]
    for _ in 0..<800 {
        guard let (node, clip) = pending.popLast() else { break }
        let role = node.read(kAXRoleAttribute) as? String
        if role == kAXButtonRole || role == kAXCheckBoxRole {
            guard node.read(kAXEnabledAttribute) as? Bool != false, let rect = node.frame, !rect.isEmpty,
                  clip.contains(CGPoint(x: rect.midX, y: rect.midY)) else { continue }
            let title = node.read(kAXTitleAttribute) as? String ?? ""
            let name = title.isEmpty ? node.read(kAXDescriptionAttribute) as? String ?? "" : title
            if markers.contains(name) {
                return Int((rect.midY - bounds.minY) * CGFloat(height) / bounds.height)
            }
            continue
        }
        let viewport = role == kAXScrollAreaRole ? clip.intersection(node.frame ?? clip) : clip
        let children = node.read(kAXVisibleChildrenAttribute) as? [AXUIElement]
            ?? node.read(kAXChildrenAttribute) as? [AXUIElement] ?? []
        pending += children.prefix(800).reversed().map { ($0, viewport) }
    }
    return -1
}

let args = CommandLine.arguments
guard args.count >= 3, let id = CGWindowID(args[1]), let height = Int(args[2]),
      let rows = CGWindowListCopyWindowInfo(.optionIncludingWindow, id) as? [[String: Any]],
      let row = rows.first, let pid = row[kCGWindowOwnerPID as String] as? pid_t,
      let box = row[kCGWindowBounds as String] as? NSDictionary,
      let bounds = CGRect(dictionaryRepresentation: box),
      NSRunningApplication(processIdentifier: pid)?.bundleIdentifier ==
        (args.count == 3 ? "com.apple.TextEdit" : "com.apple.Safari") else { exit(1) }
let app = AXUIElementCreateApplication(pid)
guard let window = app.element(kAXFocusedWindowAttribute), let rect = window.frame,
      rect.insetBy(dx: -2, dy: -2).contains(bounds),
      bounds.insetBy(dx: -2, dy: -2).contains(rect) else { exit(1) }
let focused = app.element(kAXFocusedUIElementAttribute)
let role = focused?.read(kAXRoleAttribute) as? String
let markers = Set(args.dropFirst(3))
let y = markers.isEmpty ? -1 : markerY(markers, in: window, bounds: bounds, height: height)
switch role {
case kAXTextAreaRole: print(y, "editor")
case kAXTextFieldRole, "AXSearchField": print(y, "field")
default: print(y, "other")
}
