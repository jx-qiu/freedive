// Foreground benchmark only. Report the visible fixture boundary and kind
// of focused field. Labels and field contents stay in this process.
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

// Require a test button or checkbox inside the active tab's web area.
func page(_ markers: Set<String>, in window: AXUIElement, bounds: CGRect) -> CGRect? {
    var pending = [(window, bounds, Optional<CGRect>.none)]
    for _ in 0..<800 {
        guard let (node, clip, webArea) = pending.popLast() else { break }
        let role = node.read(kAXRoleAttribute) as? String
        if role == kAXButtonRole || role == kAXCheckBoxRole {
            guard let webArea, node.read(kAXEnabledAttribute) as? Bool != false, let rect = node.frame, !rect.isEmpty,
                  clip.contains(CGPoint(x: rect.midX, y: rect.midY)) else { continue }
            let title = node.read(kAXTitleAttribute) as? String ?? ""
            let name = title.isEmpty ? node.read(kAXDescriptionAttribute) as? String ?? "" : title
            if markers.contains(name) { return webArea }
            continue
        }
        var viewport = clip
        var page = webArea
        if role == "AXWebArea" {
            guard let frame = node.frame else { continue }
            viewport = clip.intersection(frame)
            page = viewport
        } else if role == kAXScrollAreaRole, let frame = node.frame {
            viewport = clip.intersection(frame)
        }
        let children = node.read(kAXVisibleChildrenAttribute) as? [AXUIElement]
            ?? node.read(kAXChildrenAttribute) as? [AXUIElement] ?? []
        pending += children.prefix(800).reversed().map { ($0, viewport, page) }
    }
    return nil
}

func rect(_ row: [String: Any]) -> CGRect? {
    guard let box = row[kCGWindowBounds as String] as? NSDictionary else { return nil }
    return CGRect(dictionaryRepresentation: box)
}

func edges(_ rect: CGRect) -> [CGFloat] { [rect.minX, rect.minY, rect.maxX, rect.maxY] }

func report(_ data: Any) -> Never {
    FileHandle.standardOutput.write(try! JSONSerialization.data(withJSONObject: data))
    exit(0)
}

let args = CommandLine.arguments
guard args.count >= 2 else { exit(1) }
let inventory = args[1] == "inventory"
guard let rows = CGWindowListCopyWindowInfo(inventory ? .optionAll : .optionOnScreenOnly,
                                            kCGNullWindowID) as? [[String: Any]] else { exit(1) }
let front = NSWorkspace.shared.frontmostApplication
if inventory {
    guard front?.bundleIdentifier == "com.apple.Safari" else { exit(1) }
    report(rows.compactMap { $0[kCGWindowNumber as String] as? CGWindowID })
}
if args[1] == "activate" {
    // The harness creates a new TextEdit process for each scratch document.
    // Resolve its exact instance rather than opening a user's existing editor.
    guard args.count == 3, let id = CGWindowID(args[2]),
          let row = rows.first(where: { $0[kCGWindowNumber as String] as? CGWindowID == id }),
          let pid = row[kCGWindowOwnerPID as String] as? pid_t,
          let app = NSRunningApplication(processIdentifier: pid),
          ["com.apple.TextEdit", "com.apple.Safari"].contains(app.bundleIdentifier ?? ""),
          app.isActive || app.activate() else { exit(1) }
    report([id])
}

guard let pid = front?.processIdentifier,
      let i = rows.firstIndex(where: {
          $0[kCGWindowOwnerPID as String] as? pid_t == pid &&
          $0[kCGWindowLayer as String] as? Int == 0 &&
          ($0[kCGWindowAlpha as String] as? CGFloat ?? 1) > 0
      }), let id = rows[i][kCGWindowNumber as String] as? CGWindowID,
      let bounds = rect(rows[i]) else { exit(1) }
let app = AXUIElementCreateApplication(pid)
guard let window = app.element(kAXFocusedWindowAttribute), let focusedRect = window.frame,
      focusedRect.insetBy(dx: -2, dy: -2).contains(bounds),
      bounds.insetBy(dx: -2, dy: -2).contains(focusedRect) else { exit(1) }

let focused = app.element(kAXFocusedUIElementAttribute)
let role = focused?.read(kAXRoleAttribute) as? String
let focus: String
switch role {
case kAXTextAreaRole: focus = "editor"
case kAXTextFieldRole, "AXSearchField": focus = "field"
default: focus = "other"
}
var content = bounds
switch front?.bundleIdentifier {
case "com.apple.Safari":
    guard args[1] == "safari" || args[1] == "check" else { exit(1) }
    if args.count > 2 {
        guard let clip = page(Set(args.dropFirst(2)), in: window, bounds: bounds) else { exit(2) }
        content = clip
    }
case "com.apple.TextEdit":
    if args[1] == "document" {
        guard args.count == 3, let title = rows[i][kCGWindowName as String] as? String,
              title == args[2] || title == (args[2] as NSString).deletingPathExtension else { exit(1) }
    } else if args[1] != "check" { exit(1) }
    guard focus == "editor", let editor = focused?.frame else { exit(1) }
    content = bounds.intersection(editor).intersection(
        CGRect(x: bounds.minX, y: bounds.minY + 75, width: bounds.width, height: bounds.height - 75))
default: exit(1)
}
guard !content.isEmpty else { exit(1) }
// Global HID input can land on a menu or overlay above the fixture.
let covers = rows[..<i].compactMap { row -> [CGFloat]? in
    guard let frame = rect(row), frame.intersects(content),
          (row[kCGWindowAlpha as String] as? CGFloat ?? 1) > 0 else { return nil }
    return edges(frame)
}
report(["id": id, "content": edges(content), "focus": focus, "covers": covers])
