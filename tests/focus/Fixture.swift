import AppKit
import WebKit

private final class TestWindow: NSWindow {
    override var canBecomeKey: Bool { true }
    override func constrainFrameRect(_ frame: NSRect, to screen: NSScreen?) -> NSRect { frame }
}

// Two genuine AppKit editors in the same process. Report their stored text
// independently of the event sender and without changing key windows here.
private func editors(_ app: NSApplication) {
    let windows = [0, 1].map { n in
        let rect = NSRect(x: -12000 + 600 * n, y: -12000, width: 400, height: 260)
        let window = TestWindow(contentRect: rect, styleMask: .borderless, backing: .buffered, defer: false)
        let field = NSTextView(frame: window.contentView!.bounds)
        window.contentView = field
        window.makeFirstResponder(field)
        window.orderBack(nil)
        return window
    }
    // Let WindowServer register both windows before the parent looks them up.
    RunLoop.current.run(until: Date(timeIntervalSinceNow: 0.15))
    print("editors", windows[0].windowNumber, windows[1].windowNumber)
    let end = Date(timeIntervalSinceNow: 15)
    var last = ""
    while Date() < end {
        if let event = app.nextEvent(matching: .any, until: Date(timeIntervalSinceNow: 0.01),
                                     inMode: .default, dequeue: true) { app.sendEvent(event) }
        let text = windows.map { ($0.contentView as! NSTextView).string }
        let state = "A=\(text[0]) B=\(text[1]) active=\(app.isActive)"
        if last != state { print(state); last = state }
    }
}

private final class Reporter: NSObject, WKScriptMessageHandler {
    var ready = false
    var clicks = 0
    func userContentController(_ controller: WKUserContentController, didReceive message: WKScriptMessage) {
        guard let body = message.body as? String else { return }
        if body == "ready" { ready = true }
        if body.hasPrefix("click ") { clicks += 1 }
        print("web", body)
    }
}

// Run in a separate process. No Dock icon, no app activation, no on-screen window.
func fixture(twoWindows: Bool = false) {
    setbuf(stdout, nil)
    let app = NSApplication.shared
    guard app.activationPolicy() == .prohibited || app.setActivationPolicy(.prohibited) else { exit(2) }
    if twoWindows { return editors(app) }
    // Like a document app, route Cmd+A to the current first responder.
    let menu = NSMenu()
    menu.addItem(withTitle: "Fixture", action: nil, keyEquivalent: "").submenu = NSMenu()
    let edit = NSMenu(title: "Edit")
    menu.addItem(withTitle: "Edit", action: nil, keyEquivalent: "").submenu = edit
    edit.addItem(withTitle: "Select All", action: #selector(NSText.selectAll(_:)), keyEquivalent: "a")
    app.mainMenu = menu
    let window = TestWindow(contentRect: NSRect(x: -12000, y: -12000, width: 400, height: 260),
                            styleMask: .borderless, backing: .buffered, defer: false)
    window.isReleasedWhenClosed = false
    let config = WKWebViewConfiguration()
    let reporter = Reporter()
    config.userContentController.add(reporter, name: "probe")
    let web = WKWebView(frame: window.contentView!.bounds, configuration: config)
    window.contentView = web
    window.makeFirstResponder(web)
    window.orderBack(nil)
    web.loadHTMLString("""
        <style>body { margin: 0 }</style>
        <canvas tabindex="-1" width="400" height="260"></canvas>
        <input style="position:absolute;top:0;left:0">
        <script>
        function log(s) { window.webkit.messageHandlers.probe.postMessage(s) }
        for (const type of ['focus','blur','pointerdown','pointerup','click']) {
          window.addEventListener(type, e => log(type + ' focused=' + document.hasFocus()
            + ' trusted=' + e.isTrusted + ' target=' + e.target.nodeName))
        }
        const field = document.querySelector('input')
        const canvas = document.querySelector('canvas')
        canvas.onclick = () => field.focus()
        field.oninput = () => log('input ' + field.value)
        field.onkeydown = e => {
          if (e.key !== 'Enter') return
          log('enter ' + field.value)
          canvas.focus()
        }
        // A canvas can consume printable keys without a text field or input events.
        let typed = ''
        const down = [], up = []
        canvas.onkeydown = e => {
          e.preventDefault()
          if (e.key.length === 1) {
            typed += e.key
            down.push(e.code)
          } else if (e.key === 'Enter') {
            log('canvas ' + typed + ' distinct=' + (new Set(down).size > 1)
                + ' paired=' + (down.join() === up.join()))
          }
        }
        canvas.onkeyup = e => { if (e.key.length === 1) up.push(e.code) }
        window.addEventListener('wheel', e => log('wheel ' + e.deltaY), {passive: false})
        log('ready')
        </script>
        """, baseURL: nil)
    let end = Date(timeIntervalSinceNow: 23)
    var reported = false
    var last = ""
    while Date() < end {
        autoreleasepool {
            if let event = app.nextEvent(matching: .any, until: Date(timeIntervalSinceNow: 0.01),
                                         inMode: .default, dequeue: true) {
                if event.type == .appKitDefined { print("appkit", event.subtype.rawValue) }
                if (event.type == .leftMouseDown || event.type == .leftMouseUp) && event.windowNumber == window.windowNumber {
                    print("mouse", event.type.rawValue, event.windowNumber, event.locationInWindow)
                }
                if event.type == .keyDown && event.modifierFlags.contains(.command) { print("command key down") }
                app.sendEvent(event)
            }
            let state = "active=\(app.isActive) key=\(window.isKeyWindow) clicks=\(reporter.clicks)"
            if state != last { print("state", state); last = state }
            if reporter.ready && !reported {
                reported = true
                print("target", getpid(), window.windowNumber)
            }
        }
    }
}
