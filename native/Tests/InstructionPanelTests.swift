import AppKit
import Testing
@testable import SkydiveClient

/// Exercise the real AppKit fields, but never order the window onto the desktop.
@MainActor
private final class InvisiblePanel: InstructionPanel {
    var orders: [String] = []
    override func makeKeyAndOrderFront(_ sender: Any?) { orders.append("initial") }
    override func orderFrontRegardless() { orders.append("background") }
    override func orderOut(_ sender: Any?) { orders.append("hidden") }
}

@MainActor
struct InstructionPanelTests {
    @Test func multilinePasteStartsOneInstructionOnlyOnReturn() throws {
        _ = NSApplication.shared
        var replies: [String] = []
        let panel = InvisiblePanel { replies.append($0) }
        panel.present(InstructionPrompt(message: "Go", initial: true, canResume: false, session: "paste"))
        panel.layoutIfNeeded()
        let editor = try #require(panel.field.currentEditor() as? NSTextView)
        let board = NSPasteboard.withUniqueName()
        defer { board.releaseGlobally() }
        let command = "Read the title\n\nThen check the date.\n第二行"
        board.setString(command + "\n", forType: .string)
        #expect(editor.readSelection(from: board))
        #expect(replies.isEmpty)
        #expect(editor.string == command + "\n")
        #expect(panel.actionButton.isEnabled)
        editor.insertNewline(nil)
        #expect(replies == [command])
        #expect(panel.orders == ["initial", "hidden"])
    }

    @Test func promptAndSubmission() throws {
        _ = NSApplication.shared
        let request = #"{"message":"Go","session":"123","initial":true,"canResume":false}"#
        let prompt = try JSONDecoder().decode(InstructionPrompt.self, from: Data(request.utf8))
        var replies: [String] = []
        let panel = InvisiblePanel { replies.append($0) }
        #expect(panel.styleMask.contains(.nonactivatingPanel))
        panel.present(prompt)
        panel.layoutIfNeeded()
        #expect(panel.orders == ["initial"])
        #expect(panel.field.frame.width > 350)
        #expect(panel.message.enclosingScrollView!.frame.height > 10)
        #expect(panel.actionButton.title == "Send")
        #expect(!panel.actionButton.isEnabled)
        panel.field.stringValue = "   "
        panel.sendInstruction()
        #expect(replies.isEmpty)

        panel.field.stringValue = "  打开 \"File\"  "
        panel.sendInstruction()
        panel.sendInstruction()
        #expect(panel.orders == ["initial", "hidden"])
        #expect(panel.field.stringValue.isEmpty)
        #expect(replies == ["打开 \"File\""])

        let next = InstructionPrompt(message: String(repeating: "Paused\n", count: 100),
                                     initial: false, canResume: true, session: "123")
        panel.present(next)
        panel.layoutIfNeeded()
        #expect(panel.message.string == next.message)
        #expect(panel.message.isSelectable && !panel.message.isEditable)
        #expect(panel.message.enclosingScrollView!.frame.height < 200)
        #expect(panel.orders.last == "background")
        #expect(panel.actionButton.title == "Resume")
        #expect(panel.actionButton.isEnabled)
        panel.actionButton.performClick(nil)
        panel.present(next)
        panel.close()
        #expect(panel.orders.suffix(4) == ["background", "hidden", "background", "hidden"])
        #expect(replies.suffix(2) == ["/resume", "/quit"])
    }

    @Test func pausedEditingSwitchesBetweenResumeAndSend() throws {
        _ = NSApplication.shared
        var replies: [String] = []
        let panel = InvisiblePanel { replies.append($0) }
        panel.present(InstructionPrompt(message: "Paused", initial: false, canResume: true, session: "job"))
        panel.makeFirstResponder(panel.field)
        let editor = try #require(panel.field.currentEditor() as? NSTextView)
        editor.insertText("a", replacementRange: editor.selectedRange())
        #expect(panel.actionButton.title == "Send")
        editor.deleteBackward(nil)
        #expect(panel.actionButton.title == "Resume")
        editor.insertText("Read it again", replacementRange: editor.selectedRange())
        editor.insertNewline(nil)
        #expect(replies == ["Read it again"])
        panel.present(InstructionPrompt(message: "Finished", initial: false, canResume: false, session: "job"))
        #expect(panel.actionButton.title == "Send")
        #expect(!panel.actionButton.isEnabled)
        panel.sendInstruction()
        #expect(replies == ["Read it again"])
    }

    @Test func repliesAreOneLineOfJSON() throws {
        for reply in ["ready", "Text \"example\"\n第二行", "/resume", "/quit"] {
            let data = try InstructionPanel.line(reply)
            #expect(data.last == 10)
            #expect(!data.dropLast().contains(10))
            #expect(try JSONDecoder().decode(String.self, from: data) == reply)
        }
    }
}
