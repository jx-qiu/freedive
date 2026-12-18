# Model action reference

These are the commands the model sends to freedive. In the [instruction panel](usage.md), describe what you want in ordinary language. This page helps you read a [run trace](development.md) or change the [prompt and parser](../agent/actions.py).

## Read a turn

Suppose the user asks the agent to search for a file named `notes.txt`. Once the search field has focus, the model can replace its contents and submit the search in a single reply.

```text
press cmd+a
type notes.txt
press enter
```

The model should check subsequent observations for the result before repeating the search. Commands already sent can still run if an earlier action fails. A missed click, for example, can send the next keystroke to the wrong field.

- Each reply allows **up to six commands**, one per line. Use bare arguments. Each line can contain up to 4,096 printable characters.
- The [agent loop](../agent/loop.py) ignores blank lines and standalone periods mixed with commands. Only the end of the reply separates turns.
- A reply containing only a period (`.`) asks for a passive observation. The next turn starts when a display changes, an input fails, or 250 ms elapse. A change during generation is available immediately.
- An empty reply requests the [latest available frames](architecture.md#4-act-while-the-reply-is-arriving) immediately. Both kinds of reply count as turns and leave held inputs in place.
- A syntax error ends the batch. An unavailable target, such as an out-of-bounds point, rejects that action and allows later commands to run. The model gets feedback on a subsequent turn.
- `done` and `stop` must each appear alone in a reply.

## Open apps and type

| Example | Effect |
| --- | --- |
| `open System Settings` | Launch the app or bring it to the foreground. Use an app name, including spaces. Paths and URLs are rejected. |
| `type North "A" team` | Insert the literal text after the first space, including quotes, backslashes and extra spaces. Accepts 1 to 2,000 printable characters. |
| `press enter` | Tap Return. Use this for a line break. |
| `press cmd+shift+z` | Tap a keyboard shortcut. |
| `hold shift+right 300` | Hold a shortcut for 300 milliseconds and release it. |
| `down shift` and `up shift` | Press or release one key. The key can stay down across turns. |

Use `+` between keys. Put modifiers in the order `cmd`, `ctrl`, `option`, `shift`, followed by the main key. A timed `hold` without `cmd` can include up to three main keys.

On the Mac, `hold` presses the input and schedules its release 1 to 5,000 milliseconds later. Other commands can run immediately. For example, these commands move the pointer while W is down.

```text
hold w 3000
delta 100 0
```

Use `up w` to release W early. When timed holds share a key, it stays down until the later deadline. A key pressed with `down` stays down until explicitly released, even if a timed shortcut also uses it.

<details>
<summary>Supported key names</summary>

Use letters `a` through `z`, digits `0` through `9`, function keys `f1` through `f12`, the modifiers above or any of these names.

```text
enter tab space escape backspace forwarddelete
left right up down home end pageup pagedown
minus equal comma period slash backslash semicolon quote backtick [ ]
```

Key names ignore case. The parser also accepts `return`, `esc`, `command`, `control` and `alt` as aliases for `enter`, `escape`, `cmd`, `ctrl` and `option`.

</details>

## Point, scroll and drag

In `click 2 220 90`, **2** selects the second current image. **220** is the distance in pixels from its left edge and **90** is the distance from its top edge. The top-left pixel is `0 0`. Image 1 is the main display. Every other active, unmirrored display gets its own image.

| Example | Effect |
| --- | --- |
| `click 1 220 90` | Left-click the selected point. Use `double` or `right` with the same arguments for a double-click or right-click. |
| `move 1 220 90` | Move the pointer to that point. |
| `delta 0 -40` | Move up relative to the pointer. |
| `scroll 0 120` | Scroll down at the pointer. |
| `hold 1 220 90 left 500` | Hold the left button at that point for half a second. The timed form accepts `left` or `right`. |
| `drag 1 220 90 to 1 400 90` | Drag with the left button. Both endpoints must use the same image number. |
| `down mouse1` and `up mouse1` | Press or release a mouse button. Use `mouse1`, `mouse2` or `mouse3` for left, right or middle. |

`delta` and `scroll` take horizontal and vertical offsets, in that order. Positive values go right and down. If the cursor location is unavailable, use `move` first. Relative gestures follow the last queued destination even if the measured pointer has yet to catch up.

For a drag between displays, move while holding the button. This example drags from image 1 to image 2.

```text
move 1 310 400
down mouse1
move 2 120 200
up mouse1
```

Multiple keys and one mouse button can stay down at once. During a timed button hold, `move` and `delta` drag the pointer. The button releases at the latest position. Use `up mouse1` or `up mouse2` to release it early. Release the button before another click or hold. Opening an app, pausing, locking the desktop or disconnecting cancels timers and releases held inputs.

## Inspect or compare images

| Example | What the next observation includes |
| --- | --- |
| `inspect 2 120 80 320 240` | A close-up of a 320 × 240 region starting at (120, 80) in image 2. The region must fit within the image. |
| `recall 5` | A read-only view saved from turn 5. Only turns listed in the observation are available. |

The regular display numbers stay the same. With two displays, the close-up becomes image 3 and `click 3 20 10` targets a point in that close-up. If both extra views are requested, the past view comes last. Only current images and close-ups accept input.

## Keep notes and retrieve history

These commands work in [task memory](architecture.md#how-long-tasks-fit-in-memory). To create a file on the Mac, the model has to operate an editor or shell through the desktop.

| Example | Effect |
| --- | --- |
| `note The search found one match.` | Save a fact for later. |
| `write query notes` | Create or replace a virtual file called `query`. Use a single word for its name. |
| `append query .txt` | Append literal text without adding a separator. This would produce `notes.txt`. |
| `read query` | Retrieve the contents of the virtual file. |
| `history 10` | Retrieve up to ten recent events in chronological order with their IDs. The count can be 1 through 30. |
| `history 10 341` | Retrieve up to ten events before event 341. |

The agent returns up to 4,096 characters per `read` or `history` command in the next update. Turns with no commands add no events to this history.

## Interpret feedback and finish

The model sees the sampled pointer position when available, such as `cursor 1 220 90`. A line like `held shift mouse1` lists keys and buttons down at sample time, including timed holds. The agent omits `held` when empty. An `input_failed` line names the action and the native error. A `skipped` message means the agent did not send that command.

After the first observation the model sees elapsed milliseconds since the previous observation. Once it sends an input, it also sees time since the latest dispatch and which displays have been sampled since that input. For example, two displays can be at different points in the same action sequence.

```text
168 ms since previous observation.
Last input sent 41 ms ago.
Display 1 sampled after last input.
Display 2 sampled before last input.
```

Images can predate a command, and an app may still be redrawing after receiving it. If the effect is unclear, observe again before repeating the command. After checking the result and releasing held inputs, the model can end the instruction with a standalone reply.

```text
done I found notes.txt in the Documents folder.
```

If the user needs to resolve a blocker, the model can pause with a standalone request for help.

```text
stop The shared folder requires sign-in. Please sign in and choose Resume.
```
