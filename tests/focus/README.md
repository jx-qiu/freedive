# Background focus experiment

This probe links the production executor, focus manager and Quartz event poster. The default test targets a separate off-screen child process. It never activates an app through WindowServer or intercepts user input.

## Reproduce the WebKit experiment

From the repository root, build the native client with `make client` if needed. Then run the following from a terminal with Accessibility access.

```sh
sh tests/focus/build.sh
.build/focus-probe
```

The first three trials isolate the effect of activation and window selection. The fourth runs the native executor on a worker queue. Only window discovery is substituted for the off-screen fixture. WebKit checks text entry and Cmd+A replacement in a regular field, then switches focus to a canvas on Return. The canvas accepts single-character keys and checks that `type /Ab z1` produces the expected string, distinct physical key codes and matching key-down and key-up events. The test also checks scrolling and AppKit focus cleanup.

| Trial | AppKit behavior | Trusted canvas clicks |
| --- | --- | ---: |
| Ordinary background click | App remained inactive | 0 |
| Synthetic activation and click | The click made the window key | 0 |
| Activation and window selection | Window became key without a page click | 0 |
| Native executor click | The page received the intended click | 1 |

A change in the system foreground or keyboard owner aborts the test. Pointer movement is reported separately. The experiment samples process ownership and watches application activation notifications. It cannot prove that every physical keystroke was delivered.

## Reproduce the two-window AppKit experiment

After building the probe, run `.build/focus-probe --two-windows`. The child creates two off-screen text editors in the same process. The probe lists A first throughout and alternates ten times between clicking A and typing `a`, then clicking B and typing `b`. Each click is immediately followed by typing. The child reports the text stored in each editor.

The probe also makes the first ownership check during cleanup return no result. A second cleanup with normal ownership checks must deactivate the child. The probe checks both editors’ final contents and the child's activation state.

## Opt-in live trial

This mode requires Screen Recording access as well. Use a safe, stationary control in a separate background app. Supply an externally inspected, shadow-free PNG of that exact window, taken with `screencapture -x -o -l WINDOW REFERENCE_PNG`. Coordinates are points from its top left.

```text
.build/focus-probe MODE PID WINDOW BUNDLE LOCAL_X LOCAL_Y REFERENCE_PNG
```

| Mode | Operation |
| --- | --- |
| `--inspect` | Check the target and desktop without posting events |
| `--focus` | Temporarily synthesize application activation |
| `--click` | Add one coordinate click to activation |
| `--key` | Activate locally and select the key window |
| `--key-click` | Activate locally, select the key window, then send one coordinate click |

The live probe waits for a quiet interval, compares a 180 × 80 point crop around the target against the reference, checks the foreground window and stacking order at each stage, and samples the system foreground and keyboard owners. It does not retry a click. A nonzero exit can occur after dispatch, so inspect the outcome before another trial.

In the original manual prototype trial on this Mac, Safari's local `AXFrontmost` flag changed from false to true and back in both click trials. Activation alone left the editor open. With key-window selection, the same coordinate click advanced to the next dialog. The successful trial recorded 254 samples without a foreground owner, keyboard owner or pointer change. The foreground window and stacking checks passed.

## Limits

The [CUA window selection records](https://github.com/trycua/cua/blob/2afa50dc61564ebc4ea2c7cdb273303c52044c7b/libs/cua-driver/rust/crates/platform-macos/src/input/skylight.rs#L1371-L1384) appear in AppKit as a mouse down/up pair with NaN coordinates. The fixture observed zero DOM clicks from selection alone. Other controls may treat these records differently. Both these records and the system owner queries depend on private macOS interfaces.

The probe detects changes and stops further actions. It cannot prevent a target app from activating itself, guarantee uninterrupted simultaneous typing, or undo a click sent just before a focus change. Synthetic deactivation is skipped if the user has taken over the target. The test delays exist only to observe the experiment.
