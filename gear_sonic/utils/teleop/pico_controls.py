"""PICO button chords and nonblocking manager-terminal T/C/S input."""

import math
import os
import select
import sys
import termios
import tty


# How long one side keeps its last valid grip and trigger after it goes stale. A single
# late packet must not open the hand; a real disconnect still goes neutral after this.
# Sticks, clicks and buttons are never held: old motion commands must not be replayed.
# Hardware knob: added on top of the 100 ms receipt-age limit below.
INPUT_HOLD_NS = 150_000_000


def read_controllers(sdk, hold=None, now_ns=0):
    """Read each atomic controller once; absent/stale controllers are neutral.

    With ``hold`` (a dict the caller keeps between calls), a stale side reuses its
    last valid grip and trigger for up to ``INPUT_HOLD_NS``; everything else on that
    side is neutral at once. ``fresh`` is False either way.
    """
    neutral = {
        "primary_button": False,
        "secondary_button": False,
        "grip": 0.0,
        "trigger": 0.0,
        "axis": (0.0, 0.0),
        "axis_click": False,
        "menu_button": False,
    }
    snapshots, healthy = [], []
    for side in ("left", "right"):
        try:
            sample = getattr(sdk, f"get_{side}_controller_snapshot")()
            generation, age = sample["binding_generation"], sample["receipt_age_ns"]
            valid = (
                type(generation) is int
                and generation > 0
                and type(age) is int
                and 0 <= age < 100_000_000
                and all(
                    type(sample[k]) is bool
                    for k in ("primary_button", "secondary_button", "axis_click", "menu_button")
                )
                and len(sample["axis"]) == 2
                and all(math.isfinite(v) for v in (*sample["axis"], sample["grip"], sample["trigger"]))
            )
        except (AttributeError, KeyError, TypeError, ValueError, RuntimeError, OverflowError):
            sample, valid = neutral, False
        if hold is not None:
            if valid:
                hold[side] = (sample, now_ns)
            elif side in hold and now_ns - hold[side][1] < INPUT_HOLD_NS:
                held = hold[side][0]
                sample = {**neutral, "grip": held["grip"], "trigger": held["trigger"]}
            else:
                sample = neutral
        elif not valid:
            sample = neutral
        snapshots.append(sample)
        healthy.append(valid)
    left, right = snapshots
    a, b, x, y = (
        right["primary_button"],
        right["secondary_button"],
        left["primary_button"],
        left["secondary_button"],
    )
    return {
        "buttons": {"a": a, "b": b, "x": x, "y": y, "grip": left["grip"] > 0.5},
        "abxy": (a, b, x, y),
        "fresh": all(healthy),
        "inputs": (left["menu_button"], left["trigger"], right["trigger"], left["grip"], right["grip"]),
        "axes": (*left["axis"], *right["axis"]),
        "clicks": (left["axis_click"], right["axis_click"]),
    }


class ControllerChords:
    """Timed debounce followed by one priority action and mandatory release.

    Grip is the pinch hold, so it is only a modifier: it never starts the
    arbitration window, never blocks rearming, and never changes what a
    face-button chord means. Grip+A and Grip+B need exactly that one face button.
    """

    FACE = ("a", "b", "x", "y")
    BUTTONS = (*FACE, "grip")
    CHORDS = (
        (frozenset("abxy"), "sonic"),
        (frozenset("ax"), "tracking"),
        (frozenset("by"), "freeze"),
        (frozenset("ab"), "locomotion_next"),
        (frozenset("xy"), "locomotion_previous"),
    )
    GRIP_CHORDS = {frozenset("b"): "abort", frozenset("a"): "record"}
    # Stale input shorter than this freezes the resolver; longer cancels the chord
    # and needs a full release. Hardware knob for link dropouts.
    STALE_GRACE_NS = 150_000_000
    # Minimum window left after a short gap: two 40 ms debounce periods.
    RECOVERY_WINDOW_NS = 80_000_000

    def __init__(self):
        self.raw = dict.fromkeys(self.BUTTONS, False)
        self.stable = self.raw.copy()
        self.changed_at = dict.fromkeys(self.BUTTONS, 0)
        self.wait_release = True
        self.neutral_since = None
        self.deadline = None
        self.stale_since = None

    def _cancel(self, now_ns):
        self.wait_release = True
        self.neutral_since = self.deadline = None
        self.raw = dict.fromkeys(self.BUTTONS, False)
        self.stable = self.raw.copy()
        self.changed_at = dict.fromkeys(self.BUTTONS, now_ns)

    def poll(self, buttons, now_ns, *, fresh=True):
        if not fresh:
            if self.stale_since is None:
                self.stale_since = now_ns
            # Gap time is not release time either: the 40 ms release check starts
            # again from fresh input.
            self.neutral_since = None
            if now_ns - self.stale_since < self.STALE_GRACE_NS:
                return None  # short gap: keep state, ignore this frame's buttons
            self._cancel(now_ns)
            return None
        if self.stale_since is not None:
            gap_ns, self.stale_since = now_ns - self.stale_since, None
            if gap_ns >= self.STALE_GRACE_NS:
                # The gap crossed the limit between two frames: same as sustained loss.
                self._cancel(now_ns)
            else:
                # Gap time is not button time: anything not yet confirmed starts its
                # debounce again from this frame.
                self.raw = self.stable.copy()
                # The arbitration window is paused, and stays open long enough to
                # debounce whatever is held when the link returns.
                if self.deadline is not None:
                    self.deadline = max(self.deadline + gap_ns, now_ns + self.RECOVERY_WINDOW_NS)
        raw = {key: bool(buttons.get(key, False)) for key in self.BUTTONS}
        if self.wait_release:
            if any(raw[key] for key in self.FACE):
                self.neutral_since = None
            elif self.neutral_since is None:
                self.neutral_since = now_ns
            elif now_ns - self.neutral_since >= 40_000_000:
                self.wait_release = False
                self.raw = raw
                self.stable = raw.copy()
                self.changed_at = dict.fromkeys(self.BUTTONS, now_ns)
            return None
        for key, value in raw.items():
            if self.raw[key] != value:
                self.raw[key] = value
                self.changed_at[key] = now_ns
            if now_ns - self.changed_at[key] >= 40_000_000:
                self.stable[key] = value
        down = frozenset(key for key in self.FACE if self.stable[key])
        if self.deadline is None and down:
            self.deadline = now_ns + 200_000_000
        if self.deadline is None:
            return None
        candidate = next((action for chord, action in self.CHORDS if chord <= down), None)
        if candidate is None and self.stable["grip"]:
            candidate = self.GRIP_CHORDS.get(down)
        if candidate == "sonic" and not all(raw[key] for key in self.FACE):
            candidate = None  # policy start/stop needs all four down in this frame too
        if candidate == "sonic" or now_ns >= self.deadline:
            self.wait_release = True
            self.neutral_since = self.deadline = None
            return candidate
        return None


class ManagerKeyboard:
    """Read available terminal characters without intercepting SIGINT."""

    def __init__(self, stream=None):
        self.stream = stream or sys.stdin
        self.saved = None
        self.fd = None

    def open(self):
        if self.stream.isatty():
            self.fd = self.stream.fileno()
            self.saved = termios.tcgetattr(self.fd)
            tty.setcbreak(self.fd)

    def poll(self):
        if self.fd is None or not select.select([self.fd], [], [], 0)[0]:
            return []
        # C/S are state-setting commands; repeated characters are idempotent.
        return [c for c in os.read(self.fd, 128).decode(errors="ignore").lower() if c in "tcs"]

    def close(self):
        if self.saved is not None:
            termios.tcsetattr(self.fd, termios.TCSADRAIN, self.saved)
            self.saved = None
