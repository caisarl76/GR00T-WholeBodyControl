"""Elapsed-time controller arbitration and nonblocking terminal keys."""

import os
from types import SimpleNamespace

import pytest

from gear_sonic.utils.teleop.pico_controls import ControllerChords, ManagerKeyboard, read_controllers


def press(resolver, keys, milliseconds, **kwargs):
    return resolver.poll(dict.fromkeys(keys, True), milliseconds * 1_000_000, **kwargs)


def armed():
    resolver = ControllerChords()
    assert press(resolver, "", 0) is None
    assert press(resolver, "", 39) is None
    assert resolver.wait_release
    assert press(resolver, "", 40) is None
    assert not resolver.wait_release
    return resolver


def test_elapsed_debounce_and_priority_suppresses_subset():
    resolver = armed()
    assert press(resolver, "ax", 50) is None
    assert press(resolver, "ax", 89) is None
    assert resolver.deadline is None
    assert press(resolver, "ax", 90) is None
    assert resolver.deadline == 290_000_000
    assert press(resolver, "abxy", 180) is None
    assert press(resolver, "abxy", 219) is None
    assert press(resolver, "abxy", 220) == "sonic"
    assert press(resolver, "abxy", 500) is None
    assert press(resolver, "ax", 700) is None


@pytest.mark.parametrize(
    "keys,expected",
    [
        (("a", "x"), "tracking"),
        (("grip", "a"), "record"),
        (("grip", "b"), "abort"),
        # Grip is the pinch hold: it must not change what a mode-switch chord means.
        (("grip", "a", "x"), "tracking"),
        (("grip", "b", "y"), "freeze"),
        (("a", "b"), "locomotion_next"),
    ],
)
def test_exact_deadline_priorities_and_requires_full_neutral(keys, expected):
    resolver = armed()
    press(resolver, keys, 50)
    press(resolver, keys, 90)
    assert press(resolver, keys, 289) is None
    assert press(resolver, keys, 290) == expected
    assert press(resolver, "abxy", 310) is None
    assert press(resolver, "", 400) is None
    assert press(resolver, "", 439) is None
    assert resolver.wait_release
    assert press(resolver, "", 440) is None
    assert not resolver.wait_release


def test_bounce_cancels_debounce_without_action():
    resolver = armed()
    press(resolver, "ax", 50)
    press(resolver, "", 70)
    press(resolver, "ax", 80)
    assert press(resolver, "ax", 119) is None
    assert resolver.deadline is None
    press(resolver, "ax", 120)
    assert resolver.deadline == 320_000_000


def test_one_stale_tick_between_fresh_ticks_keeps_the_chord():
    resolver = armed()
    press(resolver, "ax", 50)
    press(resolver, "ax", 90)
    assert press(resolver, "ax", 200, fresh=False) is None
    assert not resolver.wait_release
    assert press(resolver, "ax", 220) is None
    assert press(resolver, "ax", 290) == "tracking"


def test_stale_ticks_ignore_their_button_values():
    resolver = armed()
    press(resolver, "ax", 50)
    press(resolver, "ax", 90)
    # A stale frame is neutral input; it must not count as a release or a press.
    assert press(resolver, "", 200, fresh=False) is None
    assert press(resolver, "abxy", 220, fresh=False) is None
    assert press(resolver, "ax", 290) == "tracking"


def test_sustained_packet_loss_cancels_and_needs_release():
    resolver = armed()
    press(resolver, "ax", 50)
    press(resolver, "ax", 90)
    for ms in range(100, 100 + 150, 10):
        assert press(resolver, "ax", ms, fresh=False) is None
        assert not resolver.wait_release
    assert press(resolver, "ax", 250, fresh=False) is None
    assert resolver.wait_release
    # The chord is still held when the link comes back: no action until a full release.
    assert press(resolver, "ax", 260) is None
    assert press(resolver, "abxy", 2000) is None
    press(resolver, "", 2010)
    press(resolver, "", 2050)
    press(resolver, "abxy", 2060)
    assert press(resolver, "abxy", 2100) == "sonic"


def test_alternating_stale_ticks_do_not_add_up_to_sustained_loss():
    resolver = armed()
    for step, ms in enumerate(range(50, 400, 10)):
        assert press(resolver, "", ms, fresh=step % 2 == 0) is None
    assert not resolver.wait_release


def test_held_grip_does_not_block_policy_stop():
    resolver = armed()
    for ms in range(50, 1001, 10):  # a long pinch hold at the 100 Hz poll rate
        assert press(resolver, ("grip",), ms) is None
    assert not resolver.wait_release
    press(resolver, ("grip", "a", "b", "x", "y"), 1010)
    assert press(resolver, ("grip", "a", "b", "x", "y"), 1050) == "sonic"


def test_grip_held_before_start_does_not_block_policy_stop():
    resolver = ControllerChords()
    press(resolver, ("grip",), 0)
    press(resolver, ("grip",), 40)
    press(resolver, ("grip", "a", "b", "x", "y"), 50)
    assert press(resolver, ("grip", "a", "b", "x", "y"), 90) == "sonic"


def test_grip_first_then_face_button_still_records():
    resolver = armed()
    press(resolver, ("grip",), 50)
    press(resolver, ("grip",), 390)
    press(resolver, ("grip", "a"), 400)
    press(resolver, ("grip", "a"), 440)
    assert press(resolver, ("grip", "a"), 639) is None
    assert press(resolver, ("grip", "a"), 640) == "record"


def test_rearm_needs_only_face_buttons_released():
    resolver = armed()
    press(resolver, ("grip", "a"), 50)
    press(resolver, ("grip", "a"), 90)
    assert press(resolver, ("grip", "a"), 290) == "record"
    press(resolver, ("grip",), 300)
    press(resolver, ("grip",), 340)
    assert not resolver.wait_release
    press(resolver, ("grip", "b"), 350)
    press(resolver, ("grip", "b"), 390)
    assert press(resolver, ("grip", "b"), 590) == "abort"


def test_single_face_button_without_grip_does_nothing():
    resolver = armed()
    press(resolver, "a", 50)
    press(resolver, "a", 90)
    assert press(resolver, "a", 290) is None


def sample(**changes):
    return {
        "binding_generation": 1,
        "receipt_age_ns": 0,
        "primary_button": False,
        "secondary_button": False,
        "axis_click": False,
        "menu_button": False,
        "axis": (0.0, 0.0),
        "grip": 0.0,
        "trigger": 0.0,
        **changes,
    }


@pytest.mark.parametrize(
    "bad",
    [
        None,
        [],
        {},
        sample(receipt_age_ns=100_000_000),
        sample(receipt_age_ns=True),
        sample(grip=float("nan")),
        sample(axis=(1.0,)),
        sample(primary_button=1),
        sample(binding_generation=True),
        sample(grip="bad"),
    ],
)
def test_malformed_side_is_neutral_and_other_side_remains_available(bad):
    sdk = SimpleNamespace(
        get_left_controller_snapshot=lambda: bad, get_right_controller_snapshot=lambda: sample(primary_button=True)
    )
    result = read_controllers(sdk)
    assert not result["fresh"]
    assert result["abxy"] == (True, False, False, False)
    assert result["inputs"] == (False, 0.0, 0.0, 0.0, 0.0)


def test_getter_error_isolated_and_each_atomic_getter_called_once():
    counts = [0, 0]

    def left():
        counts[0] += 1
        raise RuntimeError("disconnected")

    def right():
        counts[1] += 1
        return sample(primary_button=True, receipt_age_ns=99_999_999)

    result = read_controllers(
        SimpleNamespace(get_left_controller_snapshot=left, get_right_controller_snapshot=right)
    )
    assert counts == [1, 1]
    assert result["buttons"]["a"]
    assert not result["fresh"]


def test_keyboard_ignores_o_and_preserves_order_without_blocking():
    read_fd, write_fd = os.pipe()
    try:
        keyboard = ManagerKeyboard()
        keyboard.fd = read_fd
        assert keyboard.poll() == []
        os.write(write_fd, b"OoTCCSs!\xff")
        assert keyboard.poll() == ["t", "c", "c", "s", "s"]
        assert keyboard.poll() == []
    finally:
        os.close(read_fd)
        os.close(write_fd)


def _sdk(left, right):
    return SimpleNamespace(get_left_controller_snapshot=left, get_right_controller_snapshot=right)


def test_one_stale_sample_holds_the_last_hand_input():
    samples = [sample(grip=0.9, trigger=0.7), sample(grip=0.9, trigger=0.7, receipt_age_ns=100_000_000)]
    sdk = _sdk(lambda: samples.pop(0), lambda: sample(trigger=0.4))
    hold = {}
    first = read_controllers(sdk, hold, 0)
    assert first["fresh"] and first["inputs"] == (False, 0.7, 0.4, 0.9, 0.0)
    second = read_controllers(sdk, hold, 20_000_000)
    assert not second["fresh"]  # still reported, so chords and recording see the gap
    assert second["inputs"] == (False, 0.7, 0.4, 0.9, 0.0)  # hand does not open


def test_sustained_stale_side_goes_neutral_after_the_hold_window():
    stale = sample(grip=0.9, trigger=0.7, receipt_age_ns=100_000_000)
    samples = [sample(grip=0.9, trigger=0.7)]
    sdk = _sdk(lambda: samples.pop(0) if samples else stale, lambda: sample(trigger=0.4))
    hold = {}
    read_controllers(sdk, hold, 0)
    assert read_controllers(sdk, hold, 149_000_000)["inputs"][3] == 0.9
    lost = read_controllers(sdk, hold, 150_000_000)
    assert lost["inputs"] == (False, 0.0, 0.4, 0.0, 0.0)  # left neutral, right unaffected
    assert not lost["fresh"]


def test_never_valid_side_has_nothing_to_hold():
    sdk = _sdk(lambda: None, lambda: sample())
    assert read_controllers(sdk, {}, 0)["inputs"] == (False, 0.0, 0.0, 0.0, 0.0)
