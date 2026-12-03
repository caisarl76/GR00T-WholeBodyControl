"""read_planner_token: only a fresh, finite 64-D token_state is accepted."""

import numpy as np

from gear_sonic.scripts.run_vla_inference import read_planner_token


class FakeSub:
    def __init__(self, msgs):
        self.msgs = list(msgs)

    def get_msg(self):
        return self.msgs.pop(0) if self.msgs else None


def test_skips_bad_messages_then_returns_token():
    good = np.arange(64, dtype=np.float64)
    bad_nan = np.full(64, np.nan)
    sub = FakeSub([None, {}, {"token_state": []}, {"token_state": bad_nan}, {"token_state": good}])
    token = read_planner_token(sub, timeout_s=1.0)
    assert token.dtype == np.float32 and np.array_equal(token, good)


def test_returns_none_when_no_token_arrives():
    assert read_planner_token(FakeSub([]), timeout_s=0.05) is None
