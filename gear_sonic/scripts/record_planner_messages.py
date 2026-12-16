"""Passive recorder of what the bridge publishes to the deploy (the deploy subscribes to the same PUB).

    record_planner_messages.py --out <jsonl> [--port 5556]

Connects a SUB to tcp://127.0.0.1:<port> (loopback only) and writes one JSON line per message:
{"t": monotonic receive time, "topic": planner|command|manager_state, + upper_body_position / start / stop / mode
when present}. `t` uses the same clock as the adapter and feedback logs, so the step gate can line them up
(`eval_adapter_sim_gates.py step --received-log`). Start it before the bridge; stop with Ctrl+C or SIGTERM.
"""

import argparse
import json
import signal
import time

from gear_sonic.utils.teleop.xr_upperbody_bridge import unpack_bridge_message

TOPICS = ("planner", "command", "manager_state")
KEEP = ("upper_body_position", "start", "stop", "mode")


def record_one(raw: bytes, t: float) -> dict:
    topic = next((name for name in TOPICS if raw.startswith(name.encode())), None)
    if topic is None:
        return {"t": t, "topic": "unknown"}
    try:
        d = unpack_bridge_message(raw, topic=topic)
    except Exception as e:  # keep the line so a gap in the log is never silent
        return {"t": t, "topic": topic, "error": repr(e)}
    return {"t": t, "topic": topic, **{k: v.tolist() for k, v in d.items() if k in KEEP}}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--port", type=int, default=5556, help="bridge PUB port on 127.0.0.1")
    args = ap.parse_args(argv)
    import zmq

    signal.signal(signal.SIGTERM, signal.default_int_handler)
    ctx = zmq.Context()
    sub = ctx.socket(zmq.SUB)
    sub.setsockopt_string(zmq.SUBSCRIBE, "")
    sub.connect(f"tcp://127.0.0.1:{args.port}")
    try:
        with open(args.out, "w", buffering=1) as f:
            while True:
                raw = sub.recv()
                f.write(json.dumps(record_one(raw, time.monotonic())) + "\n")
    except KeyboardInterrupt:
        pass
    finally:
        sub.close(linger=0)
        ctx.term()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
