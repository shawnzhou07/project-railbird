"""Run tracker.py over the cached frame states and report what it found.

    python scripts/dump_frames.py      # build the cache first
    python scripts/run_tracker.py [cache.json]
"""
import sys, os, json

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from railbird.frame import FrameState
from railbird.tracker import table_sessions, hand_boundaries, build_hands
from railbird.render import render

cache = sys.argv[1] if len(sys.argv) > 1 else "out/frame_states.json"
states = [FrameState.from_dict(d) for d in json.load(open(cache))]
print("%d frames, %d window-reads\n" % (
    len(states), sum(len(f.tables) for f in states)))

sessions = table_sessions(states, video_id="slice-60s")
print("table sessions: %d" % len(sessions))
all_hands = []
for s in sessions:
    obs = s.observations
    bounds = hand_boundaries(obs)
    hands = build_hands(s)
    all_hands.extend(hands)
    print("\n  %s %s  frames %d-%d (%d seen)  -> %d hands" % (
        s.table.pool, s.table.table_no, s.frame_start, s.frame_end,
        len(obs), len(hands)))
    print("    board  " + "".join(str(min(len(o.table.board), 9)) for o in obs))
    print("    button " + "".join(
        "." if o.table.dealer_seat is None else str(o.table.dealer_seat) for o in obs))
    for b in bounds:
        print("    cut @%-4d %s" % (b.frame, "; ".join(dict.fromkeys(b.reasons))))
    for h in hands:
        print("    hand %s f%d-%d %-8s seats=%d board=%-15s pot=%s" % (
            h.hand_id[:8], h.frame_start, h.frame_end, h.validity,
            len(h.seats), " ".join(h.board) or "-", h.pot))

ok = [h for h in all_hands if h.validity == "ok"]
print("\n%d hands total, %d ok, %d partial/invalid" % (
    len(all_hands), len(ok), len(all_hands) - len(ok)))

if all_hands:
    best = max(all_hands, key=lambda h: (len(h.board), len(h.seats)))
    print("\n--- render.py, fullest hand " + "-" * 36)
    print(render(best))
