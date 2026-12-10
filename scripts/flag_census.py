"""Why the hands in a frame-state cache are flagged, counted per hand.

Boundaries and validity are tracker-only, so this re-runs the tracker over a
cache rather than the video: a change to hand_boundaries can be measured in
seconds instead of a full parse, and two revisions can be compared on the same
frames.

    python scripts/flag_census.py out/<video>.notes.jsonl.gz --fps 8

Takes either a parse's per-frame notes -- which every artifact in `out/` has
beside it, so every recording is measurable without going near the video --
or a `dump_frames.py` cache:

    python scripts/dump_frames.py              # only needed for a new video
    python scripts/flag_census.py [cache.json] [--fps 8]

Counted per HAND, so one fault reporting itself on four hundred frames counts
once (docs/stats.md section 9 counts the same way).
"""
import sys, os, json, statistics

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from railbird.frame import FrameState
from railbird.replay import load as load_notes
from railbird.tracker import BREAKS, table_sessions, build_hands
from railbird.db.stats import positions

args = [a for a in sys.argv[1:] if not a.startswith("--")]
fps = 8.0
if "--fps" in sys.argv:
    fps = float(sys.argv[sys.argv.index("--fps") + 1])
cache = args[0] if args else "out/frame_states.json"

if ".notes.jsonl" in cache:
    states, report = load_notes(cache)
    # What the file turned out to hold, before any number off it is read: a
    # notes file was written by whatever the dataclasses looked like that day.
    print(report.summary())
else:
    states = [FrameState.from_dict(d) for d in json.load(open(cache))]
sessions = table_sessions(states, video_id="census", fps=fps)
hands = []
for s in sessions:
    hands.extend(build_hands(s, fps=fps))

print("%d frames, %d table sessions, %d hands at %g fps"
      % (len(states), len(sessions), len(hands), fps))
if not hands:
    sys.exit(0)

ok = [h for h in hands if h.validity == "ok"]
print("  %d ok (%.0f%%), %d partial, %d invalid"
      % (len(ok), 100 * len(ok) / len(hands),
         sum(1 for h in hands if h.validity == "partial"),
         sum(1 for h in hands if h.validity == "invalid")))

print("\nhands by what the fault BREAKS")
for tag in BREAKS:
    n = sum(1 for h in hands
            if any(o.breaks == tag for o in h.occlusions))
    print("  %-9s %4d  %3.0f%%" % (tag, n, 100 * n / len(hands)))

print("\nfaults, most common first")
causes = {}
for h in hands:
    for o in h.occlusions:
        # Every judged fault carries a `breaks` tag; the per-frame occlusions
        # the frames reported do not, and are not what this counts.
        if o.breaks and o.cost:
            # The seat list is part of the message; the fault is not.
            causes.setdefault(o.cost.split(":")[0], set()).add(h.hand_id)
for cost, ids in sorted(causes.items(), key=lambda kv: -len(kv[1])):
    print("  %4d  %3.0f%%  %s" % (len(ids), 100 * len(ids) / len(hands), cost))

# The boundary double-fire, by its signature (docs/stats.md section 10): a
# record that witnessed no action at all, and the pair of records sharing one
# button that the positions audit refuses because of it.
silent = [h for h in hands
          if not [a for a in h.actions if a.kind not in ("post", "ante")]]
print("\nrecords that witnessed no action: %d (%.0f%%)"
      % (len(silent), 100 * len(silent) / len(hands)))
if silent:
    spans = sorted((h.frame_end - h.frame_start + 1) / fps for h in silent)
    print("  duration median %.1fs, longest %.1fs; %d with no board"
          % (statistics.median(spans), spans[-1],
             sum(1 for h in silent if not h.board)))

flagged = [h for h in hands if any(o.breaks == "position" for o in h.occlusions)]
placed = [h for h in hands if any(v is not None for v in positions(h).values())]
print("button audit refuses %d of %d hands; %d are positioned"
      % (len(flagged), len(hands), len(placed)))
