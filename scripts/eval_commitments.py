"""Does the commitment channel reconcile with the pot, and what changed?

The one gate on every money-derived statistic is `commitments.trusted`, and
docs/stats.md section 9 counts it refusing 51 of 68 clean hands. This re-runs
the channel over a `dump_frames.py` cache, twice -- once as the code now
stands, once with the deal locator disabled, which is exactly the accounting
the module had before -- and reports what moved.

    python scripts/eval_commitments.py DATA/out/*.notes.jsonl.gz [--fps 8]
    python scripts/eval_commitments.py out/frame_states.json [--fps 8]

Either a per-parse notes file (`railbird.replay`, the whole corpus at the cost
of a gunzip and no video) or a `dump_frames.py` cache. Several files are read
as one corpus, each as its own video.

Per HAND, over clean (`validity == "ok"`) hands only, which is the population
section 9 counted.
"""
import sys, os, json, glob, statistics

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from railbird import commitments as C
from railbird import replay
from railbird.frame import FrameState
from railbird.tracker import table_sessions, build_hands
from railbird.db import stats as S
from railbird.db import ladder as L

argv = sys.argv[1:]
fps = 8.0
if "--fps" in argv:
    i = argv.index("--fps")
    fps = float(argv[i + 1])
    del argv[i:i + 2]
args = [a for a in argv if not a.startswith("--")]
paths = []
for a in (args or ["out/frame_states.json"]):
    paths.extend(sorted(glob.glob(a)) or [a])

corpus = []
for path in paths:
    if path.endswith(".notes.jsonl.gz") or path.endswith(".jsonl"):
        states, rep = replay.load(replay.notes_path(path))
        print(rep.summary())
    else:
        states = [FrameState.from_dict(d) for d in json.load(open(path))]
        print("%s: %d frames" % (path, len(states)))
    corpus.append((os.path.basename(path).split(".")[0], states))


def hands_now():
    out = []
    for video_id, states in corpus:
        for s in table_sessions(states, video_id=video_id, fps=fps):
            out.extend(build_hands(s, fps=fps))
    return out


def ladder_flags(hands):
    """How many (hand, player) rows carry an RFI or 3bet flag -- the stats the
    gate actually blocks, as opposed to the gate itself."""
    n = 0
    for h in hands:
        for row in S.rows(h):
            if any(row.get(f) is not None for f in L.FLAGS):
                n += 1
    return n


def report(name, hands):
    clean = [h for h in hands if h.validity == "ok"]
    if hands and not clean:
        # Better a labelled number than none: a frame source that flags every
        # hand still says whether the money reconciles.
        print("\n(no hand came back clean; counting every hand instead)")
        clean = hands
    testable = [h for h in clean
                if h.commitments is not None and h.commitments.gap is not None]
    ok = [h for h in testable if h.commitments.trusted]
    gaps = [h.commitments.gap for h in testable]
    print("\n%s" % name)
    print("  %d hands, %d clean, %d with a gap to check" %
          (len(hands), len(clean), len(testable)))
    if testable:
        print("  reconciled  %d/%d = %.1f%%" %
              (len(ok), len(testable), 100 * len(ok) / len(testable)))
        print("  gap: median %+.2f BB, |gap| median %.2f BB, %d over, %d under"
              % (statistics.median(gaps),
                 statistics.median([abs(g) for g in gaps]),
                 sum(1 for g in gaps if g < -C.POT_SLACK),
                 sum(1 for g in gaps if g > C.POT_SLACK)))
    if testable:
        located = [h for h in testable
                   if h.commitments.deal_frame is not None]
        dropped = [h.commitments.pre_deal_frames for h in located]
        print("  deal located on %d/%d, and %d of those had frames before it "
              "(median %g, max %g)"
              % (len(located), len(testable), sum(1 for d in dropped if d),
                 statistics.median(dropped) if dropped else 0,
                 max(dropped) if dropped else 0))
    print("  repaired: %d by dropping an uncorroborated opening read, "
          "%d by putting a decimal point back"
          % (sum(1 for h in testable if h.commitments.opening_repaired
                 is not None),
             sum(1 for h in testable if h.commitments.pot_slip)))
    print("  ladder rows with a flag: %d" % ladder_flags(hands))
    return {h.hand_id: h.commitments.trusted for h in testable}


new = report("as the code stands (deal located, base read off the caption)",
             hands_now())

_real = C.deal_index
C.deal_index = lambda *a, **k: None
try:
    old = report("before (whole span, dead money assumed)", hands_now())
finally:
    C.deal_index = _real

gained = [k for k, v in new.items() if v and not old.get(k)]
lost = [k for k, v in new.items() if not v and old.get(k)]
print("\n%d hands reconcile that did not, %d stopped reconciling" %
      (len(gained), len(lost)))
for k in lost:
    print("  lost: %s" % k)
