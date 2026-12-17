"""What the "only perfectly good hands count" rule costs, per flag.

DECIDED by the user 2026-12-12: a hand carrying ANY fault counts in no
statistic (tracker.DEMOTES). This reads the stored JSONL artifacts -- no
video, no re-parse, no frame cache -- and reports, per fault, how many hands
it is the reason a hand is not clean. The point is to rank the detectors
worth fixing next, so each fault is counted twice:

  hands        how many hands carry it at all
  SOLE reason  how many hands carry it AND NOTHING ELSE -- fixing one of
               these turns the hand clean on its own, which is what makes a
               flag worth attacking

Validity is recomputed from the stored faults rather than read off
`hand["validity"]`, so an artifact parsed under the old rule is scored under
both and the two are comparable.

    python scripts/clean_census.py ~/railbird-data/out

Given `*.notes.jsonl.gz` files instead of a folder it REPLAYS them, so the
ranking is of the code in the checkout rather than of the parser that wrote
the artifacts. That is the form to reach for after a tracker change:

    python scripts/clean_census.py ~/railbird-data/out/*.notes.jsonl.gz
"""
import collections
import gzip
import json
import re
import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

OLD_DEMOTES = {"record", "actions"}


def family(cost: str) -> str:
    """One fault, one label: strip the seat lists and counts that vary."""
    c = re.sub(r"\d+", "N", cost or "")
    # Collapse the list a fault ends with -- seat numbers, card names --
    # so one fault is one line however many seats it named.
    c = re.sub(r": [NA-Za-z0-9?, ]+$", ": ...", c)
    return c.strip()


def hands(path: Path):
    op = gzip.open if path.suffix == ".gz" else open
    with op(path, "rt", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                yield json.loads(line)


def replayed(path, fps=8.0):
    """Hands as the checkout's own tracker builds them, in artifact shape.

    Through `track`, not `table_sessions` + `build_hands`. `track` also runs
    `stitch.rejoin_within`, the within-recording rejoin, which closes the
    seams `SESSION_GAP_S` opens where the window detector merely lost a table
    for a few seconds. Without it every such seam stays open and both edge
    records keep their begins-before / ends-after fault. Worth 3,991 -> 4,375
    clean on one corpus, and it moved the session-edge faults down the
    ranking (begins-before 3,980 -> 3,650, ends-after 2,302 -> 1,878).

    It was then accused of under-counting -- 4,375 here against 6,912
    `validity = 'ok'` in the database rebuilt from the same notes -- and THAT
    WAS WRONG: the fault was in the pipeline, not in this script. 2,573 of
    those `ok` hands carried a demoting fault, 2,542 of them the button
    audit's, because `_validity` ran inside `_hand` before the audit existed
    to say anything and nothing re-judged the hand afterwards. Fixed in
    `build_hands`. Against the database's FAULT-FREE count, 4,339, this
    script's 4,375 agrees to within 36 hands, and its per-fault ranking
    matches the database's to within 1% on every family.

    The 36 are the one real limit, and it cannot be fixed by another line in
    here: this replays ONE FILE at a time, while a rebuild groups recordings
    into CAPTURES -- 74 into 38 on that corpus -- and `rebuild_capture` joins
    a table across the seam between two files, which a per-file replay cannot
    see. `scripts/check_census.py` is the model for doing it properly: it
    rebuilds to a scratch directory rather than replaying.
    """
    from railbird.replay import load as load_notes
    from railbird.tracker import track

    states, report = load_notes(str(path))
    print(report.summary())
    _, hands = track(states, video_id="census", fps=fps)
    for hand in hands:
        yield hand.to_dict()


def main(args, fps=8.0):
    notes = [Path(a) for a in args if ".notes." in Path(a).name]
    if notes:
        paths, read = notes, lambda p: replayed(p, fps)
    else:
        root = args[0] if args else "out"
        paths = sorted(p for p in Path(root).glob("*.jsonl")
                       if ".notes." not in p.name)
        paths += sorted(p for p in Path(root).glob("*.jsonl.gz")
                        if ".notes." not in p.name)
        read = hands
        if not paths:
            sys.exit(f"no hand artifacts in {root}")

    total = old_ok = new_ok = 0
    by_tag = collections.Counter()
    carry = collections.Counter()
    sole = collections.Counter()
    tag_of = {}
    for p in paths:
        for h in read(p):
            total += 1
            faults = [o for o in (h.get("occlusions") or []) if o.get("breaks")]
            invalid = h.get("validity") == "invalid"
            if invalid:
                continue
            if not any(o["breaks"] in OLD_DEMOTES for o in faults):
                old_ok += 1
            if not faults:
                new_ok += 1
                continue
            fams = {family(o.get("cost")) for o in faults}
            for o in faults:
                by_tag[o["breaks"]] += 1
                tag_of[family(o.get("cost"))] = o["breaks"]
            for f in fams:
                carry[f] += 1
            if len(fams) == 1:
                sole[next(iter(fams))] += 1

    print(f"{len(paths)} artifacts, {total} hands")
    print(f"  clean under the old rule (record/actions demote): {old_ok}"
          f" ({100 * old_ok / total:.1f}%)")
    print(f"  clean under the new rule (any fault demotes):     {new_ok}"
          f" ({100 * new_ok / total:.1f}%)")
    print(f"  hands the new rule removes from every stat:       {old_ok - new_ok}")
    print("\nper fault: hands carrying it / hands where it is the SOLE reason")
    w = max(len(f) for f in carry) if carry else 10
    for f, n in carry.most_common():
        print(f"  {f[:w]:<{w}}  {n:5d}  sole {sole[f]:5d}  [{tag_of.get(f)}]")
    print("\nper tag (fault instances)")
    for tag, n in by_tag.most_common():
        print(f"  {tag:<10} {n:6d}")


if __name__ == "__main__":
    argv = sys.argv[1:]
    rate = 8.0
    if "--fps" in argv:
        i = argv.index("--fps")
        rate = float(argv[i + 1])
        del argv[i:i + 2]
    main([a for a in argv if not a.startswith("--")], rate)
