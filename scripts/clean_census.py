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
"""
import collections
import gzip
import json
import re
import sys
from pathlib import Path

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


def main(root):
    paths = sorted(p for p in Path(root).glob("*.jsonl")
                   if ".notes." not in p.name)
    paths += sorted(p for p in Path(root).glob("*.jsonl.gz")
                    if ".notes." not in p.name)
    if not paths:
        sys.exit(f"no hand artifacts in {root}")

    total = old_ok = new_ok = 0
    by_tag = collections.Counter()
    carry = collections.Counter()
    sole = collections.Counter()
    tag_of = {}
    for p in paths:
        for h in hands(p):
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
    main(sys.argv[1] if len(sys.argv) > 1 else "out")
