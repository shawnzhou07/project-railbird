"""What the frames COMPLAINED about, counted per hand -- the cheap half of the
missing-second-card question.

`frame.read_frame` leaves a note whenever a card read does not fit: more than
five board cards (it keeps five and drops the rest), more than two hole cards
at a chair, cards at a chair whose seat could not be read, rank-shaped text
over open felt with no card behind it. Those notes are carried into every hand
record as occlusions with no `breaks` tag, so they are already in the stored
artifacts -- no replay, no video.

They bear directly on whether the hero's missing second card was MISFILED: a
hole card pulled into the board makes six board cards, and `read_frame` then
keeps five and says so. If that note is common, the card was read and thrown
away; if it is absent, nothing was read.

    python scripts/frame_notes_census.py ~/railbird-data/out
"""
import collections
import gzip
import json
import re
import sys
from pathlib import Path


def family(cause):
    c = re.sub(r"\d+", "N", cause or "")
    return re.sub(r": .*", ": ...", c).strip()


def hands(path):
    op = gzip.open if path.suffix == ".gz" else open
    with op(path, "rt", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                yield json.loads(line)


def main(root):
    paths = sorted(p for p in Path(root).glob("*.jsonl")
                   if ".notes." not in p.name)
    if not paths:
        sys.exit(f"no hand artifacts in {root}")
    byname = collections.Counter()
    region = collections.Counter()
    total = 0
    for p in paths:
        for h in hands(p):
            total += 1
            for o in h.get("occlusions") or []:
                if o.get("breaks"):
                    continue          # a judged fault, counted elsewhere
                byname[family(o.get("cause"))] += 1
                region[o.get("region")] += 1
    print(f"{len(paths)} artifacts, {total} hands")
    print("\nwhat the frames reported, in hands (one hand can report several)")
    for k, n in byname.most_common(30):
        print(f"  {str(k)[:70]:<70} {n:6d}")
    print("\nby region")
    for k, n in region.most_common():
        print(f"  {str(k):<16} {n:6d}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "out")
