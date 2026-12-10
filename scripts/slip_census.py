"""How many unreconciled hands are a pot caption that lost its decimal point?

This one needs no video and no frame cache: it reads the JSONL artifacts, and
every hand already carries its pot target, its dead money and every seat's
commitment, which is all the arithmetic takes.

    python scripts/slip_census.py DATA/out/*.jsonl

A hand that failed the check is counted as a decimal slip when the caption
divided by ten or a hundred lands within POT_SLACK of what the stacks sum to
-- the test `commitments._decimal_slip` applies. The stored `gap` is the one
the parser recorded, so `target - gap` is what the stacks witnessed at the
time, whatever accounting that build used.

Reported separately from the rest because the two have different fixes: a
slipped caption is recoverable by agreement between two channels, and an
overshoot of four big blinds is a misread stack and is not.
"""
import sys, os, json, glob, statistics

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from railbird import commitments as C
from railbird.model import Hand

paths = []
for a in sys.argv[1:]:
    paths.extend(sorted(glob.glob(a)))
if not paths:
    sys.exit(__doc__)

clean = testable = ok = slip = 0
slips, overshoot, undershoot = [], [], []
for path in paths:
    with open(path) as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            h = Hand.from_dict(json.loads(line))
            if h.validity != "ok":
                continue
            clean += 1
            c = h.commitments
            if c is None or c.gap is None or c.pot_target is None:
                continue
            testable += 1
            if c.trusted:
                ok += 1
                continue
            witnessed = c.pot_target - c.gap
            if C._decimal_slip(c.pot_target, witnessed,
                               c.pot_base or c.dead) is not None:
                slip += 1
                slips.append(c.pot_target)
            elif c.gap < 0:
                overshoot.append(-c.gap)
            else:
                undershoot.append(c.gap)

print("%d files, %d clean hands, %d with a gap to check" %
      (len(paths), clean, testable))
if not testable:
    sys.exit(0)
print("  reconciled                  %4d  %3.0f%%" %
      (ok, 100 * ok / testable))
print("  caption lost a decimal      %4d  %3.0f%%   (median caption %.1f BB)" %
      (slip, 100 * slip / testable,
       statistics.median(slips) if slips else 0))
for name, xs in (("overshoot (stacks high)", overshoot),
                 ("undershoot (stacks low)", undershoot)):
    if xs:
        print("  %-26s  %4d  %3.0f%%   (median %.2f BB, %d over 4 BB)" %
              (name, len(xs), 100 * len(xs) / testable,
               statistics.median(xs), sum(1 for x in xs if x > 4)))
