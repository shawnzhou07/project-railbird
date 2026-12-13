"""Why 1263 hands lose their button to the audit, and to which shape.

The button audit (`tracker._audit_buttons`) is now the top of the sole-reason
ranking: 499 hands whose ONLY fault is that their button did not corroborate
(docs/stats.md 32.3). It refuses a hand that satisfies none of the adjacency
constraints available to it, and there are two quite different ways to fail:

  contradict   an adjacent record reads the SAME button. Two real consecutive
               hands never do, so one of the pair is wrong. `_rejoin_one_hand`
               already fuses the pairs it can prove are one hand; these are
               what it refused.
  all neutral  every step available to the hand is bigger than one. A step of
               two is not wrong in itself -- the seat between may have emptied
               -- so the audit neither confirms nor contradicts, and a hand
               with nothing but neutral steps is refused.

The second shape is the one worth measuring, because the step is counted over
the UNION of the two hands' dealt seats. A seat occupied in the earlier hand
and empty in the later one stays in that ring, so GG skipping it reads as a
step of two when the real step was one. This counts how often the step
becomes exactly one when it is taken over the LATER hand's seating -- which
is the seating the dealer button was actually assigned by.

    python scripts/button_census.py ~/railbird-data/out/*.notes.jsonl.gz
"""
import collections
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from railbird.replay import load as load_notes
from railbird.tracker import build_hands, table_sessions


def ring_of(hand):
    return {s.seat for s in hand.seats if s.dealt_in is not False}


def step_over(ring, a_btn, b_btn):
    r = sorted(ring)
    if a_btn not in r or b_btn not in r or len(r) < 2:
        return None
    return (r.index(b_btn) - r.index(a_btn)) % len(r)


def main(paths, fps=8.0):
    shapes = collections.Counter()
    pair_union = collections.Counter()
    pair_later = collections.Counter()
    rescued = collections.Counter()
    flagged = total = 0

    for path in paths:
        states, report = load_notes(path)
        print(report.summary())
        for session in table_sessions(states, video_id="census", fps=fps):
            hands = build_hands(session, fps=fps)
            total += len(hands)
            for n, h in enumerate(hands):
                if not any(o.breaks == "position" for o in h.occlusions):
                    continue
                flagged += 1
                steps, laters = [], []
                pairs = []
                if n:
                    pairs.append((hands[n - 1], h))
                if n + 1 < len(hands):
                    pairs.append((h, hands[n + 1]))
                for a, b in pairs:
                    if a.button_seat is None or b.button_seat is None:
                        continue
                    u = step_over(ring_of(a) | ring_of(b),
                                  a.button_seat, b.button_seat)
                    # The ring the button was actually dealt by: the LATER
                    # hand's seating, with the earlier button kept in it so
                    # the two can still be compared when that player left.
                    l = step_over(ring_of(b) | {a.button_seat},
                                  a.button_seat, b.button_seat)
                    if u is not None:
                        steps.append(u)
                        pair_union[min(u, 4)] += 1
                    if l is not None:
                        laters.append(l)
                        pair_later[min(l, 4)] += 1
                shape = ("contradict" if 0 in steps else
                         "all neutral" if steps else "incomparable")
                shapes[shape] += 1
                if shape == "all neutral" and 1 in laters:
                    rescued["step becomes one over the later seating"] += 1
                elif shape == "all neutral":
                    rescued["still bigger than one"] += 1

    print(f"\n{total} hands, {flagged} refused by the button audit")
    if not flagged:
        return
    for k, n in shapes.most_common():
        print(f"  {k:<14} {n:5d} ({100 * n / flagged:4.1f}%)")
    print("\nsteps over the UNION of both hands' seats (what the audit uses), "
          "4 means 4 or more")
    for k, n in sorted(pair_union.items()):
        print(f"  step {k}  {n:5d}")
    print("\nsteps over the LATER hand's seating")
    for k, n in sorted(pair_later.items()):
        print(f"  step {k}  {n:5d}")
    print("\nof the all-neutral hands:")
    for k, n in rescued.most_common():
        print(f"  {k:<42} {n:5d}")


if __name__ == "__main__":
    argv = sys.argv[1:]
    rate = 8.0
    if "--fps" in argv:
        i = argv.index("--fps")
        rate = float(argv[i + 1])
        del argv[i:i + 2]
    main([a for a in argv if not a.startswith("--")], rate)
