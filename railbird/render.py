"""Render one hand as plain text.

Two jobs, deliberately: it is how you eyeball whether a parse is correct
(v1), and it is the serialization an LLM reads (v3). Building the honest
text view early pays twice.

Honest means: unknown fields print as "?" rather than a plausible guess,
and low confidence is visible.
"""

from __future__ import annotations

from .model import Hand, Seat

STREETS = ["preflop", "flop", "turn", "river"]
BOARD_AT = {"flop": 3, "turn": 4, "river": 5}


def _seats(hand: Hand) -> str:
    """Capacity comes from the seat ring. The title's "[N]" is not capacity --
    it moves while a table stays open -- so it is shown separately when it
    disagrees, rather than being presented as the table size."""
    n = hand.max_seats
    shown = f"{n}-max" if n else "?-max"
    b = hand.table.bracket_n
    if b is not None and b != n:
        shown += f" (title said [{b}])"
    return shown


def _money(v: float | None) -> str:
    return "?" if v is None else f"{v:,.2f}"


def _cards(cards: list[str] | None) -> str:
    return "??" if not cards else " ".join(cards)


def _seat_label(s: Seat) -> str:
    name = s.name_raw if s.name_raw else "?"
    marks = []
    if s.is_hero:
        marks.append("HERO")
    if s.is_dealer:
        marks.append("BTN")
    if s.name_confidence is not None and s.name_confidence < 0.8:
        marks.append(f"name~{s.name_confidence:.2f}")
    suffix = f" [{', '.join(marks)}]" if marks else ""
    return f"s{s.seat} {name}{suffix}"


def render(hand: Hand) -> str:
    t = hand.table
    stakes = f"${_money(t.sb)}/${_money(t.bb)}"
    if t.ante:
        stakes += f" (${_money(t.ante)})"

    lines: list[str] = []
    # The hand's place in its table session, where the parse recorded one.
    # It is the only thing in this view that says what came before this hand,
    # and what came before is what pays it out: `pot_result` is read from the
    # next hand's opening stacks, and the button is audited against the
    # previous hand's.
    nth = f"#{hand.hand_no}  " if hand.hand_no is not None else ""
    head = (f"{nth}{hand.hand_id}  {t.game} {t.pool} {t.table_no}  "
            f"{stakes}  {_seats(hand)}")
    lines.append(head)
    lines.append(f"frames {hand.frame_start}-{hand.frame_end}  validity={hand.validity}"
                 + (f"  confidence={hand.confidence:.2f}" if hand.confidence is not None else ""))

    if hand.validity != "ok":
        lines.append(f"!! {hand.validity.upper()} -- excluded from stats by default")
    for o in hand.occlusions:
        where = f"frames {o.frame_start}-{o.frame_end}"
        lines.append(f"!! occluded {o.region} ({where})"
                     + (f": {o.cause}" if o.cause else "")
                     + (f" -- lost {o.cost}" if o.cost else ""))

    lines.append("")
    for s in sorted(hand.seats, key=lambda x: x.seat):
        stack = _money(s.stack)
        cards = f"  {_cards(s.hole_cards)}" if s.is_hero or s.hole_cards else ""
        # Three states: a player waiting for the blinds was never dealt in,
        # and saying "folded" of them would be wrong.
        if s.dealt_in is False:
            folded = "  (waiting for blinds)"
        elif s.has_cards is None:
            # The plate was never judged. Saying nothing here would read as
            # "still in", which is the claim this state exists to withhold.
            folded = "  (plate never read)"
        elif s.dealt_in is None and not s.has_cards:
            folded = "  (not in hand; deal not observed)"
        elif not s.has_cards:
            folded = "  (folded)"
        else:
            folded = ""
        lines.append(f"  {_seat_label(s):<34} {stack:>10}{cards}{folded}")

    by_street: dict[str, list] = {k: [] for k in STREETS}
    for a in sorted(hand.actions, key=lambda x: (STREETS.index(x.street), x.seq)):
        by_street[a.street].append(a)

    names = {s.seat: (s.name_raw or f"s{s.seat}") for s in hand.seats}
    for street in STREETS:
        acts = by_street[street]
        n = BOARD_AT.get(street)
        board = " ".join(hand.board[:n]) if n and len(hand.board) >= n else None
        if not acts and not board:
            continue
        lines.append("")
        lines.append(f"{street.upper()}" + (f"  [{board}]" if board else ""))
        for a in acts:
            amt = f" {_money(a.amount)}" if a.amount is not None else ""
            timing = ""
            if a.t_ms is not None:
                # Never show a timestamp without its uncertainty.
                u = a.t_uncertainty_ms
                timing = f"  ({a.t_ms/1000:.1f}s" + (f" +/-{u/1000:.1f}s)" if u is not None else ")")
            lines.append(f"  {names.get(a.seat, '?'):<20} {a.kind}{amt}{timing}")

    lines.append("")
    lines.append(f"pot {_money(hand.pot)}"
                 + (f"   board {' '.join(hand.board)}" if hand.board else ""))
    lines.extend(_result(hand, names))
    return "\n".join(lines)


def _result(hand: Hand, names: dict[int, str]) -> list[str]:
    """What the stacks at the next deal said, printed so it can be eyeballed.

    This is the one part of the record that cannot be checked against the
    hand's own frames -- the chips arrive after the sweep -- so the per-seat
    nets are printed whether or not they were trusted, with the reason when
    they were not. A refusal is as informative as an attribution here: it
    says the stacks did not add up, which is a parse to look at.
    """
    pr = hand.pot_result
    if pr is None:
        return []
    out = [""]
    if pr.trusted:
        won = ", ".join(names.get(s, f"s{s}") for s in pr.winner_seats)
        out.append(f"WON BY {won}  ({pr.basis}, margin {pr.margin_bb:g} BB)")
    else:
        out.append(f"WINNER NOT ATTRIBUTED -- {pr.basis}")
    for n in sorted(pr.nets, key=lambda x: x.seat):
        conf = f"  conf~{n.confidence:.2f}" if n.confidence is not None else ""
        out.append(f"  {names.get(n.seat, f's{n.seat}'):<20} {n.net:+.2f}{conf}")
    for seat in pr.unreadable_seats:
        out.append(f"  {names.get(seat, f's{seat}'):<20} ?  (stack did not pair)")
    return out
