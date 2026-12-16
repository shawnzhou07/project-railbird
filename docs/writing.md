# Writing rules

For UI copy and docs. The app had pages where the explanation was six
paragraphs and the thing explained was one number. That is the failure mode
to avoid.

## UI copy

**A sentence has to earn its place.** Say what the user needs to act or to
read the number. Everything else goes in `docs/`, a code comment, or
nowhere.

**Budgets.** One sentence under a control or table. Two at most on a whole
page. A tooltip or disclosure: three sentences. Over budget means cut, not
reword.

**Cut these outright:**
- History. "The rate was 2 fps and was raised after measuring…" — nobody
  using the app is deciding that.
- Justification of a design choice, unless the user has to make the same
  choice. Why the code does it this way belongs in the code.
- Measurements and percentages that are not on screen as data.
- Restating what the heading, the button or the column already says.
- "Deliberately", "the whole job", "and that is the point", "which is
  why" — the rhetoric that shows up when a sentence is defending itself.

**Keep:** what a control does, what a number is over, what it excludes, what
a word on the page means if it is not obvious, and what to do next.

**Style.** Plain declaratives. No em-dash asides stacked inside a sentence;
one clause, full stop, next sentence. No bold for emphasis mid-sentence. No
second person lecture ("you should…"). Numbers and counts on the page do the
arguing.

**Caveats.** A rate that is a lower bound, or a denominator that excludes
hands, still has to say so — that is data, not prose. Say it in one clause:
"lower bound; the bet label is unreadable on ~60% of seat-frames." Not a
paragraph on why.

## Docs and comments

`docs/` is where the long version lives, and it may be long. A code comment
explains why the code is surprising, not what the product is. Do not copy a
docs paragraph into the UI.

## Before you commit

Read every string you added aloud. If it explains the project rather than
the screen, delete it.
