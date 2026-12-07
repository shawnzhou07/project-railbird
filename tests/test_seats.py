

# --- Badge text, damaged ----------------------------------------------------
#
# Real OCR output from the corpus. The pill's rounded border reads as a
# bracket and the glyphs are small enough to confuse l/o, l/i, t/r and ll/rn,
# so the word arrives bent rather than absent.

def test_a_bent_word_is_still_the_word():
    """Every string here is real OCR output over a pill a person reads
    instantly. Exact matching threw all of them away."""
    from railbird.seats import match_action
    for text in ("OY foe", "3] Fob", "(Gel Foe", "(_Foa F", "(Foe",
                 "( Foid )P", "(Fos", "[Fos", "{fod )s"):
        assert match_action(text) == "fold", text
    assert match_action("(Sq cat |") == "call"
    assert match_action("(Ber") == "bet"


def test_garbage_is_still_refused():
    """Non-badges reach this code -- 37 Canadian flags did, in one sample --
    so a loose threshold has to stay closed to short noise. 'be' is one edit
    from 'bet', which is why there is a minimum token length at all."""
    from railbird.seats import match_action
    for text in ("", "&e", "a]", "< ,", "-_", "£ -", "be", "a"):
        assert match_action(text) is None, text


def test_an_exact_read_is_never_second_guessed():
    from railbird.seats import match_action
    assert match_action("Check") == "check"
    assert match_action("[check J") == "check"


def test_only_the_clean_colours_may_veto():
    """Measured over 1847 badges: red and cyan never once contradicted the
    text, amber did so 15 times in 91. So red and cyan overrule a fuzzy
    match and amber abstains -- at 16% contamination it would reject a
    correct reading about as often as it caught a wrong one."""
    from railbird.seats import (CLASS_AGGRESSIVE, CLASS_FOLD, CLASS_PASSIVE,
                                match_action)
    assert match_action("(Fos", CLASS_AGGRESSIVE) is None   # cyan: not a fold
    assert match_action("(Fos", CLASS_FOLD) == "fold"
    assert match_action("(Fos", CLASS_PASSIVE) == "fold"    # amber abstains
    # A veto never touches an EXACT read: the text is the specific claim.
    assert match_action("Fold", CLASS_AGGRESSIVE) == "fold"
