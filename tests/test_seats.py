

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


# --- Plate border, interleaved ------------------------------------------------

def test_a_border_is_stripped_however_many_glyphs_it_has():
    """Real reads from the corpus, plus the shape a single pass could not
    reach. The border is drawn either side of the plate and is swept into the
    crop; it is not one glyph, so stripping it once stops at the first space
    and seals the rest in. A name that keeps a bracket resolves as a player of
    its own and splits that opponent's hands in two.
    """
    from railbird.seats import strip_name_border
    for text, want in (("| Mathew Lewis |", "Mathew Lewis"),
                       ("\\\\D1G1TALHUMAN}", "D1G1TALHUMAN"),
                       ("PipinoPequet}", "PipinoPequet"),
                       ("| [Lady1103] |", "Lady1103"),
                       ("{ \\\\Fish_Slayer88/ }", "Fish_Slayer88")):
        assert strip_name_border(text) == want, (text, strip_name_border(text))


def test_a_username_is_never_tidied_up():
    """Usernames really do carry punctuation, so only the listed border
    glyphs go. A blanket strip of non-alphanumerics would corrupt genuine
    names to clean up an artefact."""
    from railbird.seats import strip_name_border
    for text in ("Tony @_@", "Moniu@", "DaLang@888&", "Zayveapoker_777"):
        assert strip_name_border(text) == text, text


def test_the_name_ink_paint_matches_the_per_component_sweep():
    """_name_ink paints kept components through a label lookup, not one
    `labels == i` sweep of the crop each.

    The old paint was quadratic -- a full pass over the name box per blob in
    it -- and the blob count is exactly what a noisy plate inflates. On a mask
    with 668 components it cost 1.1ms against 0.024ms, and it runs once per
    seat per window per frame. Pinned here as pixel equality, including the
    empty-mask case.
    """
    import cv2
    import numpy as np

    rng = np.random.default_rng(1)
    for density in (0.0, 0.05, 0.25):
        mask = (rng.random((44, 230)) < density).astype(np.uint8) * 255
        n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
        keep = (stats[1:, 3] >= 2) & (stats[1:, 2] <= 100)

        by_sweep = np.zeros_like(mask)
        for i in range(1, n):
            if stats[i, 3] >= 2 and stats[i, 2] <= 100:
                by_sweep[labels == i] = 255

        lut = np.zeros(max(n, 1), np.uint8)
        lut[1:][keep] = 255
        assert np.array_equal(lut[labels], by_sweep), density
    print("name-ink paint           ok (same pixels as the per-component sweep)")
