import pytest

from voicedm.expressions import says_nothing, with_sound_tags


@pytest.mark.parametrize(
    ("action", "tag"),
    [
        ("*laughs*", "[laugh]"),
        ("*laughing*", "[laugh]"),
        ("*giggles*", "[laugh]"),
        ("*chuckles*", "[chuckle]"),
        ("*snickering*", "[chuckle]"),
        ("*sigh*", "[sigh]"),
        ("*Sighs*", "[sigh]"),
        ("*gasps*", "[gasp]"),
        ("*coughs*", "[cough]"),
        ("*sniffles*", "[sniff]"),
        ("*sniffs*", "[sniff]"),
        ("*groans*", "[groan]"),
        ("*moans*", "[groan]"),
        ("*shushes*", "[shush]"),
        ("*shhh*", "[shush]"),
        ("*clears throat*", "[clear throat]"),
        ("*clears her throat*", "[clear throat]"),
        ("*clearing his throat*", "[clear throat]"),
        ("*laughs softly*", "[laugh]"),
        ("*lets out a sigh*", "[sigh]"),
        ("*sighs.*", "[sigh]"),
    ],
)
def test_action_naming_a_sound_becomes_its_tag(action, tag):
    assert with_sound_tags(action) == tag


@pytest.mark.parametrize(
    "text",
    [
        "*smiles*",
        "*nods slowly*",
        "*walks to the window*",
        "That is *really* good.",
        "**laughs**",
        "2*3*4",
        "* laughs *",
        "laughs",
        "[laugh]",
        "*clears the table*",
        "*throat*",
        "*show*",
        "a * b and c * laughs",
        "*laughs\nloudly*",
        "Don't *laugh* at me.",
        "",
    ],
)
def test_everything_else_is_left_as_it_is(text):
    assert with_sound_tags(text) == text


def test_only_the_action_is_replaced():
    said = "*laughs* I can't believe it. *smiles* You did it! *sighs*"
    assert with_sound_tags(said) == "[laugh] I can't believe it. *smiles* You did it! [sigh]"


@pytest.mark.parametrize(
    ("said", "spoken"),
    [
        ("Fine, *sigh* whatever.", "Fine, [sigh] whatever."),
        ("You *laugh*.", "You [laugh]."),
        ("*Laugh* if you want.", "[laugh] if you want."),
        ("Don't *laugh at me*.", "Don't [laugh]."),
    ],
)
def test_a_word_apart_from_the_sentence_is_a_sound(said, spoken):
    assert with_sound_tags(said) == spoken


def test_a_word_with_an_apostrophe_counts_once():
    assert with_sound_tags("*can't stop laughing now*") == "[laugh]"


def test_action_naming_two_sounds_becomes_both_tags_once():
    assert with_sound_tags("*laughs and coughs*") == "[laugh] [cough]"
    assert with_sound_tags("*laughs, laughing*") == "[laugh]"


@pytest.mark.parametrize(
    ("action", "spoken"),
    [
        ("*laughs and puts a hand over her mouth*", "[laugh]"),
        ("*sighs and slowly walks over to the window*", "[sigh]"),
        ("*sighs, but there's warmth in it*", "[sigh]"),
        ("*gasps softly, hand flying to her mouth*", "[gasp]"),
        ("*She sighs heavily and leans against the counter*", "[sigh]"),
        ("*She clears her throat, suddenly looking a bit flustered*", "[clear throat]"),
        ("*Sam lets out a short laugh - a bark that surprises even her*", "[laugh]"),
        ("*gives a nervous little laugh, adjusting her glasses*", "[laugh]"),
        ("*Sam bursts into laughter, slapping her knee.*", "[laugh]"),
        ("*She waves a hand away, then coughs into it.*", "[cough]"),
        ("*She throws her arms wide, then breaks into a coughing fit.*", "[cough]"),
        ("*She slaps her knee, laughing too loudly.*", "[laugh]"),
        ("*Still chuckling, she shakes her head*", "[chuckle]"),
        ("*laughs and coughs, wiping her eyes*", "[laugh] [cough]"),
    ],
)
def test_long_action_with_a_clause_that_starts_with_a_sound_becomes_it(action, spoken):
    assert with_sound_tags(action) == spoken


@pytest.mark.parametrize(
    ("action", "spoken"),
    [
        ("*I let out a long, weary, but honest sigh, and I sit down next to you*", "[sigh]"),
        ("*(I let out a sharp, startled gasp, pressing a hand to my chest.", "[gasp]"),
        ("*She gives a small, nervous laugh*", "[laugh]"),
        ("*He lets out a low, pained groan - the stairs again*", "[groan]"),
        ("*Sam gives a quick, dry, almost silent chuckle, then shrugs*", "[chuckle]"),
    ],
)
def test_sound_after_describing_words_split_by_commas_becomes_it(action, spoken):
    assert with_sound_tags(action) == spoken


@pytest.mark.parametrize(
    "text",
    [
        "*I let out a soft, playful huff and roll my eyes at you*",
        "*She lets out a breath, her laughter long gone*",
        "*He gives a slow, tired nod, the sigh never coming*",
        "*She gives a small, crooked smile, and the room goes quiet*",
    ],
)
def test_describing_words_before_something_else_are_not_a_sound(text):
    assert with_sound_tags(text) == text


@pytest.mark.parametrize(
    "text",
    [
        "*Her laughter fades, and she smiles at you*",
        "*Sam's laughter cuts off, and she grins*",
        "*waits for him to stop laughing, arms crossed*",
        "*tries not to laugh, biting her lip*",
        "*You laugh and pat her on the head*",
        "*leans in close and whispers in your ear*",
        "*Laugh all you want, I'm not changing my mind*",
        "*Laughing at me already, are you?*",
    ],
)
def test_long_action_that_only_mentions_a_sound_is_left_as_it_is(text):
    assert with_sound_tags(text) == text


@pytest.mark.parametrize(
    ("said", "spoken"),
    [
        ("*She sniffs loudly.", "[sniff]"),
        ("*sighs.", "[sigh]"),
        ("Fine. *She chuckles dryly.", "Fine. [chuckle]"),
        (
            '"I never told you about the time I..." *She coughs, doubling over.',
            '"I never told you about the time I..." [cough]',
        ),
        ("*laughs* Fine. *sighs.", "[laugh] Fine. [sigh]"),
    ],
)
def test_action_cut_off_at_the_end_of_a_sentence_still_counts(said, spoken):
    # Sentences are spoken one at a time, and ``*sighs.* Fine.`` splits after the stop.
    assert with_sound_tags(said) == spoken


@pytest.mark.parametrize(
    "text",
    ["*smiles.", "Rated *five stars.", "*laughs and", "Wait, *what?!", "* Fine.", "Fine. *"],
)
def test_open_asterisk_without_a_sound_or_a_sentence_end_is_left_as_it_is(text):
    assert with_sound_tags(text) == text


@pytest.mark.parametrize("text", ["*", ")*", " * ", "...", "—", ""])
def test_a_sentence_with_no_word_says_nothing(text):
    assert says_nothing(text)


@pytest.mark.parametrize("text", ["[sigh]", "* Fine.", "*Sighs.", "2", "Oh."])
def test_a_sentence_with_a_word_or_tag_says_something(text):
    assert not says_nothing(text)
