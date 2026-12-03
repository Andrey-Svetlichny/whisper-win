"""Offline tests for text handling. No microphone, no model, no iTerm2."""

import pytest

from whisper_win import text


# --- the keyword is a phrase of its own -----------------------------------
@pytest.mark.parametrize("raw", [
    "Roger", "roger", "Roger.", "Roger!", "Roger?", "Roger,",
    "Rogers", "Rodger", "Rogger", "Roooger", "Roger that", "Roger that.",
    "Roger, that", "Роджер", "роджер", "Роджер.", "Роджер!", "Роджерс",
    "Роуджер", "Роджер зэт", "Роджер, зет", "Роджа",
])
def test_keyword_alone_presses_enter(raw):
    assert text.parse(raw) == text.Utterance(text="", send_enter=True)


@pytest.mark.parametrize("raw", [
    "ls -la Roger",                     # not glued to a command any more
    "Roger Federer выиграл",
    "git log --author=roger",
    "напиши письмо на roger@example.com",
    "Роджер Федерер играет",
    "ls -la",
])
def test_keyword_inside_a_phrase_is_just_text(raw):
    result = text.parse(raw)
    assert result.send_enter is False
    assert result.text


def test_extra_spellings_come_from_config():
    extra = frozenset({"поехали"})
    assert text.parse("Поехали!", extra_keywords=extra).send_enter is True
    assert text.parse("Поехали!").send_enter is False


def test_bare_enter_is_not_an_empty_action():
    assert not text.parse("Roger").is_empty


# --- trailing punctuation -------------------------------------------------
@pytest.mark.parametrize("raw, expected", [
    ("эхо привет.", "эхо привет"),          # whisper's period breaks a command
    ("ls -la!", "ls -la"),
    ("git status?", "git status"),
    ("эхо привет,", "эхо привет"),
    ("cd ..", "cd .."),                     # dots belong to the command
    ("ls *", "ls *"),
    ("git log -n 5.", "git log -n 5"),
    ("cat file...", "cat file"),
])
def test_trailing_punctuation_stripped_only_when_glued_to_a_word(raw, expected):
    assert text.parse(raw).text == expected


def test_punctuation_can_be_kept():
    assert text.parse("эхо привет.", strip_punctuation=False).text == "эхо привет."


# --- console safety -----------------------------------------------------------
@pytest.mark.parametrize("raw", [
    "sudo rm\nrf",              # a newline would execute the line
    "echo a\rb",
    "echo \x1b[31mred",         # escape sequence
    "echo \x03\x04",            # SIGINT / EOF
    "echo a\tb",
])
def test_control_characters_never_survive(raw):
    result = text.normalize(raw)
    assert "\n" not in result and "\r" not in result and "\x1b" not in result
    assert text.is_console_safe(result)


def test_smart_punctuation_becomes_ascii():
    assert text.normalize("echo «привет» — мир…") == 'echo "привет" - мир...'
    assert text.normalize("echo ‘x’") == "echo 'x'"


def test_nbsp_becomes_a_plain_space():
    assert text.normalize("git status") == "git status"


def test_length_is_capped():
    assert len(text.normalize("a" * (text.MAX_LEN + 500))) == text.MAX_LEN


def test_whitespace_is_collapsed():
    assert text.normalize("  ls    -la  ") == "ls -la"


# --- hallucination filtering ---------------------------------------------
@pytest.mark.parametrize("phrase", [
    "Спасибо за просмотр!",
    "Продолжение следует...",
    "Субтитры сделал DimaTorzok",
    "Подписывайтесь на канал",
    "Thanks for watching!",
    "[BLANK_AUDIO]",
    "(silence)",
])
def test_known_hallucinations_are_dropped(phrase):
    assert text.looks_like_hallucination(text.normalize(phrase), 2000.0)


def test_filler_word_depends_on_how_much_speech_there_was():
    assert text.looks_like_hallucination("да", 300.0)        # too little to be real
    assert text.looks_like_hallucination("да", 1500.0) is None


def test_repetition_loop_is_dropped():
    assert text.looks_like_hallucination("да да да да да да", 3000.0)


def test_real_commands_pass():
    for phrase in ("ls -la", "git commit -m fix", "докер компоуз ап"):
        assert text.looks_like_hallucination(phrase, 1500.0) is None


def test_keyword_is_not_filtered_as_filler():
    # "Roger" is short by nature; it must survive the short-speech filter.
    assert text.looks_like_hallucination("Roger", 400.0) is None


def test_empty_and_punctuation_only_are_dropped():
    assert text.looks_like_hallucination("", 1000.0)
    assert text.looks_like_hallucination("...", 1000.0)
    assert text.looks_like_hallucination("♪", 1000.0)


def test_dominant_token_share():
    assert text.dominant_token_share("a a a b") == pytest.approx(0.75)
    assert text.dominant_token_share("") == 0.0


# --- the astral-plane guard -----------------------------------------------
# WriteConsoleInputW carries one UTF-16 code unit per record, so a character
# above U+FFFF has to become a surrogate pair. Dropping them here means no sink
# can emit half of one.
@pytest.mark.parametrize("raw, expected", [
    ("git status 🎉", "git status"),
    ("ls 👨‍👩‍👧 -la", "ls -la"),              # ZWJ sequence, several astral chars
])
def test_astral_characters_are_dropped(raw, expected):
    assert text.normalize(raw) == expected


def test_astral_characters_with_an_ascii_form_are_folded_rather_than_dropped():
    # NFKC runs first, so a compatibility character above the BMP turns into its
    # ASCII equivalent and survives as that. Only the ones with nothing to fold
    # to are lost -- either way nothing above U+FFFF reaches the sink.
    assert text.normalize("echo 𝔘") == "echo U"       # FRAKTUR CAPITAL U
    assert text.normalize("sleep 𝟵") == "sleep 9"     # MONOSPACE DIGIT NINE


def test_is_console_safe_rejects_anything_above_the_bmp():
    assert not text.is_console_safe("a\U0001d518b")
    assert not text.is_console_safe("🎉")


def test_is_console_safe_accepts_the_scripts_we_actually_dictate():
    assert text.is_console_safe("привет мир")
    assert text.is_console_safe("git commit -m 'café naïve'")
    assert text.is_console_safe("ls -la | grep foo")


def test_lone_surrogates_do_not_survive():
    # Never emitted by whisper, but a lone surrogate reaching WriteConsoleInputW
    # would be malformed UTF-16; isprintable() already refuses it.
    assert text.normalize("a\ud800b") == "a b"
    assert not text.is_console_safe("\ud800")
