"""Config loading: precedence, coercion, validation, and encoding.

The headline case is the encoding one. TOML is defined to be UTF-8, but
`Path.read_text()` decodes with the process ANSI codepage, which on a Windows
machine is not UTF-8 — so a config carrying the Russian initial_prompt would
either mojibake or raise. That is the kind of bug that only shows up on somebody
else's machine, on their second day.
"""

import pytest

from whisper_win.config import Config, load

CYRILLIC_CONFIG = """
language = "ru"
initial_prompt = "Терминальные команды: git commit, кубернетес"
blocklist_extra = ["спасибо за просмотр", "продолжение следует"]
keyword_extra = ["роджер"]
silence_ms = 600
"""


@pytest.fixture(autouse=True)
def clean_environment(monkeypatch):
    """Neither the real environment nor a real config.toml may steer these.

    load(None) searches ./config.toml and %APPDATA%, so without emptying the
    search path these tests would pass or fail depending on whose machine they
    run on.
    """
    for field in [f.upper() for f in Config.__dataclass_fields__]:
        monkeypatch.delenv(f"whisper_win_{field}", raising=False)
    monkeypatch.setattr("whisper_win.config.CONFIG_PATHS", ())


def write(tmp_path, body, name="config.toml"):
    path = tmp_path / name
    path.write_text(body, encoding="utf-8")
    return path


# --- encoding -------------------------------------------------------------
def test_utf8_config_round_trips_including_cyrillic(tmp_path):
    cfg = load(write(tmp_path, CYRILLIC_CONFIG))
    assert cfg.initial_prompt == "Терминальные команды: git commit, кубернетес"
    assert cfg.blocklist_extra == ("спасибо за просмотр", "продолжение следует")
    assert cfg.keyword_extra == ("роджер",)


def test_the_prompt_is_not_silently_mojibaked(tmp_path):
    # Decoding UTF-8 bytes as cp1252 turns "Т" into "Т". Asserting on the
    # real characters is what pins the binary-mode read in load().
    cfg = load(write(tmp_path, CYRILLIC_CONFIG))
    assert "Ð" not in cfg.prompt
    assert cfg.prompt.startswith("Терминальные")


# --- precedence -----------------------------------------------------------
def test_env_beats_the_file(tmp_path, monkeypatch):
    monkeypatch.setenv("whisper_win_SILENCE_MS", "750")
    assert load(write(tmp_path, CYRILLIC_CONFIG)).silence_ms == 750


def test_overrides_beat_env(tmp_path, monkeypatch):
    monkeypatch.setenv("whisper_win_SILENCE_MS", "750")
    cfg = load(write(tmp_path, CYRILLIC_CONFIG), overrides={"silence_ms": 900})
    assert cfg.silence_ms == 900


def test_a_none_override_does_not_erase_the_file_value(tmp_path):
    # argparse hands us None for every flag the user did not pass.
    cfg = load(write(tmp_path, CYRILLIC_CONFIG), overrides={"silence_ms": None})
    assert cfg.silence_ms == 600


# --- coercion -------------------------------------------------------------
def test_tuple_fields_come_from_a_comma_separated_env(monkeypatch):
    monkeypatch.setenv("whisper_win_BLOCKLIST_EXTRA", "one, two ,three")
    assert load(None).blocklist_extra == ("one", "two", "three")


def test_booleans_accept_words_not_just_digits(monkeypatch):
    monkeypatch.setenv("whisper_win_VERBOSE", "yes")
    assert load(None).verbose is True
    monkeypatch.setenv("whisper_win_VERBOSE", "off")
    assert load(None).verbose is False


def test_a_nonsense_boolean_is_rejected(monkeypatch):
    monkeypatch.setenv("whisper_win_VERBOSE", "maybe")
    with pytest.raises(ValueError, match="boolean"):
        load(None)


def test_str_or_none_fields_survive_having_no_default_type(monkeypatch):
    # cudnn_dir defaults to None, so the loader cannot read its type off the
    # default and falls back to str.
    monkeypatch.setenv("whisper_win_CUDNN_DIR", r"C:\cudnn\bin")
    assert load(None).cudnn_dir == r"C:\cudnn\bin"


# --- validation -----------------------------------------------------------
def test_an_unknown_key_is_a_hard_error(tmp_path):
    with pytest.raises(ValueError, match="unknown config keys: whisper_model"):
        load(write(tmp_path, 'whisper_model = "large"\n'))


@pytest.mark.parametrize("kwargs, message", [
    ({"language": "de"}, "language must be one of"),
    ({"vad": "webrtc"}, "vad must be one of"),
    ({"compute_type": "fp16"}, "compute_type must be one of"),
    ({"delivery": "clipboard"}, "delivery must be one of"),
    ({"beam_size": 0}, "beam_size must be at least 1"),
    ({"silence_ms": 50}, "would chop every phrase"),
    ({"threshold_start": 0.2, "threshold_continue": 0.5}, "threshold_continue"),
])
def test_invalid_values_are_rejected(kwargs, message):
    with pytest.raises(ValueError, match=message):
        Config(**kwargs)


# --- derived --------------------------------------------------------------
def test_auto_language_means_none_for_the_model():
    assert Config(language="auto").whisper_language is None
    assert Config(language="ru").whisper_language == "ru"


def test_english_gets_no_russian_prompt():
    assert Config(language="en").prompt is None
    assert Config(language="ru").prompt.startswith("Терминальные")


def test_an_empty_prompt_means_no_prompt():
    assert Config(initial_prompt="").prompt is None


def test_prose_prompt_keeps_explicit_overrides():
    assert Config(dictation_mode="prose", initial_prompt="Custom.").prompt == "Custom."
    assert Config(dictation_mode="prose", initial_prompt="").prompt is None


def test_vocabulary_keeps_spelling_and_order(tmp_path, monkeypatch):
    path = write(tmp_path, 'vocabulary = [" Северный Контур ", "СКБ", "Northwind Labs", "СКБ"]')
    assert load(path).vocabulary == ("Северный Контур", "СКБ", "Northwind Labs")
    monkeypatch.setenv("whisper_win_VOCABULARY", "Acme, Имя")
    assert load(path).vocabulary == ("Acme", "Имя")


@pytest.mark.parametrize("value", ['"Acme"', '[1]', '["  "]', r'["First\nSecond"]'])
def test_invalid_vocabulary_is_rejected(tmp_path, value):
    with pytest.raises(ValueError, match="vocabulary"):
        load(write(tmp_path, f"vocabulary = {value}"))
