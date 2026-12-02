"""Check fan Morse encoding without starting CPU load workers."""
import sys

from mock import fan_morse


def test_fan_morse_encodes_lowercase_words_and_uses_word_separator():
    assert fan_morse.to_morse("sos aetherhound") == (
        "... --- ... / .- . - .... . .-. .... --- ..- -. -.."
    )


def test_fan_morse_dry_run_reports_pattern_without_starting_workers(monkeypatch, capsys):
    def unexpected_process(*args, **kwargs):
        raise AssertionError("dry-run must never start a CPU-burning worker")

    monkeypatch.setattr(fan_morse.mp, "Process", unexpected_process)
    monkeypatch.setattr(
        sys, "argv", ["fan_morse.py", "SOS", "--cores", "1", "--dot-ms", "100", "--dry-run"]
    )

    assert fan_morse.main() == 0
    output = capsys.readouterr().out
    assert "1 cores, dot 100 ms" in output
    assert "... --- ..." in output
    assert "estimated duration" in output
