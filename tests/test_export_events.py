"""Tests for safe filtering and CSV/JSONL export of SQLite events."""
import csv
import json
import sqlite3
from pathlib import Path

from tools.export_events import COLUMNS, fetch_events, main


def make_event_db(path: Path):
    with sqlite3.connect(path) as conn:
        conn.execute(
            "CREATE TABLE security_events ("
            "id INTEGER PRIMARY KEY, timestamp REAL, score REAL, current_state TEXT, "
            "description TEXT, frequency_hz REAL)"
        )
        conn.executemany(
            "INSERT INTO security_events "
            "(id, timestamp, score, current_state, description, frequency_hz) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            [
                (1, 1_800_000_000.0, 0.1, "CLEAN", "baseline", None),
                (2, 1_800_000_010.0, 0.7, "THREAT_DETECTED", "tone", 4031.25),
                (3, 1_800_000_020.0, 0.8, "THREAT_DETECTED", "other", None),
            ],
        )
    return path


def test_fetch_events_filters_by_timestamp_and_state_and_formats_utc(tmp_path):
    database = make_event_db(tmp_path / "events.db")

    events = fetch_events(
        str(database), since=1_800_000_005.0, state="THREAT_DETECTED"
    )

    assert [event["id"] for event in events] == [2, 3]
    assert events[0]["frequency_hz"] == 4031.25
    assert events[0]["timestamp_iso"] == "2027-01-15T08:00:10+00:00"
    assert events[1]["frequency_hz"] is None


def test_fetch_events_treats_state_as_a_value_not_sql(tmp_path):
    database = make_event_db(tmp_path / "events.db")

    assert fetch_events(str(database), state="' OR 1=1 --") == []


def test_cli_exports_filtered_events_to_csv_and_jsonl(tmp_path, capsys):
    database = make_event_db(tmp_path / "events.db")
    output = tmp_path / "exports" / "review-events"

    result = main([
        "--db", str(database),
        "--out", str(output),
        "--format", "both",
        "--since", "2027-01-15T08:00:05+00:00",
        "--state", "THREAT_DETECTED",
    ])

    csv_path = output.with_suffix(".csv")
    jsonl_path = output.with_suffix(".jsonl")
    assert result == 0
    assert "[+] Exported 2 event(s)" in capsys.readouterr().out
    with csv_path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    assert list(rows[0]) == list(COLUMNS)
    assert [row["id"] for row in rows] == ["2", "3"]
    assert rows[0]["frequency_hz"] == "4031.25"
    assert rows[1]["frequency_hz"] == ""

    records = [json.loads(line) for line in jsonl_path.read_text().splitlines()]
    assert [record["id"] for record in records] == [2, 3]
    assert records[0]["timestamp_iso"] == "2027-01-15T08:00:10+00:00"
    assert records[1]["frequency_hz"] is None


def test_cli_rejects_invalid_since_without_writing_exports(tmp_path, capsys):
    database = make_event_db(tmp_path / "events.db")
    output = tmp_path / "invalid" / "events"

    result = main(["--db", str(database), "--out", str(output), "--since", "not-a-date"])

    assert result == 2
    assert "neither a unix timestamp nor ISO-8601" in capsys.readouterr().err
    assert not output.with_suffix(".csv").exists()
    assert not output.with_suffix(".jsonl").exists()
