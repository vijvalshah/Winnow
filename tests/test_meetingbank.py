"""Unit test for the MeetingBank adapter's column mapping, mocked so it
doesn't require network access. See scripts/m0_gate_check.py for the real
end-to-end check against the live HF dataset + LLMLingua-2 baseline.
"""

from unittest.mock import patch

from compiler.data.adapters import meetingbank


FAKE_ROWS = [
    {
        "meeting_id": "m1",
        "source": "Speaker 1: We should fund the library. It costs a lot. " * 20,
        "type": "Agenda Item",
        "reference": "Council voted to fund the library.",
        "city": "TestCity",
    },
    {
        "meeting_id": "m2",
        "source": "",  # missing transcript — must be skipped, not crash
        "type": "Agenda Item",
        "reference": "Some reference.",
        "city": "TestCity",
    },
]


def test_load_maps_real_column_names():
    with patch("datasets.load_dataset", return_value=FAKE_ROWS):
        triples = meetingbank.load(split="train")
    assert len(triples) == 1  # the empty-source row is skipped
    t = triples[0]
    t.validate()
    assert t.accepted == "Council voted to fund the library."
    assert t.query == meetingbank.SUMMARIZE_INSTRUCTION
    assert len(t.candidates) >= 1


def test_load_respects_limit():
    rows = FAKE_ROWS * 5  # 10 rows, half valid
    with patch("datasets.load_dataset", return_value=rows):
        triples = meetingbank.load(split="train", limit=3)
    assert len(triples) <= 3
