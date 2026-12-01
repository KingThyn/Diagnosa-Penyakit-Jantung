"""Unit tests for Tkinter GUI helpers and input parsing."""

import sys
import unittest
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from gui_app import FIELD_SPECS, HIGH_RISK_SAMPLE, LOW_RISK_SAMPLE, parse_form_inputs  # noqa: E402


def _sample_to_form_strings(sample: dict[str, int | float]) -> dict[str, str]:
    raw: dict[str, str] = {}
    for spec in FIELD_SPECS:
        val = sample[spec.key]
        if spec.kind == "choice":
            raw[spec.key] = next(lbl for lbl, code in spec.choices if code == int(val))
        else:
            raw[spec.key] = str(val)
    return raw


class TestGuiHelpers(unittest.TestCase):
    """Verify Tkinter form parsing without requiring a display window."""

    def test_parse_high_and_low_risk_samples(self) -> None:
        self.assertEqual(
            parse_form_inputs(_sample_to_form_strings(HIGH_RISK_SAMPLE)),
            HIGH_RISK_SAMPLE,
        )
        self.assertEqual(
            parse_form_inputs(_sample_to_form_strings(LOW_RISK_SAMPLE)),
            LOW_RISK_SAMPLE,
        )

    def test_parse_rejects_blank_or_non_numeric_input(self) -> None:
        raw = _sample_to_form_strings(HIGH_RISK_SAMPLE)
        raw["age"] = "   "
        with self.assertRaises(ValueError):
            parse_form_inputs(raw)

        raw["age"] = "abc"
        with self.assertRaises(ValueError):
            parse_form_inputs(raw)


if __name__ == "__main__":
    unittest.main(verbosity=2)
