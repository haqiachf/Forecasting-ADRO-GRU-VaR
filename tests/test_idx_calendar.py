from datetime import date
from unittest import TestCase

from idx_calendar import next_idx_sessions


class IDXForecastDatesTest(TestCase):
    def test_skips_christmas_closures_and_weekend(self):
        self.assertEqual(
            next_idx_sessions(date(2026, 12, 23), 3),
            [date(2026, 12, 28), date(2026, 12, 29), date(2026, 12, 30)],
        )

    def test_skips_year_end_closure_and_new_year_holidays(self):
        self.assertEqual(
            next_idx_sessions(date(2026, 12, 30), 3),
            [date(2027, 1, 4), date(2027, 1, 6), date(2027, 1, 7)],
        )

    def test_asks_for_calendar_instead_of_guessing_dates(self):
        with self.assertRaisesRegex(ValueError, "2028"):
            next_idx_sessions(date(2027, 12, 30), 1)
