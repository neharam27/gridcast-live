from datetime import date, timedelta

import polars as pl

from gridcast.holidays import BANK_HOLIDAYS, is_festive, is_holiday


def days(function, start, end):
    table = pl.DataFrame({"day": pl.date_range(start, end, eager=True)})
    return table.filter(function(pl.col("day")))["day"].to_list()


def test_calendar_is_sorted_and_complete():
    assert sorted(set(BANK_HOLIDAYS)) == BANK_HOLIDAYS
    years = [day.year for day in BANK_HOLIDAYS]
    assert {year: years.count(year) for year in set(years)} == dict.fromkeys(range(2024, 2030), 8)


def test_calendar_covers_the_months_ahead():
    """Fails a year before the list runs out, as a reminder to extend it."""
    assert BANK_HOLIDAYS[-1] > date.today() + timedelta(days=365)


def test_moved_holidays_count_on_both_days():
    # Boxing Day 2026 is a Saturday, so its bank holiday is on Monday 28 December.
    found = days(is_holiday, date(2026, 12, 20), date(2027, 1, 5))
    assert found == [date(2026, 12, 25), date(2026, 12, 26), date(2026, 12, 28), date(2027, 1, 1)]


def test_ordinary_days_are_not_holidays():
    assert days(is_holiday, date(2026, 6, 1), date(2026, 8, 30)) == []
    assert days(is_holiday, date(2025, 11, 1), date(2025, 11, 30)) == []


def test_festive_period():
    found = days(is_festive, date(2025, 12, 1), date(2026, 1, 31))
    assert found == [date(2025, 12, 24) + timedelta(days=i) for i in range(9)]
