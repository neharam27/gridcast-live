"""Bank holidays in England and Wales, where most of Britain's demand is.

Dates are from https://www.gov.uk/bank-holidays.json, downloaded on 25 December 2026. They are set
years ahead, so using them in a forecast does not leak the future.
"""

from datetime import date

import polars as pl

BANK_HOLIDAYS = [
    date.fromisoformat(day)
    for day in """
    2024-01-01 2024-03-29 2024-04-01 2024-05-06 2024-05-27 2024-08-26 2024-12-25 2024-12-26
    2025-01-01 2025-04-18 2025-04-21 2025-05-05 2025-05-26 2025-08-25 2025-12-25 2025-12-26
    2026-01-01 2026-04-03 2026-04-06 2026-05-04 2026-05-25 2026-08-31 2026-12-25 2026-12-28
    2027-01-01 2027-03-26 2027-03-29 2027-05-03 2027-05-31 2027-08-30 2027-12-27 2027-12-28
    2028-01-03 2028-04-14 2028-04-17 2028-05-01 2028-05-29 2028-08-28 2028-12-25 2028-12-26
    2029-01-01 2029-03-30 2029-04-02 2029-05-07 2029-05-28 2029-08-27 2029-12-25 2029-12-26
    """.split()
]
SUNDAY = 7


def is_holiday(day: pl.Expr) -> pl.Expr:
    """A bank holiday, or Christmas, Boxing or New Year's Day itself when moved to a weekday."""
    fixed = pl.concat_str(day.dt.month(), pl.lit("-"), day.dt.day())
    return day.is_in(BANK_HOLIDAYS) | fixed.is_in(["12-25", "12-26", "1-1"])


def is_festive(day: pl.Expr) -> pl.Expr:
    """Christmas Eve to New Year's Day, when many workplaces stay shut between the holidays."""
    return ((day.dt.month() == 12) & (day.dt.day() >= 24)) | (
        (day.dt.month() == 1) & (day.dt.day() == 1)
    )
