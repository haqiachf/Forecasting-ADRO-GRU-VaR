"""Scheduled IDX equity trading sessions used to label custom forecasts."""
from datetime import date, timedelta

# 2026: IDX Peng-00171/BEI.POP/09-2025.
# https://www.idxcarbon.co.id/document/share/158/0a901391-a0ad-4ca5-930e-2788cb7eb27f
# 2027: IDX Peng-00169/BEI.POP/09-2026, as published by IDXChannel.
# https://www.idxchannel.com/market-news/dear-investor-ini-kalender-libur-bursa-efek-indonesia-2027/all
_CLOSED_DATES_BY_YEAR = {
    2026: frozenset("""
        01-01 01-16 02-16 02-17 03-18 03-19 03-20 03-23 03-24
        04-03 05-01 05-14 05-15 05-27 05-28 06-01 06-16
        08-17 08-25 12-24 12-25 12-31
    """.split()),
    2027: frozenset("""
        01-01 01-05 02-05 03-08 03-09 03-10 03-11 03-12 03-15 03-25 03-26
        05-06 05-17 05-18 05-19 05-20 06-01 08-17 12-24 12-31
    """.split()),
}


def next_idx_sessions(last_observation: date, days: int) -> list[date]:
    """Return the next scheduled sessions, strictly after the observation."""
    sessions = []
    day = last_observation
    while len(sessions) < days:
        day += timedelta(days=1)
        closures = _CLOSED_DATES_BY_YEAR.get(day.year)
        if closures is None:
            raise ValueError(f"Kalender hari bursa IDX untuk tahun {day.year} belum tersedia.")
        if day.weekday() < 5 and day.isoformat()[5:] not in closures:
            sessions.append(day)
    return sessions
