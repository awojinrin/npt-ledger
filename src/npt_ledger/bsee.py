"""Split BSEE eWell Weekly Activity Report (WAR) remarks into daily entries.

One WAR covers one well for one week and carries one free-text remark. Many remarks are written as dated daily
entries ("6/9/13 - RIH ..."); the ledger's unit of analysis is one such entry, a report-day. Remarks with no
parsable dates are kept as week-level units.

The public WAR tables are at https://www.data.bsee.gov (eWell, mv_war_main*).
"""

from __future__ import annotations

import datetime as dt
import re

# A date at the start of a line (6/9/13, 02/22/2009, 06.03.2012, 6-9-13), then an optional separator.
DAY_START = re.compile(
    r"(?m)^[ \t]*(?P<m>\d{1,2})[/.\-](?P<d>\d{1,2})[/.\-](?P<y>\d{2}|\d{4})\b[ \t]*[-:–—,]?[ \t]*"
)
# A daily entry must fall inside the report week, give or take this much.
DATE_SLACK = dt.timedelta(days=3)


def _to_date(m: str, d: str, y: str) -> dt.date | None:
    year = int(y)
    if len(y) == 2:
        year += 2000 if year < 50 else 1900
    try:
        return dt.date(year, int(m), int(d))
    except ValueError:
        return None


def split_days(text: str, week_start: dt.date | None, week_end: dt.date | None) -> list[tuple[dt.date, str]]:
    """Split a weekly remark into (date, entry) pairs. Returns [] if the remark is not written day by day.

    Only dates at the start of a line and within the report week (plus or minus three days) start a new entry,
    so dates quoted inside an entry ("approval received on 7/10/2020") do not split it.
    """
    if week_start is None or week_end is None:
        return []
    marks = []
    for m in DAY_START.finditer(text):
        day = _to_date(m["m"], m["d"], m["y"])
        if day and week_start - DATE_SLACK <= day <= week_end + DATE_SLACK:
            marks.append((m.start(), m.end(), day))
    days = []
    for i, (_, body_start, day) in enumerate(marks):
        body_end = marks[i + 1][0] if i + 1 < len(marks) else len(text)
        body = text[body_start:body_end].strip()
        if body:
            days.append((day, body))
    return days
