"""
pipeline/upload/schedule.py

Computes per-vertical YouTube publish times from the `schedule:` section of
settings.yaml. Videos are uploaded as private with publishAt set, so render
time (whenever Task Scheduler fires) is decoupled from publish time (the slot
that performs best for the channel).
"""
from __future__ import annotations

import datetime as dt
import logging
from typing import Optional

from config.loader import get

log = logging.getLogger(__name__)

_WEEKDAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]


def channel_tz() -> dt.timezone:
    h, m = get("schedule.utc_offset", "+05:30").lstrip("+").split(":")
    return dt.timezone(dt.timedelta(hours=int(h), minutes=int(m)))


def now_local() -> dt.datetime:
    return dt.datetime.now(channel_tz())


def is_publish_day(vertical: str, day: Optional[dt.date] = None) -> bool:
    days = get(f"schedule.{vertical}.days", None)
    if not days:
        return True
    day = day or now_local().date()
    return _WEEKDAYS[day.weekday()] in days


def publish_time(vertical: str, day: Optional[dt.date] = None) -> Optional[dt.datetime]:
    """Return the scheduled publish datetime for an upload, or None = publish now.

    day: pin the slot to a specific date (e.g. rashifal publishes the evening
    before its date). Otherwise the first allowed weekday from today is used.
    If the slot is closer than min_lead_minutes, roll_forward moves it to the
    next allowed day; without roll_forward the video publishes immediately.
    """
    cfg = get(f"schedule.{vertical}", None)
    if not cfg or not cfg.get("time"):
        return None

    tz = channel_tz()
    now = now_local()
    hh, mm = (int(x) for x in cfg["time"].split(":"))
    lead = dt.timedelta(minutes=cfg.get("min_lead_minutes", get("schedule.min_lead_minutes", 20)))

    start = day or now.date()
    for offset in range(0, 8):
        d = start + dt.timedelta(days=offset)
        if day is None and not is_publish_day(vertical, d):
            continue
        slot = dt.datetime(d.year, d.month, d.day, hh, mm, tzinfo=tz)
        if slot >= now + lead:
            return slot
        if not cfg.get("roll_forward", False) or day is not None:
            log.info("%s slot %s already passed — publishing immediately", vertical, slot)
            return None
    return None
