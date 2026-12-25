"""Christmas 2026: Tlav dresses up for a few days, then takes it all off again by itself."""
import os
from datetime import date
from typing import Optional

FIRST, LAST = date(2026, 12, 24), date(2026, 12, 28)       # both included, by this computer's own clock

VERBS = ["Untangling the Christmas lights", "Asking the reindeer for directions", "Shaking the present to guess what's inside",
         "Waiting for the sleigh to finish updating", "Putting carrots out for Rudolph", "Checking the list twice",
         "Warming the cocoa on the processor"]


def christmas(today: Optional[date] = None) -> bool:
    """Is it on? (TLAV_XMAS=off in the environment turns it off.)"""
    return os.environ.get("TLAV_XMAS", "").lower() not in ("off", "0", "no") and FIRST <= (today or date.today()) <= LAST
