"""How far new servers get: daily totals of the setup steps, for `/mod` -> Stats.

Totals alone. No user or server ID is read or stored, so there is nothing here to export or
to erase with an account.
"""
import datetime
import os
from typing import Dict, Optional

import orjson

from ..utils.constants import MOD_DATA_DIR
from .storage_manager import _atomic_write

#: What is counted -> how Stats words it, in the order a new server meets them.
SETUP_STEPS = {"joins": "Joins", "opened": "Setup opened", "accounts": "Accounts",
               "keys": "Keys added", "first_sessions": "First sessions"}
KEEP_DAYS = 90


class SetupCounts:
    def __init__(self, path: Optional[str] = None):
        self.path = path or os.path.join(MOD_DATA_DIR, "setup_counts.json")
        #: ISO date (UTC) -> step -> total, the last KEEP_DAYS alone.
        self.days: Dict[str, Dict[str, int]] = {}
        try:
            with open(self.path, "rb") as f:
                self.days = orjson.loads(f.read())
        except FileNotFoundError:
            pass
        except (OSError, ValueError) as e:
            print(f"Setup counts unreadable, starting again: {type(e).__name__}({e})")

    @staticmethod
    def _today() -> datetime.date:
        return datetime.datetime.now(datetime.timezone.utc).date()

    def add(self, step: str) -> None:
        """Counts one, and never raises: no setup step fails because its count did.

        Written at once, on the event loop: a few hundred bytes a few times a day."""
        today = self._today()
        day = self.days.setdefault(today.isoformat(), {})
        day[step] = day.get(step, 0) + 1
        oldest = (today - datetime.timedelta(days=KEEP_DAYS - 1)).isoformat()
        self.days = {d: totals for d, totals in self.days.items() if d >= oldest}
        try:
            _atomic_write(self.path, orjson.dumps(self.days))
        except OSError:
            pass  # _atomic_write has printed it; the total stands until a restart

    def summary(self, days: int) -> str:
        since = (self._today() - datetime.timedelta(days=days - 1)).isoformat()
        recent = [totals for d, totals in self.days.items() if d >= since]
        return " · ".join(f"{wording} `{sum(t.get(step, 0) for t in recent)}`"
                          for step, wording in SETUP_STEPS.items())
