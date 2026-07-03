"""Pure calendar logic for walk-forward train / test windows."""

from __future__ import annotations

from datetime import date, timedelta

__all__ = ["compute_walk_forward_folds"]


def compute_walk_forward_folds(
    global_start: date,
    global_end: date,
    *,
    train_calendar_days: int,
    test_calendar_days: int,
    step_calendar_days: int,
    anchor_start: date | None = None,
) -> list[tuple[date, date, date, date]]:
    """Return rolling (train_start, train_end, test_start, test_end) inclusive windows.

    * Train length is ``train_calendar_days`` **calendar** dates (inclusive).
    * Test immediately follows train; ``test_calendar_days`` inclusive.
    * After each fold, ``train_start`` advances by ``step_calendar_days``.
    * A fold is emitted only if ``test_end <= global_end`` and ``train_start >= global_start``.

    Parameters
    ----------
    global_start, global_end :
        Overall simulation bounds from the merged backtest config.
    anchor_start :
        First train window start; defaults to ``global_start``.
    """
    if global_end < global_start:
        raise ValueError("global_end must be on or after global_start")
    if train_calendar_days < 1 or test_calendar_days < 1 or step_calendar_days < 1:
        raise ValueError("train, test, and step spans must be >= 1 day")

    anchor = anchor_start or global_start
    if anchor < global_start:
        raise ValueError("anchor_start must be on or after global_start")
    if anchor > global_end:
        raise ValueError("anchor_start must be on or before global_end")

    folds: list[tuple[date, date, date, date]] = []
    train_start = anchor

    while True:
        train_end = train_start + timedelta(days=train_calendar_days - 1)
        test_start = train_end + timedelta(days=1)
        test_end = test_start + timedelta(days=test_calendar_days - 1)

        if test_end > global_end:
            break

        if train_start < global_start:
            train_start += timedelta(days=step_calendar_days)
            continue

        if train_end > global_end:
            break

        folds.append((train_start, train_end, test_start, test_end))
        train_start += timedelta(days=step_calendar_days)

    return folds
