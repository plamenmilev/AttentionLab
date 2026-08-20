"""Работа с времеви стойности.

Единствената причина този модул да съществува: `.astype("int64")` върху
времеви индекс **не** връща наносекунди при всички версии на pandas. В pandas 3
единицата зависи от dtype-а, и делението на 1e9 мълчаливо смачква целия времеви
мащаб — плъзгащите прозорци продължават да работят, но обхващат целия корпус
вместо зададените часове. Грешката не хвърля изключение и не се вижда в
резултата, затова конверсията е събрана на едно място и е независима от единицата.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

_EPOCH = pd.Timestamp("1970-01-01", tz="UTC")


def epoch_seconds(values) -> np.ndarray:
    """Секунди от епохата като float масив, независимо от единицата на dtype-а."""
    series = pd.to_datetime(pd.Series(np.asarray(values, dtype="object")), utc=True)
    return (series - _EPOCH).dt.total_seconds().to_numpy(dtype=float)


def hours_between(later, earlier) -> float:
    """Разлика в часове между два момента."""
    return float((pd.Timestamp(later) - pd.Timestamp(earlier)).total_seconds() / 3600.0)
