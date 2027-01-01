"""Small statistical helpers with no dependencies inside the package.

Kept separate so that low-level modules such as `config` can use them without
importing `reporting`, which sits at the top of the dependency graph. A leaf
module cannot take part in an import cycle, whatever order its imports are
sorted into.
"""

from __future__ import annotations

from math import ceil
from statistics import NormalDist


def sample_size_for_proportion(
    half_width: float,
    confidence: float = 0.95,
    expected_proportion: float = 0.5,
    population: int | None = None,
) -> int:
    """Sample size needed to estimate a proportion to +/- `half_width`.

    Normal approximation with an optional finite-population correction. Used so
    the validation sample size is derived from the interval we intend to quote
    rather than picked as a round number.

    `expected_proportion` is the accuracy you expect to measure; 0.5 is the
    worst case and gives the largest n. Assuming a higher value gives a smaller
    sample but makes the interval conditional on that assumption, so state it.
    """
    if not 0.0 < half_width < 1.0:
        raise ValueError("half_width must lie in (0, 1)")
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must lie in (0, 1)")

    z = NormalDist().inv_cdf(1.0 - (1.0 - confidence) / 2.0)
    variance = expected_proportion * (1.0 - expected_proportion)
    unbounded = (z**2) * variance / (half_width**2)

    if population is not None and population > 0:
        unbounded = unbounded / (1.0 + (unbounded - 1.0) / population)
    return max(1, ceil(unbounded))
