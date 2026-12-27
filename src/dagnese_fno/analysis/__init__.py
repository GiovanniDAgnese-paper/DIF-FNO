"""A-priori analysis: what a chart can and cannot buy, computed before training."""

from .adaptivity import (
    AdaptivityIndex,
    adaptivity_index,
    best_approximation,
    best_approximation_floor,
    optimal_linear_floor,
    oracle_chart,
    relative_errors,
    representation_study,
    round_trip,
    shared_oracle_chart,
)

__all__ = [
    "AdaptivityIndex",
    "adaptivity_index",
    "best_approximation",
    "best_approximation_floor",
    "optimal_linear_floor",
    "oracle_chart",
    "relative_errors",
    "representation_study",
    "round_trip",
    "shared_oracle_chart",
]
