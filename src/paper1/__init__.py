"""
paper1: Multi-UAV coverage path planning based on balanced graph partitioning.

The package exposes a small public API, but importing it should not eagerly pull in
the full runner / simulation dependency chain. Keep the top-level exports lazy so
geometry-only modules and tests can be imported in isolation.
"""

from __future__ import annotations

from importlib import import_module

_LAZY_EXPORTS = {
    "CandidatePattern": (".paper2_candidate_patterns", "CandidatePattern"),
    "ConvexCell": (".polygon_cells", "ConvexCell"),
    "ConvexDecompositionResult": (".polygon_convex_decomposition", "ConvexDecompositionResult"),
    "FusionPlanConfig": (".fusion_config", "FusionPlanConfig"),
    "MacroVisitOrder": (".paper2_ordering", "MacroVisitOrder"),
    "SharedBoundary": (".polygon_cells", "SharedBoundary"),
    "TaskGraphNode": (".polygon_cells", "TaskGraphNode"),
    "TourSolution": (".paper2_tour_solution", "TourSolution"),
    "USVSurveyConfig": (".fusion_config", "USVSurveyConfig"),
    "build_initial_macro_order_nearest_neighbor": (
        ".paper2_ordering",
        "build_initial_macro_order_nearest_neighbor",
    ),
    "decompose_region_convex_bisect": (".polygon_convex_decomposition", "decompose_region_convex_bisect"),
    "decompose_polygon_vertex_edge": (".polygon_convex_decomposition", "decompose_polygon_vertex_edge"),
    "generate_candidate_patterns_mvp": (".paper2_candidate_patterns", "generate_candidate_patterns_mvp"),
    "run_paper1": (".runner", "run"),
}

__all__ = sorted(_LAZY_EXPORTS)


def __getattr__(name: str):
    try:
        module_name, attr_name = _LAZY_EXPORTS[name]
    except KeyError as exc:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}") from exc
    value = getattr(import_module(module_name, __name__), attr_name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
