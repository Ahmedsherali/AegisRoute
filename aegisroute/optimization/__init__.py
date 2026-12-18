"""Optimization subpackage exposing GeneticRouteOptimizer and HillClimbingOptimizer."""

from aegisroute.optimization.genetic_algorithm import GeneticRouteOptimizer
from aegisroute.optimization.hill_climbing import HillClimbingOptimizer
from aegisroute.optimization.result import (
    OptimizationResult,
    build_pairwise_astar_costs,
    compute_route_fitness,
    evaluate_victim_route,
)

__all__ = [
    "OptimizationResult",
    "GeneticRouteOptimizer",
    "HillClimbingOptimizer",
    "build_pairwise_astar_costs",
    "evaluate_victim_route",
    "compute_route_fitness",
]
