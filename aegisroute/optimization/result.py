"""Optimization result dataclass and pairwise A* route evaluation helpers."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Tuple

from aegisroute.core.models import ALGORITHM_ASTAR, HEURISTIC_MANHATTAN
from aegisroute.search.engine import SearchEngine


@dataclass
class OptimizationResult:
    """Stores the best victim visit sequence and cost/runtime comparison."""

    optimizer_name: str
    best_order: List[Tuple[int, int]] = field(default_factory=list)
    best_cost: float = 0.0
    feasible: bool = True
    runtime_ms: float = 0.0
    generations_or_steps: int = 0
    initial_cost: float = 0.0
    comparison_summary: str = ""


# What it does : Computes pairwise A* path costs between anchor_start, every
#                victim and goal_pos so route evaluation runs in O(1) per leg.
# Inputs       : search_engine, anchor_start (Medkit if placed else Start),
#                victims list, goal_pos, heuristic_name, allow_diagonal, safe_buffer.
# Returns      : Dictionary mapping (point_a, point_b) -> A* total_cost (or inf).
# Steps        : 1) Collect all unique points [anchor_start] + victims + [goal_pos].
#                2) For each ordered pair (u, v) where u != v, run A* and record
#                its total_cost (or math.inf when unreachable).
def build_pairwise_astar_costs(
    search_engine: SearchEngine,
    anchor_start: Tuple[int, int],
    victims: List[Tuple[int, int]],
    goal_pos: Tuple[int, int],
    heuristic_name: str = HEURISTIC_MANHATTAN,
    allow_diagonal: bool = False,
    safe_buffer: bool = False,
) -> Dict[Tuple[Tuple[int, int], Tuple[int, int]], float]:
    points: List[Tuple[int, int]] = [anchor_start]
    for victim in victims:
        if victim not in points:
            points.append(victim)
    if goal_pos not in points:
        points.append(goal_pos)

    pair_costs: Dict[Tuple[Tuple[int, int], Tuple[int, int]], float] = {}
    for source in points:
        for target in points:
            if source == target:
                pair_costs[(source, target)] = 0.0
                continue
            res = search_engine.run(
                ALGORITHM_ASTAR,
                heuristic_name=heuristic_name,
                allow_diagonal=allow_diagonal,
                start_pos=source,
                goal_pos=target,
                safe_buffer=safe_buffer,
            )
            pair_costs[(source, target)] = res.total_cost if res.found else math.inf
    return pair_costs


# What it does : Sums pairwise A* leg costs for one candidate victim visit order.
# Inputs       : order (list of victim coordinates), anchor_start, goal_pos,
#                and precomputed pair_costs dictionary.
# Returns      : Total route cost as float, or math.inf if any leg is blocked.
# Steps        : 1) If order is empty, return cost directly from anchor_start
#                to goal_pos. 2) Sum anchor_start -> order[0], each consecutive
#                victim pair, and order[-1] -> goal_pos. 3) Return math.inf
#                immediately if any leg cost is infinite.
def evaluate_victim_route(
    order: List[Tuple[int, int]],
    anchor_start: Tuple[int, int],
    goal_pos: Tuple[int, int],
    pair_costs: Dict[Tuple[Tuple[int, int], Tuple[int, int]], float],
) -> float:
    if not order:
        return pair_costs.get((anchor_start, goal_pos), math.inf)

    total_cost = pair_costs.get((anchor_start, order[0]), math.inf)
    if math.isinf(total_cost):
        return math.inf

    for idx in range(len(order) - 1):
        leg_cost = pair_costs.get((order[idx], order[idx + 1]), math.inf)
        if math.isinf(leg_cost):
            return math.inf
        total_cost += leg_cost

    last_leg = pair_costs.get((order[-1], goal_pos), math.inf)
    if math.isinf(last_leg):
        return math.inf
    return total_cost + last_leg


# What it does : Converts a route cost into a GA fitness score (higher is better).
# Inputs       : route_cost - total cost of the candidate route.
# Returns      : 1 / route_cost for finite positive costs, 1.0 for zero, 0.0 for inf.
# Steps        : 1) Return 0.0 when unreachable (infinite cost).
#                2) Return 1.0 when cost is zero. 3) Otherwise return 1.0 / cost.
def compute_route_fitness(route_cost: float) -> float:
    if math.isinf(route_cost):
        return 0.0
    if route_cost <= 0.0:
        return 1.0
    return 1.0 / route_cost
