"""Hill Climbing local search optimizer for multi-victim rescue stop ordering."""

from __future__ import annotations

import math
import time
from typing import Dict, List, Optional, Tuple

from aegisroute.core.models import HEURISTIC_MANHATTAN, OPTIMIZER_HC
from aegisroute.optimization.result import (
    OptimizationResult,
    build_pairwise_astar_costs,
    evaluate_victim_route,
)
from aegisroute.search.engine import SearchEngine


class HillClimbingOptimizer:
    """Optimizes victim visit order by swapping pairs until no swap improves cost."""

    # What it does : Configures the Hill Climbing local search optimizer.
    # Inputs       : max_iterations - safety limit on uphill/improving moves.
    # Returns      : Nothing.
    # Steps        : 1) Save max_iterations.
    def __init__(self, max_iterations: int = 200) -> None:
        self.max_iterations: int = max_iterations

    # What it does : Improves the victim visit order using steepest-descent swaps.
    # Inputs       : search_engine, anchor_start, victims list, goal_pos,
    #                heuristic_name, allow_diagonal, safe_buffer and optional pair_costs.
    # Returns      : An OptimizationResult with best_order, best_cost and steps taken.
    # Steps        : 1) Build pairwise A* cost lookup if not provided.
    #                2) Start from the initial victim order. 3) Repeatedly check
    #                every pair swap (i, j) and accept the swap that lowers cost
    #                the most. 4) Stop when no swap improves the cost.
    def optimize(
        self,
        search_engine: SearchEngine,
        anchor_start: Tuple[int, int],
        victims: List[Tuple[int, int]],
        goal_pos: Tuple[int, int],
        heuristic_name: str = HEURISTIC_MANHATTAN,
        allow_diagonal: bool = False,
        safe_buffer: bool = False,
        pair_costs: Optional[Dict[Tuple[Tuple[int, int], Tuple[int, int]], float]] = None,
    ) -> OptimizationResult:
        started_at = time.perf_counter()
        if pair_costs is None:
            pair_costs = build_pairwise_astar_costs(
                search_engine,
                anchor_start,
                victims,
                goal_pos,
                heuristic_name=heuristic_name,
                allow_diagonal=allow_diagonal,
                safe_buffer=safe_buffer,
            )

        current_order = list(victims)
        initial_cost = evaluate_victim_route(
            current_order, anchor_start, goal_pos, pair_costs
        )
        current_cost = initial_cost
        steps = 0

        if len(current_order) >= 2:
            for _ in range(self.max_iterations):
                best_neighbor = None
                best_neighbor_cost = current_cost
                count = len(current_order)
                for i in range(count):
                    for j in range(i + 1, count):
                        candidate = list(current_order)
                        candidate[i], candidate[j] = candidate[j], candidate[i]
                        cand_cost = evaluate_victim_route(
                            candidate, anchor_start, goal_pos, pair_costs
                        )
                        if cand_cost < best_neighbor_cost - 1e-9:
                            best_neighbor_cost = cand_cost
                            best_neighbor = candidate

                if best_neighbor is None:
                    break
                current_order = best_neighbor
                current_cost = best_neighbor_cost
                steps += 1

        elapsed_ms = (time.perf_counter() - started_at) * 1000.0
        return OptimizationResult(
            optimizer_name=OPTIMIZER_HC,
            best_order=current_order,
            best_cost=current_cost,
            feasible=not math.isinf(current_cost),
            runtime_ms=elapsed_ms,
            generations_or_steps=steps,
            initial_cost=initial_cost,
        )
