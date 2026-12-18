"""A* Search algorithm implementation with Manhattan and Euclidean heuristics."""

from __future__ import annotations

import heapq
import math
from typing import Dict, List, Optional, Tuple

from aegisroute.core.models import (
    ALGORITHM_ASTAR,
    DIAGONAL_COST_FACTOR,
    HEURISTIC_EUCLIDEAN,
    HEURISTIC_MANHATTAN,
    MIN_TERRAIN_COST,
    GridModel,
)
from aegisroute.search.result import (
    SearchNode,
    SearchResult,
    build_search_result,
    get_valid_moves,
)


# What it does : Estimates the cheapest remaining cost from a cell to a target.
# Inputs       : grid_model, position (row, col), heuristic_name, allow_diagonal
#                and optional goal_pos (defaults to the grid Goal).
# Returns      : A float that never overestimates the true remaining cost.
# Steps        : 1) Measure the row gap and column gap to the target.
#                2) Euclidean: straight-line distance times the cheapest
#                terrain cost. 3) Manhattan: (row gap + col gap) times the
#                cheapest terrain cost; with diagonals it is multiplied by
#                sqrt(2)/2 because one diagonal step costs sqrt(2) but covers
#                a Manhattan distance of 2, so this keeps it admissible.
def calculate_heuristic(
    grid_model: GridModel,
    position: Tuple[int, int],
    heuristic_name: str,
    allow_diagonal: bool,
    goal_pos: Optional[Tuple[int, int]] = None,
) -> float:
    target = goal_pos if goal_pos is not None else grid_model.goal_pos
    goal_row, goal_col = target
    row_gap = abs(position[0] - goal_row)
    col_gap = abs(position[1] - goal_col)

    if heuristic_name == HEURISTIC_EUCLIDEAN:
        return math.sqrt(row_gap * row_gap + col_gap * col_gap) * MIN_TERRAIN_COST

    manhattan_distance = (row_gap + col_gap) * MIN_TERRAIN_COST
    if allow_diagonal:
        return manhattan_distance * (DIAGONAL_COST_FACTOR / 2.0)
    return float(manhattan_distance)


# What it does : A* Search. Expands the node with the smallest f = g + h, where
#                h is an admissible Manhattan or Euclidean estimate, so it
#                returns the minimum-cost route while exploring fewer cells than UCS.
# Inputs       : grid_model, start_position, goal_position, heuristic_name,
#                allow_diagonal and safe_buffer.
# Returns      : A SearchResult.
# Steps        : 1) Put the start in a min-heap ordered by f. 2) Pop the node
#                with the lowest f; skip it if already expanded. 3) Record it,
#                stop if it is the goal. 4) For each neighbor compute new g,
#                and when it is cheaper than any known g, push it with
#                f = new g + heuristic. 5) Track the biggest heap size.
def search_astar(
    grid_model: GridModel,
    start_position: Tuple[int, int],
    goal_position: Tuple[int, int],
    heuristic_name: str = HEURISTIC_MANHATTAN,
    allow_diagonal: bool = False,
    safe_buffer: bool = False,
) -> SearchResult:
    allowed_positions = (start_position, goal_position)

    start_h_cost = calculate_heuristic(
        grid_model, start_position, heuristic_name, allow_diagonal, goal_pos=goal_position
    )
    tie_breaker = 0
    heap: list = []
    heapq.heappush(
        heap, (start_h_cost, tie_breaker, SearchNode(start_position, None, 0.0, 0))
    )
    best_g_cost: Dict[Tuple[int, int], float] = {start_position: 0.0}
    expanded = set()

    visited_order: List[Tuple[int, int]] = []
    frontier_added: List[List[Tuple[int, int]]] = []
    peak_frontier_size = 1

    while heap:
        popped_f_cost, _, node = heapq.heappop(heap)
        if node.position in expanded:
            continue
        expanded.add(node.position)
        visited_order.append(node.position)
        newly_added: List[Tuple[int, int]] = []
        frontier_added.append(newly_added)

        if node.position == goal_position:
            return build_search_result(
                grid_model,
                ALGORITHM_ASTAR,
                node,
                visited_order,
                frontier_added,
                len(visited_order),
                peak_frontier_size,
            )

        for next_position, step_cost in get_valid_moves(
            grid_model, node.position, allow_diagonal, safe_buffer, allowed_positions
        ):
            new_g_cost = node.g_cost + step_cost
            known_g_cost = best_g_cost.get(next_position)
            if known_g_cost is None or new_g_cost < known_g_cost:
                best_g_cost[next_position] = new_g_cost
                h_cost = calculate_heuristic(
                    grid_model,
                    next_position,
                    heuristic_name,
                    allow_diagonal,
                    goal_pos=goal_position,
                )
                tie_breaker += 1
                next_node = SearchNode(
                    next_position, node, new_g_cost, node.depth + 1
                )
                heapq.heappush(heap, (new_g_cost + h_cost, tie_breaker, next_node))
                newly_added.append(next_position)

        if len(heap) > peak_frontier_size:
            peak_frontier_size = len(heap)

    return build_search_result(
        grid_model,
        ALGORITHM_ASTAR,
        None,
        visited_order,
        frontier_added,
        len(visited_order),
        peak_frontier_size,
    )
