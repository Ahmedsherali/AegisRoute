"""Uniform Cost Search (UCS) algorithm implementation."""

from __future__ import annotations

import heapq
from typing import Dict, List, Tuple

from aegisroute.core.models import ALGORITHM_UCS, GridModel
from aegisroute.search.result import (
    SearchNode,
    SearchResult,
    build_search_result,
    get_valid_moves,
)


# What it does : Uniform Cost Search. Always expands the cheapest node so far
#                (smallest g), so it returns the minimum-cost route.
# Inputs       : grid_model, start_position, goal_position, allow_diagonal and safe_buffer.
# Returns      : A SearchResult.
# Steps        : 1) Put the start in a min-heap ordered by g. 2) Pop the
#                cheapest node; skip it if a cheaper copy was already expanded.
#                3) Record it, stop if it is the goal. 4) For each neighbor
#                compute new g = g + step cost, and push it if it is cheaper
#                than any known g. 5) Track the biggest heap size.
def search_ucs(
    grid_model: GridModel,
    start_position: Tuple[int, int],
    goal_position: Tuple[int, int],
    allow_diagonal: bool = False,
    safe_buffer: bool = False,
) -> SearchResult:
    allowed_positions = (start_position, goal_position)

    tie_breaker = 0
    heap: list = []
    heapq.heappush(
        heap, (0.0, tie_breaker, SearchNode(start_position, None, 0.0, 0))
    )
    best_g_cost: Dict[Tuple[int, int], float] = {start_position: 0.0}
    expanded = set()

    visited_order: List[Tuple[int, int]] = []
    frontier_added: List[List[Tuple[int, int]]] = []
    peak_frontier_size = 1

    while heap:
        popped_g_cost, _, node = heapq.heappop(heap)
        if node.position in expanded:
            continue
        expanded.add(node.position)
        visited_order.append(node.position)
        newly_added: List[Tuple[int, int]] = []
        frontier_added.append(newly_added)

        if node.position == goal_position:
            return build_search_result(
                grid_model,
                ALGORITHM_UCS,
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
                tie_breaker += 1
                next_node = SearchNode(
                    next_position, node, new_g_cost, node.depth + 1
                )
                heapq.heappush(heap, (new_g_cost, tie_breaker, next_node))
                newly_added.append(next_position)

        if len(heap) > peak_frontier_size:
            peak_frontier_size = len(heap)

    return build_search_result(
        grid_model,
        ALGORITHM_UCS,
        None,
        visited_order,
        frontier_added,
        len(visited_order),
        peak_frontier_size,
    )
