"""Depth-First Search (DFS) algorithm implementation."""

from __future__ import annotations

from typing import List, Tuple

from aegisroute.core.models import ALGORITHM_DFS, GridModel
from aegisroute.search.result import (
    SearchNode,
    SearchResult,
    build_search_result,
    get_valid_moves,
)


# What it does : Depth-First Search. Uses an explicit LIFO stack, so it dives
#                deep first and usually returns a long, non-optimal route.
# Inputs       : grid_model, start_position, goal_position, allow_diagonal and safe_buffer.
# Returns      : A SearchResult.
# Steps        : 1) Put the start on a stack. 2) Pop the newest node and skip
#                it if already explored. 3) Record it, stop if it is the goal.
#                4) Push all unexplored neighbors on top of the stack.
#                5) Track the biggest stack size. 6) Empty stack means no path.
def search_dfs(
    grid_model: GridModel,
    start_position: Tuple[int, int],
    goal_position: Tuple[int, int],
    allow_diagonal: bool = False,
    safe_buffer: bool = False,
) -> SearchResult:
    allowed_positions = (start_position, goal_position)

    stack: List[SearchNode] = [SearchNode(start_position, None, 0.0, 0)]
    explored = set()

    visited_order: List[Tuple[int, int]] = []
    frontier_added: List[List[Tuple[int, int]]] = []
    peak_frontier_size = 1

    while stack:
        node = stack.pop()
        if node.position in explored:
            continue
        explored.add(node.position)
        visited_order.append(node.position)
        newly_added: List[Tuple[int, int]] = []
        frontier_added.append(newly_added)

        if node.position == goal_position:
            return build_search_result(
                grid_model,
                ALGORITHM_DFS,
                node,
                visited_order,
                frontier_added,
                len(visited_order),
                peak_frontier_size,
            )

        moves = get_valid_moves(
            grid_model, node.position, allow_diagonal, safe_buffer, allowed_positions
        )
        for next_position, step_cost in reversed(moves):
            if next_position not in explored:
                stack.append(
                    SearchNode(
                        next_position, node, node.g_cost + step_cost, node.depth + 1
                    )
                )
                newly_added.append(next_position)

        if len(stack) > peak_frontier_size:
            peak_frontier_size = len(stack)

    return build_search_result(
        grid_model,
        ALGORITHM_DFS,
        None,
        visited_order,
        frontier_added,
        len(visited_order),
        peak_frontier_size,
    )
