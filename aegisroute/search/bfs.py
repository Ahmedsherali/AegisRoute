"""Breadth-First Search (BFS) algorithm implementation."""

from __future__ import annotations

from collections import deque
from typing import List, Tuple

from aegisroute.core.models import ALGORITHM_BFS, GridModel
from aegisroute.search.result import (
    SearchNode,
    SearchResult,
    build_search_result,
    get_valid_moves,
)


# What it does : Breadth-First Search. Uses a FIFO queue and treats every step
#                as 1, ignoring terrain cost, so it finds the fewest-steps
#                route (which can be expensive on rubble / flood).
# Inputs       : grid_model, start_position, goal_position, allow_diagonal and safe_buffer.
# Returns      : A SearchResult.
# Steps        : 1) Put the start in a queue. 2) Take the oldest node, record
#                it as explored, stop if it is the goal. 3) Add every unseen
#                neighbor to the back of the queue. 4) Track the biggest queue
#                size. 5) If the queue empties, there is no path.
def search_bfs(
    grid_model: GridModel,
    start_position: Tuple[int, int],
    goal_position: Tuple[int, int],
    allow_diagonal: bool = False,
    safe_buffer: bool = False,
) -> SearchResult:
    allowed_positions = (start_position, goal_position)

    queue: deque = deque()
    queue.append(SearchNode(start_position, None, 0.0, 0))
    discovered = {start_position}

    visited_order: List[Tuple[int, int]] = []
    frontier_added: List[List[Tuple[int, int]]] = []
    peak_frontier_size = 1

    while queue:
        node = queue.popleft()
        visited_order.append(node.position)
        newly_added: List[Tuple[int, int]] = []
        frontier_added.append(newly_added)

        if node.position == goal_position:
            return build_search_result(
                grid_model,
                ALGORITHM_BFS,
                node,
                visited_order,
                frontier_added,
                len(visited_order),
                peak_frontier_size,
            )

        for next_position, step_cost in get_valid_moves(
            grid_model, node.position, allow_diagonal, safe_buffer, allowed_positions
        ):
            if next_position not in discovered:
                discovered.add(next_position)
                queue.append(
                    SearchNode(
                        next_position, node, node.g_cost + step_cost, node.depth + 1
                    )
                )
                newly_added.append(next_position)

        if len(queue) > peak_frontier_size:
            peak_frontier_size = len(queue)

    return build_search_result(
        grid_model,
        ALGORITHM_BFS,
        None,
        visited_order,
        frontier_added,
        len(visited_order),
        peak_frontier_size,
    )
