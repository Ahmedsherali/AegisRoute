"""Iterative Deepening Search (IDS) algorithm implementation."""

from __future__ import annotations

from typing import Dict, List, Tuple

from aegisroute.core.models import ALGORITHM_IDS, DEFAULT_IDS_MAX_DEPTH, GridModel
from aegisroute.search.result import (
    DepthLimitedOutcome,
    SearchNode,
    SearchResult,
    build_search_result,
    get_valid_moves,
)


# What it does : One depth-limited DFS pass used by IDS.
# Inputs       : grid_model, start_position, goal_position, depth_limit (deepest
#                step count allowed), allow_diagonal and safe_buffer.
# Returns      : A DepthLimitedOutcome (goal node or None, order explored,
#                counts, and whether the limit cut off any unexplored cell).
# Steps        : 1) Use an explicit stack. 2) A cell is expanded again only
#                when reached at a shallower depth than before (this keeps the
#                pass fast on grids). 3) Nodes at the limit are not expanded.
#                4) After the pass, look for limit-depth cells that still have
#                unseen neighbors; if any exist the limit really cut something off.
def depth_limited_search(
    grid_model: GridModel,
    start_position: Tuple[int, int],
    goal_position: Tuple[int, int],
    depth_limit: int,
    allow_diagonal: bool = False,
    safe_buffer: bool = False,
) -> DepthLimitedOutcome:
    allowed_positions = (start_position, goal_position)

    outcome = DepthLimitedOutcome()
    outcome.peak_frontier_size = 1
    stack: List[SearchNode] = [SearchNode(start_position, None, 0.0, 0)]
    shallowest_depth: Dict[Tuple[int, int], int] = {}

    while stack:
        node = stack.pop()
        known_depth = shallowest_depth.get(node.position)
        if known_depth is not None and known_depth <= node.depth:
            continue
        shallowest_depth[node.position] = node.depth

        outcome.visited_order.append(node.position)
        outcome.expanded_count += 1
        newly_added: List[Tuple[int, int]] = []
        outcome.frontier_added_per_step.append(newly_added)

        if node.position == goal_position:
            outcome.goal_node = node
            return outcome

        if node.depth >= depth_limit:
            continue

        moves = get_valid_moves(
            grid_model, node.position, allow_diagonal, safe_buffer, allowed_positions
        )
        for next_position, step_cost in reversed(moves):
            known_next_depth = shallowest_depth.get(next_position)
            if known_next_depth is None or known_next_depth > node.depth + 1:
                stack.append(
                    SearchNode(
                        next_position, node, node.g_cost + step_cost, node.depth + 1
                    )
                )
                newly_added.append(next_position)

        if len(stack) > outcome.peak_frontier_size:
            outcome.peak_frontier_size = len(stack)

    for position, depth in shallowest_depth.items():
        if depth == depth_limit:
            for next_position, step_cost in get_valid_moves(
                grid_model, position, allow_diagonal, safe_buffer, allowed_positions
            ):
                if next_position not in shallowest_depth:
                    outcome.cutoff_occurred = True
                    return outcome
    return outcome


# What it does : Iterative Deepening Search. Repeats a depth-limited DFS with
#                limit 0, 1, 2, ... so it finds the fewest-steps route using
#                little memory, but ignores terrain cost.
# Inputs       : grid_model, start_position, goal_position, allow_diagonal,
#                max_depth (safeguard that stops the loop) and safe_buffer.
# Returns      : A SearchResult. nodes_explored counts expansions over ALL
#                passes; visited_order holds only the last pass (what is animated).
# Steps        : 1) Start with depth limit 0. 2) Run one depth-limited pass.
#                3) If it found the goal, return it. 4) If the pass was never
#                cut off by the limit, nothing deeper exists, so report No Path.
#                5) Otherwise raise the limit by 1 and repeat. 6) If the
#                limit passes max_depth, report a Depth Cutoff failure.
def search_ids(
    grid_model: GridModel,
    start_position: Tuple[int, int],
    goal_position: Tuple[int, int],
    allow_diagonal: bool = False,
    max_depth: int = DEFAULT_IDS_MAX_DEPTH,
    safe_buffer: bool = False,
) -> SearchResult:
    total_expanded = 0
    peak_frontier_size = 1
    depth_limit = 0
    last_outcome = DepthLimitedOutcome()

    while depth_limit <= max_depth:
        outcome = depth_limited_search(
            grid_model,
            start_position,
            goal_position,
            depth_limit,
            allow_diagonal,
            safe_buffer,
        )
        last_outcome = outcome
        total_expanded += outcome.expanded_count
        if outcome.peak_frontier_size > peak_frontier_size:
            peak_frontier_size = outcome.peak_frontier_size

        if outcome.goal_node is not None:
            return build_search_result(
                grid_model,
                ALGORITHM_IDS,
                outcome.goal_node,
                outcome.visited_order,
                outcome.frontier_added_per_step,
                total_expanded,
                peak_frontier_size,
            )
        if not outcome.cutoff_occurred:
            return build_search_result(
                grid_model,
                ALGORITHM_IDS,
                None,
                outcome.visited_order,
                outcome.frontier_added_per_step,
                total_expanded,
                peak_frontier_size,
            )
        depth_limit += 1

    return build_search_result(
        grid_model,
        ALGORITHM_IDS,
        None,
        last_outcome.visited_order,
        last_outcome.frontier_added_per_step,
        total_expanded,
        peak_frontier_size,
        depth_cutoff=True,
        max_depth=max_depth,
    )
