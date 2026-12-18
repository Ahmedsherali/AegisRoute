"""SearchEngine dispatcher running BFS, DFS, IDS, UCS, and A* on a GridModel."""

from __future__ import annotations

import time
from typing import List, Optional, Tuple

from aegisroute.core.models import (
    ALGORITHM_BFS,
    ALGORITHM_DFS,
    ALGORITHM_IDS,
    ALGORITHM_NAMES,
    ALGORITHM_UCS,
    HEURISTIC_MANHATTAN,
    GridModel,
)
from aegisroute.search.astar import calculate_heuristic, search_astar
from aegisroute.search.bfs import search_bfs
from aegisroute.search.dfs import search_dfs
from aegisroute.search.ids import depth_limited_search, search_ids
from aegisroute.search.result import (
    DepthLimitedOutcome,
    SearchNode,
    SearchResult,
    build_search_result,
    calculate_path_cost,
    get_valid_moves,
    is_adjacent_to_wall,
    is_open_cell,
    is_unblocked_cell,
    rebuild_path,
)
from aegisroute.search.ucs import search_ucs


class SearchEngine:
    """Runs BFS, DFS, IDS, UCS and A* on a GridModel and reports consistent metrics."""

    # What it does : Creates a search engine for one grid.
    # Inputs       : grid_model - the GridModel to search (read only).
    # Returns      : Nothing.
    # Steps        : 1) Remember the grid model.
    def __init__(self, grid_model: GridModel) -> None:
        self.grid_model: GridModel = grid_model

    # What it does : Runs one algorithm from Start to Goal (custom or grid default).
    # Inputs       : algorithm ("BFS","DFS","IDS","UCS","A*"), heuristic_name
    #                ("Manhattan" or "Euclidean", used by A* only), allow_diagonal
    #                (True for 8-way movement), max_depth (IDS safeguard),
    #                start_pos, goal_pos (optional overrides) and safe_buffer
    #                (True to avoid cells orthogonally next to walls/fire).
    # Returns      : A SearchResult filled with path, metrics and status.
    # Steps        : 1) Note the start time and pick default endpoints if omitted.
    #                2) Call the matching algorithm method. 3) Store elapsed ms.
    def run(
        self,
        algorithm: str,
        heuristic_name: str = HEURISTIC_MANHATTAN,
        allow_diagonal: bool = False,
        max_depth: Optional[int] = None,
        start_pos: Optional[Tuple[int, int]] = None,
        goal_pos: Optional[Tuple[int, int]] = None,
        safe_buffer: bool = False,
    ) -> SearchResult:
        if algorithm not in ALGORITHM_NAMES:
            raise ValueError(f"Unknown algorithm: {algorithm!r}")
        if max_depth is None:
            max_depth = self.grid_model.rows * self.grid_model.cols

        active_start = start_pos if start_pos is not None else self.grid_model.start_pos
        active_goal = goal_pos if goal_pos is not None else self.grid_model.goal_pos

        started_at = time.perf_counter()
        if algorithm == ALGORITHM_BFS:
            result = self._search_bfs(active_start, active_goal, allow_diagonal, safe_buffer)
        elif algorithm == ALGORITHM_DFS:
            result = self._search_dfs(active_start, active_goal, allow_diagonal, safe_buffer)
        elif algorithm == ALGORITHM_IDS:
            result = self._search_ids(
                active_start, active_goal, allow_diagonal, max_depth, safe_buffer
            )
        elif algorithm == ALGORITHM_UCS:
            result = self._search_ucs(active_start, active_goal, allow_diagonal, safe_buffer)
        else:
            result = self._search_astar(
                active_start, active_goal, heuristic_name, allow_diagonal, safe_buffer
            )
        result.runtime_ms = (time.perf_counter() - started_at) * 1000.0
        return result

    # What it does : Estimates the cheapest remaining cost from a cell to a target.
    # Inputs       : position (row, col), heuristic_name, allow_diagonal and
    #                optional goal_pos (defaults to the grid Goal).
    # Returns      : A float that never overestimates the true remaining cost.
    # Steps        : 1) Delegate to calculate_heuristic in aegisroute.search.astar.
    def calculate_heuristic(
        self,
        position: Tuple[int, int],
        heuristic_name: str,
        allow_diagonal: bool,
        goal_pos: Optional[Tuple[int, int]] = None,
    ) -> float:
        return calculate_heuristic(
            self.grid_model, position, heuristic_name, allow_diagonal, goal_pos=goal_pos
        )

    # What it does : Checks whether a cell has a wall / fire cell right next to it.
    # Inputs       : row and col of the cell to test.
    # Returns      : True if any cardinal neighbor (N, S, E, W) is a wall.
    # Steps        : 1) Delegate to is_adjacent_to_wall on self.grid_model.
    def _is_adjacent_to_wall(self, row: int, col: int) -> bool:
        return is_adjacent_to_wall(self.grid_model, row, col)

    # What it does : Checks whether a cell is inside the grid and not a wall.
    # Inputs       : row and col.
    # Returns      : True if passable (ignores the safe buffer rule).
    # Steps        : 1) Delegate to is_unblocked_cell on self.grid_model.
    def _is_unblocked_cell(self, row: int, col: int) -> bool:
        return is_unblocked_cell(self.grid_model, row, col)

    # What it does : Checks whether a grid position can be entered during search.
    # Inputs       : row, col, safe_buffer flag, and allowed_positions.
    # Returns      : True if open and allowed by the hazard buffer rule.
    # Steps        : 1) Delegate to is_open_cell on self.grid_model.
    def _is_open(
        self,
        row: int,
        col: int,
        safe_buffer: bool = False,
        allowed_positions: Tuple[Tuple[int, int], ...] = (),
    ) -> bool:
        return is_open_cell(
            self.grid_model, row, col, safe_buffer, allowed_positions
        )

    # What it does : Lists every legal move from a position with its step cost.
    # Inputs       : position (row, col), allow_diagonal, safe_buffer and allowed_positions.
    # Returns      : A list of (next_position, step_cost) pairs.
    # Steps        : 1) Delegate to get_valid_moves on self.grid_model.
    def _get_moves(
        self,
        position: Tuple[int, int],
        allow_diagonal: bool,
        safe_buffer: bool = False,
        allowed_positions: Tuple[Tuple[int, int], ...] = (),
    ) -> List[Tuple[Tuple[int, int], float]]:
        return get_valid_moves(
            self.grid_model, position, allow_diagonal, safe_buffer, allowed_positions
        )

    # What it does : Adds up the real terrain cost along a finished path.
    # Inputs       : path - list of (row, col) from Start to Goal.
    # Returns      : The total cost as a float (0.0 for an empty path).
    # Steps        : 1) Delegate to calculate_path_cost on self.grid_model.
    def _calculate_path_cost(self, path: List[Tuple[int, int]]) -> float:
        return calculate_path_cost(self.grid_model, path)

    # What it does : Walks back through parent links to build the route.
    # Inputs       : goal_node - the SearchNode that reached the Goal.
    # Returns      : A list of (row, col) from Start to Goal.
    # Steps        : 1) Delegate to rebuild_path.
    def _rebuild_path(self, goal_node: SearchNode) -> List[Tuple[int, int]]:
        return rebuild_path(goal_node)

    # What it does : Packs the raw outcome of an algorithm into a SearchResult.
    # Inputs       : algorithm name, goal_node, visited_order, frontier_added,
    #                nodes_explored, peak_frontier_size, depth_cutoff and max_depth.
    # Returns      : A SearchResult.
    # Steps        : 1) Delegate to build_search_result on self.grid_model.
    def _build_result(
        self,
        algorithm: str,
        goal_node: Optional[SearchNode],
        visited_order: List[Tuple[int, int]],
        frontier_added: List[List[Tuple[int, int]]],
        nodes_explored: int,
        peak_frontier_size: int,
        depth_cutoff: bool = False,
        max_depth: int = 0,
    ) -> SearchResult:
        return build_search_result(
            self.grid_model,
            algorithm,
            goal_node,
            visited_order,
            frontier_added,
            nodes_explored,
            peak_frontier_size,
            depth_cutoff=depth_cutoff,
            max_depth=max_depth,
        )

    # What it does : Runs Breadth-First Search on the grid.
    # Inputs       : start_position, goal_position, allow_diagonal and safe_buffer.
    # Returns      : A SearchResult.
    # Steps        : 1) Delegate to search_bfs in aegisroute.search.bfs.
    def _search_bfs(
        self,
        start_position: Tuple[int, int],
        goal_position: Tuple[int, int],
        allow_diagonal: bool,
        safe_buffer: bool = False,
    ) -> SearchResult:
        return search_bfs(
            self.grid_model, start_position, goal_position, allow_diagonal, safe_buffer
        )

    # What it does : Runs Depth-First Search on the grid.
    # Inputs       : start_position, goal_position, allow_diagonal and safe_buffer.
    # Returns      : A SearchResult.
    # Steps        : 1) Delegate to search_dfs in aegisroute.search.dfs.
    def _search_dfs(
        self,
        start_position: Tuple[int, int],
        goal_position: Tuple[int, int],
        allow_diagonal: bool,
        safe_buffer: bool = False,
    ) -> SearchResult:
        return search_dfs(
            self.grid_model, start_position, goal_position, allow_diagonal, safe_buffer
        )

    # What it does : Runs Iterative Deepening Search on the grid.
    # Inputs       : start_position, goal_position, allow_diagonal, max_depth and safe_buffer.
    # Returns      : A SearchResult.
    # Steps        : 1) Delegate to search_ids in aegisroute.search.ids.
    def _search_ids(
        self,
        start_position: Tuple[int, int],
        goal_position: Tuple[int, int],
        allow_diagonal: bool,
        max_depth: int,
        safe_buffer: bool = False,
    ) -> SearchResult:
        return search_ids(
            self.grid_model,
            start_position,
            goal_position,
            allow_diagonal,
            max_depth,
            safe_buffer,
        )

    # What it does : Runs one depth-limited DFS pass for IDS.
    # Inputs       : start_position, goal_position, depth_limit, allow_diagonal and safe_buffer.
    # Returns      : A DepthLimitedOutcome.
    # Steps        : 1) Delegate to depth_limited_search in aegisroute.search.ids.
    def _depth_limited_search(
        self,
        start_position: Tuple[int, int],
        goal_position: Tuple[int, int],
        depth_limit: int,
        allow_diagonal: bool,
        safe_buffer: bool = False,
    ) -> DepthLimitedOutcome:
        return depth_limited_search(
            self.grid_model,
            start_position,
            goal_position,
            depth_limit,
            allow_diagonal,
            safe_buffer,
        )

    # What it does : Runs Uniform Cost Search on the grid.
    # Inputs       : start_position, goal_position, allow_diagonal and safe_buffer.
    # Returns      : A SearchResult.
    # Steps        : 1) Delegate to search_ucs in aegisroute.search.ucs.
    def _search_ucs(
        self,
        start_position: Tuple[int, int],
        goal_position: Tuple[int, int],
        allow_diagonal: bool,
        safe_buffer: bool = False,
    ) -> SearchResult:
        return search_ucs(
            self.grid_model, start_position, goal_position, allow_diagonal, safe_buffer
        )

    # What it does : Runs A* Search on the grid.
    # Inputs       : start_position, goal_position, heuristic_name, allow_diagonal and safe_buffer.
    # Returns      : A SearchResult.
    # Steps        : 1) Delegate to search_astar in aegisroute.search.astar.
    def _search_astar(
        self,
        start_position: Tuple[int, int],
        goal_position: Tuple[int, int],
        heuristic_name: str,
        allow_diagonal: bool,
        safe_buffer: bool = False,
    ) -> SearchResult:
        return search_astar(
            self.grid_model,
            start_position,
            goal_position,
            heuristic_name,
            allow_diagonal,
            safe_buffer,
        )
