"""Search result structures, search tree nodes, and shared grid-move helpers."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Tuple

from aegisroute.core.models import (
    CARDINAL_DIRECTIONS,
    DIAGONAL_COST_FACTOR,
    DIAGONAL_DIRECTIONS,
    STATUS_CUTOFF,
    STATUS_FOUND,
    STATUS_NO_PATH,
    GridModel,
)


@dataclass
class SearchResult:
    """Everything a search run reports: the route, the order explored and metrics."""

    algorithm: str
    found: bool = False
    status: str = STATUS_NO_PATH
    status_message: str = ""
    visited_order: List[Tuple[int, int]] = field(default_factory=list)
    frontier_added_per_step: List[List[Tuple[int, int]]] = field(default_factory=list)
    path: List[Tuple[int, int]] = field(default_factory=list)
    total_cost: float = 0.0
    path_length: int = 0
    nodes_explored: int = 0
    peak_frontier_size: int = 0
    runtime_ms: float = 0.0
    depth_cutoff: bool = False


class SearchNode:
    """One step of a search: a grid position, the node we came from and the cost so far."""

    # What it does : Creates a search node.
    # Inputs       : position (row, col), parent SearchNode (or None for the
    #                start), g_cost (cost from start so far) and depth (steps from start).
    # Returns      : Nothing (fills in the new node).
    # Steps        : 1) Save all four values on the node.
    def __init__(
        self,
        position: Tuple[int, int],
        parent: Optional[SearchNode],
        g_cost: float,
        depth: int,
    ) -> None:
        self.position: Tuple[int, int] = position
        self.parent: Optional[SearchNode] = parent
        self.g_cost: float = g_cost
        self.depth: int = depth


@dataclass
class DepthLimitedOutcome:
    """Result of one depth-limited pass inside Iterative Deepening Search."""

    goal_node: Optional[SearchNode] = None
    visited_order: List[Tuple[int, int]] = field(default_factory=list)
    frontier_added_per_step: List[List[Tuple[int, int]]] = field(default_factory=list)
    expanded_count: int = 0
    peak_frontier_size: int = 0
    cutoff_occurred: bool = False


# What it does : Checks whether a cell has a wall / fire cell right next to it.
# Inputs       : grid_model, and row and col of the cell to test.
# Returns      : True if any cardinal neighbor (N, S, E, W) is a wall.
# Steps        : 1) Check all 4 cardinal neighbors. 2) Return True if any
#                neighbor is inside the grid and is a wall.
def is_adjacent_to_wall(grid_model: GridModel, row: int, col: int) -> bool:
    for row_step, col_step in CARDINAL_DIRECTIONS:
        nbr_row = row + row_step
        nbr_col = col + col_step
        if grid_model.in_bounds(nbr_row, nbr_col):
            if grid_model.grid[nbr_row][nbr_col].is_wall:
                return True
    return False


# What it does : Checks whether a cell is inside the grid and not a wall.
# Inputs       : grid_model, row and col.
# Returns      : True if passable (ignores the safe buffer rule).
# Steps        : 1) Look up the cell. 2) Return False if outside or a wall.
def is_unblocked_cell(grid_model: GridModel, row: int, col: int) -> bool:
    cell = grid_model.get_cell(row, col)
    if cell is None:
        return False
    return not cell.is_wall


# What it does : Checks whether a grid position can be entered during search.
# Inputs       : grid_model, row, col, safe_buffer flag, and allowed_positions
#                (endpoints that may be visited even if next to a wall).
# Returns      : True if open and allowed by the hazard buffer rule.
# Steps        : 1) Reject outside or wall cells. 2) If safe_buffer is True
#                and the cell is not an endpoint, reject cells next to a wall.
def is_open_cell(
    grid_model: GridModel,
    row: int,
    col: int,
    safe_buffer: bool = False,
    allowed_positions: Tuple[Tuple[int, int], ...] = (),
) -> bool:
    if not is_unblocked_cell(grid_model, row, col):
        return False
    if safe_buffer and (row, col) not in allowed_positions:
        if is_adjacent_to_wall(grid_model, row, col):
            return False
    return True


# What it does : Lists every legal move from a position with its step cost.
# Inputs       : grid_model, position (row, col), allow_diagonal, safe_buffer flag
#                and allowed_positions (endpoints exempt from the buffer check).
# Returns      : A list of (next_position, step_cost) pairs.
# Steps        : 1) Try the 4 cardinal moves; the step cost is the terrain
#                cost of the cell we enter. 2) If diagonals are allowed, try
#                the 4 diagonal moves; they cost terrain cost times sqrt(2),
#                and are refused when either side cell is a wall (no corner cutting).
def get_valid_moves(
    grid_model: GridModel,
    position: Tuple[int, int],
    allow_diagonal: bool,
    safe_buffer: bool = False,
    allowed_positions: Tuple[Tuple[int, int], ...] = (),
) -> List[Tuple[Tuple[int, int], float]]:
    row, col = position
    moves: List[Tuple[Tuple[int, int], float]] = []

    for row_step, col_step in CARDINAL_DIRECTIONS:
        new_row = row + row_step
        new_col = col + col_step
        if is_open_cell(grid_model, new_row, new_col, safe_buffer, allowed_positions):
            step_cost = float(grid_model.grid[new_row][new_col].cost)
            moves.append(((new_row, new_col), step_cost))

    if allow_diagonal:
        for row_step, col_step in DIAGONAL_DIRECTIONS:
            new_row = row + row_step
            new_col = col + col_step
            target_open = is_open_cell(
                grid_model, new_row, new_col, safe_buffer, allowed_positions
            )
            side_one_open = is_unblocked_cell(grid_model, row + row_step, col)
            side_two_open = is_unblocked_cell(grid_model, row, col + col_step)
            if target_open and side_one_open and side_two_open:
                step_cost = grid_model.grid[new_row][new_col].cost * DIAGONAL_COST_FACTOR
                moves.append(((new_row, new_col), step_cost))

    return moves


# What it does : Adds up the real terrain cost along a finished path.
# Inputs       : grid_model and path - list of (row, col) from Start to Goal.
# Returns      : The total cost as a float (0.0 for an empty path).
# Steps        : 1) Look at each consecutive pair of positions.
#                2) Add the cost of the cell entered, times sqrt(2) when the
#                step was diagonal. 3) Return the sum.
def calculate_path_cost(
    grid_model: GridModel, path: List[Tuple[int, int]]
) -> float:
    total_cost = 0.0
    for index in range(1, len(path)):
        previous_row, previous_col = path[index - 1]
        current_row, current_col = path[index]
        step_cost = float(grid_model.grid[current_row][current_col].cost)
        if previous_row != current_row and previous_col != current_col:
            step_cost = step_cost * DIAGONAL_COST_FACTOR
        total_cost += step_cost
    return total_cost


# What it does : Walks back through parent links to build the route.
# Inputs       : goal_node - the SearchNode that reached the Goal.
# Returns      : A list of (row, col) from Start to Goal.
# Steps        : 1) Start at the goal node and follow parent links to the
#                start, collecting positions. 2) Reverse the list.
def rebuild_path(goal_node: SearchNode) -> List[Tuple[int, int]]:
    path: List[Tuple[int, int]] = []
    current_node: Optional[SearchNode] = goal_node
    while current_node is not None:
        path.append(current_node.position)
        current_node = current_node.parent
    path.reverse()
    return path


# What it does : Packs the raw outcome of an algorithm into a SearchResult.
# Inputs       : grid_model, algorithm name, goal_node (None if not found),
#                visited_order, frontier_added, nodes_explored, peak_frontier_size,
#                depth_cutoff flag and max_depth.
# Returns      : A SearchResult (runtime is filled in later by SearchEngine.run()).
# Steps        : 1) Copy the metrics into the result. 2) If a goal node
#                exists, rebuild the path and compute cost and length, and set
#                the "Path Found" status. 3) Otherwise set "Depth Cutoff" or
#                "No Path" with a short message.
def build_search_result(
    grid_model: GridModel,
    algorithm: str,
    goal_node: Optional[SearchNode],
    visited_order: List[Tuple[int, int]],
    frontier_added: List[List[Tuple[int, int]]],
    nodes_explored: int,
    peak_frontier_size: int,
    depth_cutoff: bool = False,
    max_depth: int = 0,
) -> SearchResult:
    result = SearchResult(algorithm=algorithm)
    result.visited_order = visited_order
    result.frontier_added_per_step = frontier_added
    result.nodes_explored = nodes_explored
    result.peak_frontier_size = peak_frontier_size

    if goal_node is not None:
        result.found = True
        result.path = rebuild_path(goal_node)
        result.path_length = len(result.path) - 1
        result.total_cost = calculate_path_cost(grid_model, result.path)
        result.status = STATUS_FOUND
        result.status_message = (
            f"{algorithm} reached the hospital in {result.path_length} steps "
            f"with total cost {result.total_cost:.2f}."
        )
    elif depth_cutoff:
        result.depth_cutoff = True
        result.status = STATUS_CUTOFF
        result.status_message = (
            f"{algorithm} stopped at the max depth of {max_depth} before "
            f"reaching the hospital."
        )
    else:
        result.status = STATUS_NO_PATH
        result.status_message = (
            f"{algorithm} explored every reachable cell and the hospital "
            f"cannot be reached."
        )
    return result
