"""Core grid data structures, terrain constants, and shared domain constants."""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

DEFAULT_ROWS: int = 25
DEFAULT_COLS: int = 35
DEFAULT_CELL_SIZE: int = 22

TERRAIN_ROAD: str = "road"
TERRAIN_RUBBLE: str = "rubble"
TERRAIN_FLOOD: str = "flood"

TERRAIN_COSTS: Dict[str, int] = {
    TERRAIN_ROAD: 1,
    TERRAIN_RUBBLE: 4,
    TERRAIN_FLOOD: 8,
}

TERRAIN_LABELS: Dict[str, str] = {
    TERRAIN_ROAD: "Clear Road",
    TERRAIN_RUBBLE: "Rubble / Traffic",
    TERRAIN_FLOOD: "Flooded Street",
}

MIN_TERRAIN_COST: int = min(TERRAIN_COSTS.values())

MAX_VICTIMS: int = 6

OPTIMIZER_GA: str = "Genetic Algorithm"
OPTIMIZER_HC: str = "Hill Climbing"
OPTIMIZER_NAMES: List[str] = [OPTIMIZER_GA, OPTIMIZER_HC]

TEST_CASE_EASY: str = "Easy Corridor"
TEST_CASE_FLOOD_TRAP: str = "Weighted Flood Trap"
TEST_CASE_MULTI_VICTIM: str = "Multi-Victim Rescue"
TEST_CASE_BLOCKED: str = "Blocked Target (Failure)"
TEST_CASE_LOW_BATTERY: str = "Low-Battery Failure (CSP Failure)"
TEST_CASE_NAMES: List[str] = [
    TEST_CASE_EASY,
    TEST_CASE_FLOOD_TRAP,
    TEST_CASE_MULTI_VICTIM,
    TEST_CASE_BLOCKED,
    TEST_CASE_LOW_BATTERY,
]

DEFAULT_BATTERY_BUDGET: int = 100
MIN_BATTERY_BUDGET: int = 10
MAX_BATTERY_BUDGET: int = 300

CSP_STATUS_PASS: str = "PASS"
CSP_STATUS_FAIL: str = "FAIL"

ALGORITHM_BFS: str = "BFS"
ALGORITHM_DFS: str = "DFS"
ALGORITHM_IDS: str = "IDS"
ALGORITHM_UCS: str = "UCS"
ALGORITHM_ASTAR: str = "A*"
ALGORITHM_NAMES: List[str] = [
    ALGORITHM_BFS,
    ALGORITHM_DFS,
    ALGORITHM_IDS,
    ALGORITHM_UCS,
    ALGORITHM_ASTAR,
]

HEURISTIC_MANHATTAN: str = "Manhattan"
HEURISTIC_EUCLIDEAN: str = "Euclidean"
HEURISTIC_NAMES: List[str] = [HEURISTIC_MANHATTAN, HEURISTIC_EUCLIDEAN]

STATUS_FOUND: str = "Path Found"
STATUS_NO_PATH: str = "No Path"
STATUS_CUTOFF: str = "Depth Cutoff"

CARDINAL_DIRECTIONS: Tuple[Tuple[int, int], ...] = ((-1, 0), (1, 0), (0, -1), (0, 1))
DIAGONAL_DIRECTIONS: Tuple[Tuple[int, int], ...] = ((-1, -1), (-1, 1), (1, -1), (1, 1))
DIAGONAL_COST_FACTOR: float = math.sqrt(2.0)

DEFAULT_IDS_MAX_DEPTH: int = 300


class Cell:
    """Represents a single cell/node in the disaster rescue grid."""

    # What it does : Creates one grid cell with its position, terrain and flags.
    # Inputs       : row, col (grid position) and terrain (road, rubble or flood).
    # Returns      : Nothing (it fills in the new Cell object).
    # Steps        : 1) Save row and column. 2) Save terrain and look up its cost.
    #                3) Set wall/start/goal/medkit/victim/visited/path/frontier flags to False.
    #                4) Set the search scores to their starting values.
    def __init__(self, row: int, col: int, terrain: str = TERRAIN_ROAD) -> None:
        self.row: int = row
        self.col: int = col

        self.terrain: str = terrain
        self.cost: int = TERRAIN_COSTS.get(terrain, 1)

        self.is_wall: bool = False
        self.is_start: bool = False
        self.is_goal: bool = False
        self.is_medkit: bool = False
        self.is_victim: bool = False
        self.is_visited: bool = False
        self.is_path: bool = False
        self.is_frontier: bool = False

        self.g_score: float = math.inf
        self.h_score: float = 0.0
        self.parent: Optional[Cell] = None

    # What it does : Gives the total estimated cost f = g + h of this cell.
    # Inputs       : None (uses the cell's own g_score and h_score).
    # Returns      : The f score as a float.
    # Steps        : 1) Add g_score and h_score. 2) Return the sum.
    @property
    def f_score(self) -> float:
        return self.g_score + self.h_score

    # What it does : Gives the cell position as one tuple.
    # Inputs       : None.
    # Returns      : A (row, col) tuple.
    # Steps        : 1) Pack row and col together. 2) Return them.
    @property
    def coords(self) -> Tuple[int, int]:
        return (self.row, self.col)

    # What it does : Tells whether a rescue vehicle can drive through this cell.
    # Inputs       : None.
    # Returns      : True when the cell is not a wall/fire cell, else False.
    # Steps        : 1) Check the is_wall flag. 2) Return the opposite.
    @property
    def is_passable(self) -> bool:
        return not self.is_wall

    # What it does : Changes the terrain of the cell and updates its cost.
    # Inputs       : terrain - one of "road", "rubble" or "flood".
    # Returns      : Nothing (updates the cell). Raises ValueError for unknown terrain.
    # Steps        : 1) Reject unknown terrain names. 2) Save the terrain.
    #                3) Look up and save the matching cost.
    def set_terrain(self, terrain: str) -> None:
        if terrain not in TERRAIN_COSTS:
            raise ValueError(f"Unsupported terrain type: {terrain!r}")
        self.terrain = terrain
        self.cost = TERRAIN_COSTS[terrain]

    # What it does : Clears the temporary search marks but keeps walls, terrain,
    #                start and goal exactly as they are.
    # Inputs       : None.
    # Returns      : Nothing (updates the cell).
    # Steps        : 1) Turn off visited, path and frontier flags.
    #                2) Put g, h and parent back to their starting values.
    def reset(self) -> None:
        self.is_visited = False
        self.is_path = False
        self.is_frontier = False
        self.g_score = math.inf
        self.h_score = 0.0
        self.parent = None

    # What it does : Turns the cell back into a plain Clear Road cell.
    # Inputs       : None.
    # Returns      : Nothing (updates the cell).
    # Steps        : 1) Clear search marks. 2) Remove wall, start, goal,
    #                medkit and victim flags. 3) Set terrain to road with cost 1.
    def full_reset(self) -> None:
        self.reset()
        self.is_wall = False
        self.is_start = False
        self.is_goal = False
        self.is_medkit = False
        self.is_victim = False
        self.terrain = TERRAIN_ROAD
        self.cost = TERRAIN_COSTS[TERRAIN_ROAD]

    # What it does : Decides whether two cells are the same grid position.
    # Inputs       : other - any object to compare with.
    # Returns      : True if other is a Cell with the same row and column.
    # Steps        : 1) Same object means equal. 2) Non-cells are never equal.
    #                3) Otherwise compare row and column.
    def __eq__(self, other: object) -> bool:
        if self is other:
            return True
        if not isinstance(other, Cell):
            return False
        return self.row == other.row and self.col == other.col

    # What it does : Makes a Cell usable inside sets and dictionaries.
    # Inputs       : None.
    # Returns      : An integer hash made from (row, col).
    # Steps        : 1) Hash the (row, col) tuple. 2) Return it.
    def __hash__(self) -> int:
        return hash((self.row, self.col))

    # What it does : Lets cells be sorted (needed by priority queues).
    # Inputs       : other - another Cell.
    # Returns      : True if this cell comes before the other by (row, col).
    # Steps        : 1) Compare the two (row, col) tuples. 2) Return the result.
    def __lt__(self, other: Cell) -> bool:
        return (self.row, self.col) < (other.row, other.col)

    # What it does : Builds a readable text description of the cell for debugging.
    # Inputs       : None.
    # Returns      : A string such as Cell(row=1, col=2, terrain='road', ...).
    # Steps        : 1) Put the main fields into a formatted string. 2) Return it.
    def __repr__(self) -> str:
        return (
            f"Cell(row={self.row}, col={self.col}, terrain={self.terrain!r}, "
            f"wall={self.is_wall}, start={self.is_start}, goal={self.is_goal}, "
            f"medkit={self.is_medkit}, victim={self.is_victim})"
        )


Node = Cell


class GridModel:
    """Pure 2D grid model managing cells, endpoints, walls, terrain and neighbors."""

    # What it does : Builds the grid of cells and places the default Start and Goal.
    # Inputs       : rows and cols - grid size (each must be at least 3).
    # Returns      : Nothing (fills in the new GridModel).
    # Steps        : 1) Reject grids smaller than 3x3. 2) Create every Cell.
    #                3) Compute default Start (left side) and Goal (right side).
    #                4) Leave Medkit Depot and Victim list empty and mark Start and Goal.
    def __init__(self, rows: int = DEFAULT_ROWS, cols: int = DEFAULT_COLS) -> None:
        if rows < 3 or cols < 3:
            raise ValueError("Grid dimensions must be at least 3x3.")
        self.rows: int = rows
        self.cols: int = cols
        self.grid: List[List[Cell]] = [
            [Cell(r, c) for c in range(cols)] for r in range(rows)
        ]

        self._default_start: Tuple[int, int] = (rows // 2, cols // 4)
        self._default_goal: Tuple[int, int] = (rows // 2, (3 * cols) // 4)
        self.start_pos: Tuple[int, int] = self._default_start
        self.goal_pos: Tuple[int, int] = self._default_goal
        self.medkit_pos: Optional[Tuple[int, int]] = None
        self.victim_positions: List[Tuple[int, int]] = []
        self._apply_endpoints(self.start_pos, self.goal_pos)

    # What it does : Gives the cell where the rescue vehicle starts.
    # Inputs       : None.
    # Returns      : The Start Cell object.
    # Steps        : 1) Read start_pos. 2) Return the cell at that position.
    @property
    def start_cell(self) -> Cell:
        r, c = self.start_pos
        return self.grid[r][c]

    # What it does : Gives the cell where the hospital (goal) is.
    # Inputs       : None.
    # Returns      : The Goal Cell object.
    # Steps        : 1) Read goal_pos. 2) Return the cell at that position.
    @property
    def goal_cell(self) -> Cell:
        r, c = self.goal_pos
        return self.grid[r][c]

    # What it does : Gives the Medkit Depot cell if one is placed on the grid.
    # Inputs       : None.
    # Returns      : The Medkit Cell object, or None when no Medkit is placed.
    # Steps        : 1) Return None if medkit_pos is None. 2) Otherwise return
    #                the cell at medkit_pos.
    @property
    def medkit_cell(self) -> Optional[Cell]:
        if self.medkit_pos is None:
            return None
        r, c = self.medkit_pos
        return self.grid[r][c]

    # What it does : Gives the list of all Victim cells placed on the grid.
    # Inputs       : None.
    # Returns      : List of Cell objects for every Victim in victim_positions.
    # Steps        : 1) Loop over victim_positions. 2) Collect each cell into a list.
    @property
    def victim_cells(self) -> List[Cell]:
        cells: List[Cell] = []
        for r, c in self.victim_positions:
            cells.append(self.grid[r][c])
        return cells

    # What it does : Checks that a position lies inside the grid.
    # Inputs       : row and col to test.
    # Returns      : True if inside the grid, else False.
    # Steps        : 1) Compare row with 0 and rows. 2) Compare col with 0 and cols.
    def in_bounds(self, row: int, col: int) -> bool:
        return 0 <= row < self.rows and 0 <= col < self.cols

    # What it does : Looks up the cell at a position.
    # Inputs       : row and col.
    # Returns      : The Cell, or None when the position is outside the grid.
    # Steps        : 1) Check bounds. 2) Return None if outside, else the cell.
    def get_cell(self, row: int, col: int) -> Optional[Cell]:
        if not self.in_bounds(row, col):
            return None
        return self.grid[row][col]

    # What it does : Marks the given positions as the Start and the Goal.
    # Inputs       : start_pos and goal_pos as (row, col) tuples.
    # Returns      : Nothing (updates flags). Raises ValueError for bad positions.
    # Steps        : 1) Check both are inside the grid and different.
    #                2) Save the positions. 3) Make both cells non-wall and set
    #                the start/goal flags.
    def _apply_endpoints(
        self, start_pos: Tuple[int, int], goal_pos: Tuple[int, int]
    ) -> None:
        sr, sc = start_pos
        gr, gc = goal_pos
        if not (self.in_bounds(sr, sc) and self.in_bounds(gr, gc)):
            raise ValueError("Start and Goal coordinates must be inside the grid.")
        if start_pos == goal_pos:
            raise ValueError("Start and Goal cannot occupy the same cell.")

        self.start_pos = start_pos
        self.goal_pos = goal_pos

        start_cell = self.grid[sr][sc]
        start_cell.is_wall = False
        start_cell.is_start = True
        start_cell.is_goal = False

        goal_cell = self.grid[gr][gc]
        goal_cell.is_wall = False
        goal_cell.is_goal = True
        goal_cell.is_start = False

    # What it does : Moves the Start to a new cell.
    # Inputs       : row and col of the new Start.
    # Returns      : True if the Start moved, False if the move was not allowed.
    # Steps        : 1) Reject outside, Goal, Medkit, Victim and current Start cells.
    #                2) Remove the flag from the old Start cell.
    #                3) Flag the new cell as Start and make sure it is not a wall.
    def set_start(self, row: int, col: int) -> bool:
        if not self.in_bounds(row, col):
            return False
        if (row, col) == self.goal_pos or (row, col) == self.start_pos:
            return False
        if (row, col) == self.medkit_pos or self.grid[row][col].is_victim:
            return False

        old_r, old_c = self.start_pos
        self.grid[old_r][old_c].is_start = False

        new_start = self.grid[row][col]
        new_start.is_wall = False
        new_start.is_start = True
        self.start_pos = (row, col)
        return True

    # What it does : Moves the Goal (hospital) to a new cell.
    # Inputs       : row and col of the new Goal.
    # Returns      : True if the Goal moved, False if the move was not allowed.
    # Steps        : 1) Reject outside, Start, Medkit, Victim and current Goal cells.
    #                2) Remove the flag from the old Goal cell.
    #                3) Flag the new cell as Goal and make sure it is not a wall.
    def set_goal(self, row: int, col: int) -> bool:
        if not self.in_bounds(row, col):
            return False
        if (row, col) == self.start_pos or (row, col) == self.goal_pos:
            return False
        if (row, col) == self.medkit_pos or self.grid[row][col].is_victim:
            return False

        old_r, old_c = self.goal_pos
        self.grid[old_r][old_c].is_goal = False

        new_goal = self.grid[row][col]
        new_goal.is_wall = False
        new_goal.is_goal = True
        self.goal_pos = (row, col)
        return True

    # What it does : Places or moves the single Medkit Depot to a valid cell.
    # Inputs       : row and col where the Medkit Depot should be placed.
    # Returns      : True if placed or moved, False if blocked or unchanged.
    # Steps        : 1) Reject outside, Start, Goal, Wall, Victim or same-cell.
    #                2) Clear the Medkit flag from the old position if one exists.
    #                3) Set is_medkit on the new cell and save medkit_pos.
    def set_medkit(self, row: int, col: int) -> bool:
        cell = self.get_cell(row, col)
        if cell is None or cell.is_start or cell.is_goal or cell.is_wall or cell.is_victim:
            return False
        if self.medkit_pos == (row, col):
            return False

        if self.medkit_pos is not None:
            old_r, old_c = self.medkit_pos
            self.grid[old_r][old_c].is_medkit = False

        cell.is_medkit = True
        self.medkit_pos = (row, col)
        return True

    # What it does : Removes the Medkit Depot from the grid if one is placed.
    # Inputs       : None.
    # Returns      : True if a Medkit Depot was removed, False if none existed.
    # Steps        : 1) Return False if medkit_pos is None. 2) Turn off is_medkit
    #                on that cell and set medkit_pos back to None.
    def clear_medkit(self) -> bool:
        if self.medkit_pos is None:
            return False
        old_r, old_c = self.medkit_pos
        self.grid[old_r][old_c].is_medkit = False
        self.medkit_pos = None
        return True

    # What it does : Toggles the Medkit Depot on (row, col): removes it if clicked
    #                again, or places/moves it to that cell otherwise.
    # Inputs       : row and col of the clicked cell.
    # Returns      : True if the Medkit state changed, False otherwise.
    # Steps        : 1) If (row, col) already holds the Medkit, clear it.
    #                2) Otherwise place or move the Medkit to (row, col).
    def toggle_medkit(self, row: int, col: int) -> bool:
        if self.medkit_pos == (row, col):
            return self.clear_medkit()
        return self.set_medkit(row, col)

    # What it does : Adds a Victim marker at (row, col) up to MAX_VICTIMS.
    # Inputs       : row and col of the Victim cell.
    # Returns      : True if a Victim was added, False if invalid or limit reached.
    # Steps        : 1) Reject outside, Start, Goal, Medkit, Wall, or existing
    #                Victim cells, and stop if MAX_VICTIMS are already placed.
    #                2) Mark is_victim=True and append (row, col) to victim_positions.
    def add_victim(self, row: int, col: int) -> bool:
        cell = self.get_cell(row, col)
        if cell is None or cell.is_start or cell.is_goal or cell.is_medkit or cell.is_wall:
            return False
        if cell.is_victim or len(self.victim_positions) >= MAX_VICTIMS:
            return False
        cell.is_victim = True
        self.victim_positions.append((row, col))
        return True

    # What it does : Removes a Victim marker from (row, col) if present.
    # Inputs       : row and col of the Victim cell to remove.
    # Returns      : True if removed, False if no Victim was there.
    # Steps        : 1) Look up cell and check is_victim. 2) Clear is_victim and
    #                remove (row, col) from victim_positions.
    def remove_victim(self, row: int, col: int) -> bool:
        cell = self.get_cell(row, col)
        if cell is None or not cell.is_victim:
            return False
        cell.is_victim = False
        if (row, col) in self.victim_positions:
            self.victim_positions.remove((row, col))
        return True

    # What it does : Toggles a Victim marker on (row, col): removes it if present,
    #                or adds a new Victim if space remains under MAX_VICTIMS.
    # Inputs       : row and col of the clicked cell.
    # Returns      : True if Victim list changed, False otherwise.
    # Steps        : 1) If (row, col) is already a Victim, remove it.
    #                2) Otherwise add a Victim there.
    def toggle_victim(self, row: int, col: int) -> bool:
        cell = self.get_cell(row, col)
        if cell is None:
            return False
        if cell.is_victim:
            return self.remove_victim(row, col)
        return self.add_victim(row, col)

    # What it does : Removes all Victim markers from the grid.
    # Inputs       : None.
    # Returns      : True if any Victim was removed, False if none existed.
    # Steps        : 1) Return False if victim_positions is empty. 2) Clear
    #                is_victim on every marked cell and empty victim_positions.
    def clear_victims(self) -> bool:
        if not self.victim_positions:
            return False
        for r, c in self.victim_positions:
            self.grid[r][c].is_victim = False
        self.victim_positions.clear()
        return True

    # What it does : Draws or erases a wall (fire / collapsed wall) on one cell.
    # Inputs       : row, col, and is_wall (True to draw, False to erase).
    # Returns      : True if the cell changed, False otherwise.
    # Steps        : 1) Find the cell and refuse Start/Goal/Medkit/Victim/outside.
    #                2) Do nothing if the wall state is already what we want.
    #                3) Otherwise set the wall flag.
    def set_wall(self, row: int, col: int, is_wall: bool) -> bool:
        cell = self.get_cell(row, col)
        if cell is None or cell.is_start or cell.is_goal or cell.is_medkit or cell.is_victim:
            return False
        if cell.is_wall == is_wall:
            return False
        cell.is_wall = is_wall
        return True

    # What it does : Paints a terrain (road, rubble or flood) on one cell.
    # Inputs       : row, col, and terrain name.
    # Returns      : True if the cell changed, False otherwise.
    # Steps        : 1) Find the cell and refuse Start/Goal/outside cells.
    #                2) Do nothing if it is already that terrain and not a wall.
    #                3) Remove any wall and set the new terrain and cost.
    def set_terrain_at(self, row: int, col: int, terrain: str) -> bool:
        cell = self.get_cell(row, col)
        if cell is None or cell.is_start or cell.is_goal:
            return False
        if cell.terrain == terrain and not cell.is_wall:
            return False
        cell.is_wall = False
        cell.set_terrain(terrain)
        return True

    # What it does : Erases a cell back to a plain Clear Road (no wall/medkit/victim).
    # Inputs       : row and col.
    # Returns      : True if the cell changed, False otherwise.
    # Steps        : 1) Find the cell and refuse Start/Goal/outside cells.
    #                2) Do nothing if it is already a plain clear road.
    #                3) Clear Medkit or Victim flags if present.
    #                4) Remove the wall and set terrain to road.
    def erase_cell(self, row: int, col: int) -> bool:
        cell = self.get_cell(row, col)
        if cell is None or cell.is_start or cell.is_goal:
            return False
        if (
            not cell.is_wall
            and not cell.is_medkit
            and not cell.is_victim
            and cell.terrain == TERRAIN_ROAD
        ):
            return False
        if cell.is_medkit:
            cell.is_medkit = False
            self.medkit_pos = None
        if cell.is_victim:
            self.remove_victim(row, col)
        cell.is_wall = False
        cell.set_terrain(TERRAIN_ROAD)
        return True

    # What it does : Lists the passable neighbor cells of a cell (used by the maze
    #                connectivity check).
    # Inputs       : cell, and allow_diagonal (True for 8-way movement).
    # Returns      : A list of neighbor Cell objects that are not walls.
    # Steps        : 1) Visit the 4 cardinal directions and keep open cells.
    #                2) If diagonals are allowed, do the same for 4 diagonals.
    def get_neighbors(self, cell: Cell, allow_diagonal: bool = False) -> List[Cell]:
        neighbors: List[Cell] = []
        for dr, dc in CARDINAL_DIRECTIONS:
            nr, nc = cell.row + dr, cell.col + dc
            if self.in_bounds(nr, nc) and not self.grid[nr][nc].is_wall:
                neighbors.append(self.grid[nr][nc])

        if allow_diagonal:
            for dr, dc in DIAGONAL_DIRECTIONS:
                nr, nc = cell.row + dr, cell.col + dc
                if self.in_bounds(nr, nc) and not self.grid[nr][nc].is_wall:
                    neighbors.append(self.grid[nr][nc])

        return neighbors

    # What it does : Clears search marks (visited, frontier, path) on all cells.
    # Inputs       : None.
    # Returns      : Nothing (updates cells).
    # Steps        : 1) Loop over every row. 2) Call reset() on every cell.
    def reset_search_state(self) -> None:
        for row in self.grid:
            for cell in row:
                cell.reset()

    # What it does : Removes every wall but keeps terrain, Start and Goal.
    # Inputs       : None.
    # Returns      : Nothing (updates cells).
    # Steps        : 1) Loop over every cell. 2) Clear its search marks.
    #                3) Turn its wall flag off.
    def clear_walls(self) -> None:
        for row in self.grid:
            for cell in row:
                cell.reset()
                cell.is_wall = False

    # What it does : Resets the whole grid, clears Medkit and Victims, and restores default endpoints.
    # Inputs       : None.
    # Returns      : Nothing (updates cells).
    # Steps        : 1) Fully reset every cell. 2) Clear medkit_pos and victim_positions.
    #                3) Re-apply the default Start and Goal endpoints.
    def full_reset(self) -> None:
        for row in self.grid:
            for cell in row:
                cell.full_reset()
        self.medkit_pos = None
        self.victim_positions.clear()
        self._apply_endpoints(self._default_start, self._default_goal)

    # What it does : Counts wall / fire cells.
    # Inputs       : None.
    # Returns      : The number of wall cells.
    # Steps        : 1) Loop over all cells. 2) Add 1 for each wall.
    def count_walls(self) -> int:
        total = 0
        for row in self.grid:
            for cell in row:
                if cell.is_wall:
                    total += 1
        return total

    # What it does : Counts open (non-wall) cells of one terrain type.
    # Inputs       : terrain - "road", "rubble" or "flood".
    # Returns      : The number of matching open cells.
    # Steps        : 1) Loop over all cells. 2) Count cells that are not walls
    #                and have the requested terrain.
    def count_terrain(self, terrain: str) -> int:
        total = 0
        for row in self.grid:
            for cell in row:
                if not cell.is_wall and cell.terrain == terrain:
                    total += 1
        return total

    # What it does : Counts all passable cells.
    # Inputs       : None.
    # Returns      : Total cells minus wall cells.
    # Steps        : 1) Compute rows * cols. 2) Subtract the wall count.
    def count_passable(self) -> int:
        return self.rows * self.cols - self.count_walls()

    # What it does : Computes how much of the grid is blocked.
    # Inputs       : None.
    # Returns      : A fraction between 0.0 and 1.0.
    # Steps        : 1) Divide wall count by total cell count.
    def obstacle_density(self) -> float:
        total = self.rows * self.cols
        if total > 0:
            return self.count_walls() / total
        return 0.0
