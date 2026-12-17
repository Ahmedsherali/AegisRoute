"""
================================================================================
Project Title : AegisRoute AI — Intelligent Disaster Rescue & Autonomous
                Emergency Navigation System
Course        : CSC262 Artificial Intelligence Lab (COMSATS Lahore)
Group Leader  : [Leader Name] | SP25-BCS-009
Member 2      : [Member 2 Name | Reg No]
Member 3      : [Member 3 Name | Reg No]
Phase         : Phase 2 — Weighted Terrains, BFS / DFS / IDS / UCS / A* Search
                Engine, Animated Visualization & Live Metrics Panel
                (builds on Phase 1: Core Grid, Recursive Backtracking Maze,
                Dark "Midnight" Tkinter GUI)
================================================================================
"""

from __future__ import annotations

import ctypes
import heapq
import math
import random
import time
import tkinter as tk
from collections import deque
from dataclasses import dataclass, field
from functools import partial
from tkinter import ttk
from typing import Dict, List, Optional, Tuple


# ==============================================================================
# 1. CONSTANTS & MIDNIGHT THEME PALETTE (Inspired by legacy-java UIConstants)
# ==============================================================================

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

MODE_WALL: str = "WALL"
MODE_START: str = "START"
MODE_GOAL: str = "GOAL"
MODE_ROAD: str = "ROAD"
MODE_RUBBLE: str = "RUBBLE"
MODE_FLOOD: str = "FLOOD"

MODE_LABELS: Dict[str, str] = {
    MODE_WALL: "Fire / Collapsed Wall (Blocked)",
    MODE_START: "Move Start (Rescue)",
    MODE_GOAL: "Move Goal (Hospital)",
    MODE_ROAD: "Paint Clear Road (Cost 1)",
    MODE_RUBBLE: "Paint Rubble / Traffic (Cost 4)",
    MODE_FLOOD: "Paint Flooded Street (Cost 8)",
}

MODE_BUTTON_TEXT: Dict[str, str] = {
    MODE_WALL: "Fire / Wall  [1]",
    MODE_START: "Move Start  [2]",
    MODE_GOAL: "Move Goal  [3]",
    MODE_ROAD: "Clear Road  [4]",
    MODE_RUBBLE: "Rubble (4)  [5]",
    MODE_FLOOD: "Flood (8)  [6]",
}

MODE_ORDER: List[str] = [
    MODE_WALL,
    MODE_START,
    MODE_GOAL,
    MODE_ROAD,
    MODE_RUBBLE,
    MODE_FLOOD,
]

MODE_TO_TERRAIN: Dict[str, str] = {
    MODE_ROAD: TERRAIN_ROAD,
    MODE_RUBBLE: TERRAIN_RUBBLE,
    MODE_FLOOD: TERRAIN_FLOOD,
}

KEY_TO_MODE: Dict[str, str] = {
    "1": MODE_WALL,
    "2": MODE_START,
    "3": MODE_GOAL,
    "4": MODE_ROAD,
    "5": MODE_RUBBLE,
    "6": MODE_FLOOD,
}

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

SPEED_NAMES: Dict[int, str] = {
    0: "Instant",
    1: "Very Fast",
    2: "Fast",
    3: "Medium",
    4: "Slow",
    5: "Very Slow",
}

SPEED_SETTINGS: Dict[int, Tuple[int, int]] = {
    0: (0, 0),
    1: (1, 12),
    2: (5, 4),
    3: (15, 2),
    4: (30, 1),
    5: (90, 1),
}


class MidnightTheme:
    """Dark 'Midnight' color palette ported from legacy-java main.css & UIConstants."""

    BG_PRIMARY = "#0f172a"
    BG_SURFACE = "#1e293b"
    BG_CARD = "#273549"
    BG_CARD_INNER = "#334155"

    BORDER_SUBTLE = "#334155"
    BORDER_STRONG = "#475569"

    CELL_ROAD = "#334155"
    CELL_ROAD_OUTLINE = "#1e293b"
    CELL_RUBBLE = "#c2410c"
    CELL_FLOOD = "#0284c7"
    CELL_WALL = "#020617"
    CELL_WALL_OUTLINE = "#1e293b"
    CELL_START = "#22c55e"
    CELL_GOAL = "#ef4444"
    CELL_VISITED = "#7c3aed"
    CELL_FRONTIER = "#2dd4bf"
    CELL_PATH = "#facc15"
    CELL_HOVER = "#475569"

    ACCENT_PRIMARY = "#3b82f6"
    ACCENT_PRIMARY_HOVER = "#2563eb"
    ACCENT_RUN = "#16a34a"
    ACCENT_RUN_HOVER = "#15803d"
    ACCENT_CYAN = "#38bdf8"
    ACCENT_AMBER = "#f59e0b"

    BTN_SECONDARY = "#334155"
    BTN_SECONDARY_HOVER = "#475569"
    BTN_DANGER = "#3f222a"
    BTN_DANGER_HOVER = "#7f1d1d"

    TEXT_PRIMARY = "#f8fafc"
    TEXT_SECONDARY = "#cbd5e1"
    TEXT_MUTED = "#94a3b8"
    TEXT_HINT = "#64748b"

    STATUS_GOOD = "#22c55e"
    STATUS_BAD = "#ef4444"
    STATUS_WARN = "#f59e0b"


# ==============================================================================
# 2. CORE DATA MODEL (Cell / Node & GridModel)
# ==============================================================================


class Cell:
    """Represents a single cell/node in the disaster rescue grid."""

    # What it does : Creates one grid cell with its position, terrain and flags.
    # Inputs       : row, col (grid position) and terrain (road, rubble or flood).
    # Returns      : Nothing (it fills in the new Cell object).
    # Steps        : 1) Save row and column. 2) Save terrain and look up its cost.
    #                3) Set wall/start/goal/visited/path/frontier flags to False.
    #                4) Set the search scores to their starting values.
    def __init__(self, row: int, col: int, terrain: str = TERRAIN_ROAD) -> None:
        self.row: int = row
        self.col: int = col

        self.terrain: str = terrain
        self.cost: int = TERRAIN_COSTS.get(terrain, 1)

        self.is_wall: bool = False
        self.is_start: bool = False
        self.is_goal: bool = False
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
    # Steps        : 1) Clear search marks. 2) Remove wall, start and goal flags.
    #                3) Set the terrain back to road with cost 1.
    def full_reset(self) -> None:
        self.reset()
        self.is_wall = False
        self.is_start = False
        self.is_goal = False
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
            f"wall={self.is_wall}, start={self.is_start}, goal={self.is_goal})"
        )


Node = Cell


class GridModel:
    """Pure 2D grid model managing cells, endpoints, walls, terrain and neighbors."""

    # What it does : Builds the grid of cells and places the default Start and Goal.
    # Inputs       : rows and cols - grid size (each must be at least 3).
    # Returns      : Nothing (fills in the new GridModel).
    # Steps        : 1) Reject grids smaller than 3x3. 2) Create every Cell.
    #                3) Compute default Start (left side) and Goal (right side).
    #                4) Mark those two cells as Start and Goal.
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
    # Steps        : 1) Reject outside cells, the Goal cell and the current Start.
    #                2) Remove the flag from the old Start cell.
    #                3) Flag the new cell as Start and make sure it is not a wall.
    def set_start(self, row: int, col: int) -> bool:
        if not self.in_bounds(row, col):
            return False
        if (row, col) == self.goal_pos or (row, col) == self.start_pos:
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
    # Steps        : 1) Reject outside cells, the Start cell and the current Goal.
    #                2) Remove the flag from the old Goal cell.
    #                3) Flag the new cell as Goal and make sure it is not a wall.
    def set_goal(self, row: int, col: int) -> bool:
        if not self.in_bounds(row, col):
            return False
        if (row, col) == self.start_pos or (row, col) == self.goal_pos:
            return False

        old_r, old_c = self.goal_pos
        self.grid[old_r][old_c].is_goal = False

        new_goal = self.grid[row][col]
        new_goal.is_wall = False
        new_goal.is_goal = True
        self.goal_pos = (row, col)
        return True

    # What it does : Draws or erases a wall (fire / collapsed wall) on one cell.
    # Inputs       : row, col, and is_wall (True to draw, False to erase).
    # Returns      : True if the cell changed, False otherwise.
    # Steps        : 1) Find the cell and refuse Start/Goal/outside cells.
    #                2) Do nothing if the wall state is already what we want.
    #                3) Otherwise set the wall flag.
    def set_wall(self, row: int, col: int, is_wall: bool) -> bool:
        cell = self.get_cell(row, col)
        if cell is None or cell.is_start or cell.is_goal:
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

    # What it does : Erases a cell back to a plain Clear Road (no wall, cost 1).
    # Inputs       : row and col.
    # Returns      : True if the cell changed, False otherwise.
    # Steps        : 1) Find the cell and refuse Start/Goal/outside cells.
    #                2) Do nothing if it is already a clear road.
    #                3) Remove the wall and set terrain to road.
    def erase_cell(self, row: int, col: int) -> bool:
        cell = self.get_cell(row, col)
        if cell is None or cell.is_start or cell.is_goal:
            return False
        if not cell.is_wall and cell.terrain == TERRAIN_ROAD:
            return False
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

    # What it does : Resets the whole grid and puts Start/Goal back to default.
    # Inputs       : None.
    # Returns      : Nothing (updates cells).
    # Steps        : 1) Fully reset every cell. 2) Re-apply the default endpoints.
    def full_reset(self) -> None:
        for row in self.grid:
            for cell in row:
                cell.full_reset()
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


# ==============================================================================
# 3. GENERATORS (Recursive Backtracking Maze & Weighted Terrain Scenario)
# ==============================================================================


class MazeGenerator:
    """Generates solvable mazes using Recursive Backtracking (randomized DFS)."""

    # What it does : Creates the maze generator.
    # Inputs       : rng - optional random.Random (pass a seeded one for repeatable mazes).
    # Returns      : Nothing.
    # Steps        : 1) Use the given random generator or create a new one.
    def __init__(self, rng: Optional[random.Random] = None) -> None:
        self._rng: random.Random = rng if rng is not None else random.Random()

    # What it does : Turns the grid into a maze (port of legacy-java
    #                generateRecursiveBacktracking).
    # Inputs       : grid_model - the GridModel to modify.
    # Returns      : Nothing (walls and terrain are changed in place).
    # Steps        : 1) Clear search marks. 2) Fill the whole grid with walls
    #                on plain road terrain. 3) Carve corridors starting at (1, 1).
    #                4) Make Start and Goal open and connect both to the maze.
    def generate_recursive_backtracking(self, grid_model: GridModel) -> None:
        grid_model.reset_search_state()
        for row in grid_model.grid:
            for cell in row:
                cell.set_terrain(TERRAIN_ROAD)
                cell.is_wall = True

        self._carve_from(grid_model, 1, 1)

        start_cell = grid_model.start_cell
        goal_cell = grid_model.goal_cell
        start_cell.is_wall = False
        goal_cell.is_wall = False

        self._ensure_connected_to_maze(grid_model, start_cell)
        self._ensure_connected_to_maze(grid_model, goal_cell)

    # What it does : Carves maze corridors with an explicit stack (no recursion).
    # Inputs       : grid_model, and the starting row/col to carve from.
    # Returns      : Nothing (opens wall cells in place).
    # Steps        : 1) Open the starting cell and push it on a stack.
    #                2) Look at the top cell and try its 4 two-step directions
    #                in random order. 3) If a wall cell is found, open it and
    #                the wall between, push it. 4) If none is found, pop the stack.
    def _carve_from(self, grid_model: GridModel, start_r: int, start_c: int) -> None:
        grid = grid_model.grid
        grid[start_r][start_c].is_wall = False

        stack: List[Tuple[int, int]] = [(start_r, start_c)]
        step_dirs = [(-2, 0), (2, 0), (0, -2), (0, 2)]

        while stack:
            r, c = stack[-1]
            dirs = step_dirs.copy()
            self._rng.shuffle(dirs)

            carved = False
            for dr, dc in dirs:
                nr, nc = r + dr, c + dc
                if self._is_valid_carve_target(grid_model, nr, nc) and grid[nr][nc].is_wall:
                    grid[r + dr // 2][c + dc // 2].is_wall = False
                    grid[nr][nc].is_wall = False
                    stack.append((nr, nc))
                    carved = True
                    break

            if not carved:
                stack.pop()

    # What it does : Checks that a carve target is inside the border of the grid.
    # Inputs       : grid_model, and the row/col to test.
    # Returns      : True if the cell is not on the outer border.
    # Steps        : 1) Compare row and col with the inner limits.
    @staticmethod
    def _is_valid_carve_target(grid_model: GridModel, r: int, c: int) -> bool:
        return 0 < r < grid_model.rows - 1 and 0 < c < grid_model.cols - 1

    # What it does : Makes sure an endpoint is connected to the carved maze.
    # Inputs       : grid_model, and the endpoint Cell (Start or Goal).
    # Returns      : Nothing (may open some wall cells).
    # Steps        : 1) If the endpoint can already reach cell (1, 1), stop.
    #                2) Otherwise walk step by step toward (1, 1), opening walls,
    #                until the endpoint becomes connected.
    def _ensure_connected_to_maze(self, grid_model: GridModel, endpoint: Cell) -> None:
        if grid_model.get_neighbors(endpoint, allow_diagonal=False):
            if self._is_reachable(grid_model, endpoint, grid_model.grid[1][1]):
                return

        r, c = endpoint.row, endpoint.col
        target_r, target_c = 1, 1
        while (r, c) != (target_r, target_c):
            if r < target_r:
                r += 1
            elif r > target_r:
                r -= 1
            elif c < target_c:
                c += 1
            elif c > target_c:
                c -= 1

            cell = grid_model.grid[r][c]
            was_wall = cell.is_wall
            cell.is_wall = False
            if was_wall and self._is_reachable(grid_model, endpoint, grid_model.grid[1][1]):
                return

    # What it does : Checks if one cell can reach another with a simple BFS.
    # Inputs       : grid_model, source Cell and target Cell.
    # Returns      : True if a 4-way path of open cells exists.
    # Steps        : 1) Start a queue with the source. 2) Repeatedly take the next
    #                cell and add unseen open neighbors. 3) Return True when the
    #                target is met, False when the queue runs out.
    @staticmethod
    def _is_reachable(grid_model: GridModel, source: Cell, target: Cell) -> bool:
        if source == target:
            return True
        queue: List[Cell] = [source]
        visited = {source}
        idx = 0
        while idx < len(queue):
            curr = queue[idx]
            idx += 1
            for nbr in grid_model.get_neighbors(curr, allow_diagonal=False):
                if nbr == target:
                    return True
                if nbr not in visited:
                    visited.add(nbr)
                    queue.append(nbr)
        return False


class WeightedScenarioGenerator:
    """Scatters rubble and flood terrain so weighted costs can be tested quickly."""

    # What it does : Creates the scenario generator.
    # Inputs       : rng - optional random.Random (pass a seeded one for repeatable scenarios).
    # Returns      : Nothing.
    # Steps        : 1) Use the given random generator or create a new one.
    def __init__(self, rng: Optional[random.Random] = None) -> None:
        self._rng: random.Random = rng if rng is not None else random.Random()

    # What it does : Fills the grid with a random weighted-terrain scenario.
    # Inputs       : grid_model - the GridModel to modify (walls are kept).
    # Returns      : Nothing (terrain is changed in place).
    # Steps        : 1) Clear search marks and put every cell back to road.
    #                2) Scatter random rubble patches. 3) Scatter random flood
    #                patches. 4) Add a thick flood barrier between Start and Goal
    #                with one narrow road gap, so the cheapest route is a detour.
    def generate(self, grid_model: GridModel) -> None:
        grid_model.reset_search_state()
        for row in grid_model.grid:
            for cell in row:
                cell.set_terrain(TERRAIN_ROAD)

        self._scatter_patches(grid_model, TERRAIN_RUBBLE, 8)
        self._scatter_patches(grid_model, TERRAIN_FLOOD, 4)
        self._add_flood_barrier(grid_model)

    # What it does : Paints several random rectangular patches of one terrain.
    # Inputs       : grid_model, terrain name, and how many patches to paint.
    # Returns      : Nothing (terrain is changed in place).
    # Steps        : 1) For each patch pick a random size and top-left corner.
    #                2) Paint the rectangle with the chosen terrain.
    def _scatter_patches(
        self, grid_model: GridModel, terrain: str, patch_count: int
    ) -> None:
        for _ in range(patch_count):
            patch_height = self._rng.randint(2, 4)
            patch_width = self._rng.randint(2, 5)
            top = self._rng.randint(0, grid_model.rows - patch_height)
            left = self._rng.randint(0, grid_model.cols - patch_width)
            self._paint_rectangle(grid_model, top, left, patch_height, patch_width, terrain)

    # What it does : Paints a flood barrier between Start and Goal with a road gap.
    # Inputs       : grid_model.
    # Returns      : Nothing (terrain is changed in place).
    # Steps        : 1) Skip if Start and Goal are too close horizontally.
    #                2) Find the middle column and place the 3-row road gap about
    #                6 rows away from the Start row. 3) Paint a 4-column wide
    #                flood strip over every row except the gap rows.
    def _add_flood_barrier(self, grid_model: GridModel) -> None:
        start_row, start_col = grid_model.start_pos
        goal_row, goal_col = grid_model.goal_pos
        if abs(start_col - goal_col) < 6:
            return

        middle_col = (start_col + goal_col) // 2
        if start_row + 6 < grid_model.rows - 1:
            gap_center = start_row + 6
        else:
            gap_center = max(1, start_row - 6)

        for row in range(grid_model.rows):
            if abs(row - gap_center) <= 1:
                continue
            self._paint_rectangle(grid_model, row, middle_col - 1, 1, 4, TERRAIN_FLOOD)

    # What it does : Paints one rectangle of terrain, skipping walls and endpoints.
    # Inputs       : grid_model, top-left row/col, height, width and terrain name.
    # Returns      : Nothing (terrain is changed in place).
    # Steps        : 1) Loop over every cell in the rectangle. 2) Skip cells that
    #                are outside the grid, walls, Start or Goal. 3) Set terrain.
    def _paint_rectangle(
        self,
        grid_model: GridModel,
        top: int,
        left: int,
        height: int,
        width: int,
        terrain: str,
    ) -> None:
        for row in range(top, top + height):
            for col in range(left, left + width):
                cell = grid_model.get_cell(row, col)
                if cell is None or cell.is_wall or cell.is_start or cell.is_goal:
                    continue
                cell.set_terrain(terrain)


# ==============================================================================
# 4. SEARCH ENGINE (BFS, DFS, IDS, UCS, A*) — fully decoupled from tkinter
# ==============================================================================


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


@dataclass
class DepthLimitedOutcome:
    """Result of one depth-limited pass inside Iterative Deepening Search."""

    goal_node: Optional[SearchNode] = None
    visited_order: List[Tuple[int, int]] = field(default_factory=list)
    frontier_added_per_step: List[List[Tuple[int, int]]] = field(default_factory=list)
    expanded_count: int = 0
    peak_frontier_size: int = 0
    cutoff_occurred: bool = False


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


class SearchEngine:
    """Runs BFS, DFS, IDS, UCS and A* on a GridModel and reports consistent metrics."""

    # What it does : Creates a search engine for one grid.
    # Inputs       : grid_model - the GridModel to search (read only).
    # Returns      : Nothing.
    # Steps        : 1) Remember the grid model.
    def __init__(self, grid_model: GridModel) -> None:
        self.grid_model: GridModel = grid_model

    # What it does : Runs one algorithm from the grid's Start to its Goal.
    # Inputs       : algorithm ("BFS","DFS","IDS","UCS","A*"), heuristic_name
    #                ("Manhattan" or "Euclidean", used by A* only), allow_diagonal
    #                (True for 8-way movement) and max_depth (IDS safeguard).
    # Returns      : A SearchResult filled with path, metrics and status.
    # Steps        : 1) Note the start time. 2) Call the matching algorithm method.
    #                3) Store the elapsed time in milliseconds in the result.
    def run(
        self,
        algorithm: str,
        heuristic_name: str = HEURISTIC_MANHATTAN,
        allow_diagonal: bool = False,
        max_depth: Optional[int] = None,
    ) -> SearchResult:
        if algorithm not in ALGORITHM_NAMES:
            raise ValueError(f"Unknown algorithm: {algorithm!r}")
        if max_depth is None:
            max_depth = self.grid_model.rows * self.grid_model.cols

        started_at = time.perf_counter()
        if algorithm == ALGORITHM_BFS:
            result = self._search_bfs(allow_diagonal)
        elif algorithm == ALGORITHM_DFS:
            result = self._search_dfs(allow_diagonal)
        elif algorithm == ALGORITHM_IDS:
            result = self._search_ids(allow_diagonal, max_depth)
        elif algorithm == ALGORITHM_UCS:
            result = self._search_ucs(allow_diagonal)
        else:
            result = self._search_astar(heuristic_name, allow_diagonal)
        result.runtime_ms = (time.perf_counter() - started_at) * 1000.0
        return result

    # What it does : Estimates the cheapest remaining cost from a cell to the Goal.
    # Inputs       : position (row, col), heuristic_name and allow_diagonal.
    # Returns      : A float that never overestimates the true remaining cost.
    # Steps        : 1) Measure the row gap and column gap to the Goal.
    #                2) Euclidean: straight-line distance times the cheapest
    #                terrain cost. 3) Manhattan: (row gap + col gap) times the
    #                cheapest terrain cost; with diagonals it is multiplied by
    #                sqrt(2)/2 because one diagonal step costs sqrt(2) but covers
    #                a Manhattan distance of 2, so this keeps it admissible.
    def calculate_heuristic(
        self,
        position: Tuple[int, int],
        heuristic_name: str,
        allow_diagonal: bool,
    ) -> float:
        goal_row, goal_col = self.grid_model.goal_pos
        row_gap = abs(position[0] - goal_row)
        col_gap = abs(position[1] - goal_col)

        if heuristic_name == HEURISTIC_EUCLIDEAN:
            return math.sqrt(row_gap * row_gap + col_gap * col_gap) * MIN_TERRAIN_COST

        manhattan_distance = (row_gap + col_gap) * MIN_TERRAIN_COST
        if allow_diagonal:
            return manhattan_distance * (DIAGONAL_COST_FACTOR / 2.0)
        return float(manhattan_distance)

    # What it does : Checks whether a grid position can be driven through.
    # Inputs       : row and col.
    # Returns      : True if inside the grid and not a wall / fire cell.
    # Steps        : 1) Get the cell. 2) Return False if outside or a wall.
    def _is_open(self, row: int, col: int) -> bool:
        cell = self.grid_model.get_cell(row, col)
        if cell is None:
            return False
        return not cell.is_wall

    # What it does : Lists every legal move from a position with its step cost.
    # Inputs       : position (row, col) and allow_diagonal.
    # Returns      : A list of (next_position, step_cost) pairs.
    # Steps        : 1) Try the 4 cardinal moves; the step cost is the terrain
    #                cost of the cell we enter. 2) If diagonals are allowed, try
    #                the 4 diagonal moves; they cost terrain cost times sqrt(2),
    #                and are refused when either side cell is a wall (no corner cutting).
    def _get_moves(
        self, position: Tuple[int, int], allow_diagonal: bool
    ) -> List[Tuple[Tuple[int, int], float]]:
        row, col = position
        moves: List[Tuple[Tuple[int, int], float]] = []

        for row_step, col_step in CARDINAL_DIRECTIONS:
            new_row = row + row_step
            new_col = col + col_step
            if self._is_open(new_row, new_col):
                step_cost = float(self.grid_model.grid[new_row][new_col].cost)
                moves.append(((new_row, new_col), step_cost))

        if allow_diagonal:
            for row_step, col_step in DIAGONAL_DIRECTIONS:
                new_row = row + row_step
                new_col = col + col_step
                target_open = self._is_open(new_row, new_col)
                side_one_open = self._is_open(row + row_step, col)
                side_two_open = self._is_open(row, col + col_step)
                if target_open and side_one_open and side_two_open:
                    step_cost = self.grid_model.grid[new_row][new_col].cost * DIAGONAL_COST_FACTOR
                    moves.append(((new_row, new_col), step_cost))

        return moves

    # What it does : Adds up the real terrain cost along a finished path.
    # Inputs       : path - list of (row, col) from Start to Goal.
    # Returns      : The total cost as a float (0.0 for an empty path).
    # Steps        : 1) Look at each consecutive pair of positions.
    #                2) Add the cost of the cell entered, times sqrt(2) when the
    #                step was diagonal. 3) Return the sum.
    def _calculate_path_cost(self, path: List[Tuple[int, int]]) -> float:
        total_cost = 0.0
        for index in range(1, len(path)):
            previous_row, previous_col = path[index - 1]
            current_row, current_col = path[index]
            step_cost = float(self.grid_model.grid[current_row][current_col].cost)
            if previous_row != current_row and previous_col != current_col:
                step_cost = step_cost * DIAGONAL_COST_FACTOR
            total_cost += step_cost
        return total_cost

    # What it does : Walks back through parent links to build the route.
    # Inputs       : goal_node - the SearchNode that reached the Goal.
    # Returns      : A list of (row, col) from Start to Goal.
    # Steps        : 1) Start at the goal node and follow parent links to the
    #                start, collecting positions. 2) Reverse the list.
    def _rebuild_path(self, goal_node: SearchNode) -> List[Tuple[int, int]]:
        path: List[Tuple[int, int]] = []
        current_node: Optional[SearchNode] = goal_node
        while current_node is not None:
            path.append(current_node.position)
            current_node = current_node.parent
        path.reverse()
        return path

    # What it does : Packs the raw outcome of an algorithm into a SearchResult.
    # Inputs       : algorithm name, goal_node (None if not found), the visited
    #                order, frontier additions, nodes_explored, peak frontier
    #                size, allow_diagonal flag and depth_cutoff flag.
    # Returns      : A SearchResult (runtime is filled in later by run()).
    # Steps        : 1) Copy the metrics into the result. 2) If a goal node
    #                exists, rebuild the path and compute cost and length, and set
    #                the "Path Found" status. 3) Otherwise set "Depth Cutoff" or
    #                "No Path" with a short message.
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
        result = SearchResult(algorithm=algorithm)
        result.visited_order = visited_order
        result.frontier_added_per_step = frontier_added
        result.nodes_explored = nodes_explored
        result.peak_frontier_size = peak_frontier_size

        if goal_node is not None:
            result.found = True
            result.path = self._rebuild_path(goal_node)
            result.path_length = len(result.path) - 1
            result.total_cost = self._calculate_path_cost(result.path)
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

    # What it does : Breadth-First Search. Uses a FIFO queue and treats every step
    #                as 1, ignoring terrain cost, so it finds the fewest-steps
    #                route (which can be expensive on rubble / flood).
    # Inputs       : allow_diagonal.
    # Returns      : A SearchResult.
    # Steps        : 1) Put the start in a queue. 2) Take the oldest node, record
    #                it as explored, stop if it is the goal. 3) Add every unseen
    #                neighbor to the back of the queue. 4) Track the biggest queue
    #                size. 5) If the queue empties, there is no path.
    def _search_bfs(self, allow_diagonal: bool) -> SearchResult:
        start_position = self.grid_model.start_pos
        goal_position = self.grid_model.goal_pos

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
                return self._build_result(
                    ALGORITHM_BFS, node, visited_order, frontier_added,
                    len(visited_order), peak_frontier_size,
                )

            for next_position, step_cost in self._get_moves(node.position, allow_diagonal):
                if next_position not in discovered:
                    discovered.add(next_position)
                    queue.append(
                        SearchNode(next_position, node, node.g_cost + step_cost, node.depth + 1)
                    )
                    newly_added.append(next_position)

            if len(queue) > peak_frontier_size:
                peak_frontier_size = len(queue)

        return self._build_result(
            ALGORITHM_BFS, None, visited_order, frontier_added,
            len(visited_order), peak_frontier_size,
        )

    # What it does : Depth-First Search. Uses an explicit LIFO stack, so it dives
    #                deep first and usually returns a long, non-optimal route.
    # Inputs       : allow_diagonal.
    # Returns      : A SearchResult.
    # Steps        : 1) Put the start on a stack. 2) Pop the newest node and skip
    #                it if already explored. 3) Record it, stop if it is the goal.
    #                4) Push all unexplored neighbors on top of the stack.
    #                5) Track the biggest stack size. 6) Empty stack means no path.
    def _search_dfs(self, allow_diagonal: bool) -> SearchResult:
        start_position = self.grid_model.start_pos
        goal_position = self.grid_model.goal_pos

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
                return self._build_result(
                    ALGORITHM_DFS, node, visited_order, frontier_added,
                    len(visited_order), peak_frontier_size,
                )

            moves = self._get_moves(node.position, allow_diagonal)
            for next_position, step_cost in reversed(moves):
                if next_position not in explored:
                    stack.append(
                        SearchNode(next_position, node, node.g_cost + step_cost, node.depth + 1)
                    )
                    newly_added.append(next_position)

            if len(stack) > peak_frontier_size:
                peak_frontier_size = len(stack)

        return self._build_result(
            ALGORITHM_DFS, None, visited_order, frontier_added,
            len(visited_order), peak_frontier_size,
        )

    # What it does : Iterative Deepening Search. Repeats a depth-limited DFS with
    #                limit 0, 1, 2, ... so it finds the fewest-steps route using
    #                little memory, but ignores terrain cost.
    # Inputs       : allow_diagonal, and max_depth (safeguard that stops the loop).
    # Returns      : A SearchResult. nodes_explored counts expansions over ALL
    #                passes; visited_order holds only the last pass (what is animated).
    # Steps        : 1) Start with depth limit 0. 2) Run one depth-limited pass.
    #                3) If it found the goal, return it. 4) If the pass was never
    #                cut off by the limit, nothing deeper exists, so report No Path.
    #                5) Otherwise raise the limit by 1 and repeat. 6) If the
    #                limit passes max_depth, report a Depth Cutoff failure.
    def _search_ids(self, allow_diagonal: bool, max_depth: int) -> SearchResult:
        total_expanded = 0
        peak_frontier_size = 1
        depth_limit = 0
        last_outcome = DepthLimitedOutcome()

        while depth_limit <= max_depth:
            outcome = self._depth_limited_search(depth_limit, allow_diagonal)
            last_outcome = outcome
            total_expanded += outcome.expanded_count
            if outcome.peak_frontier_size > peak_frontier_size:
                peak_frontier_size = outcome.peak_frontier_size

            if outcome.goal_node is not None:
                return self._build_result(
                    ALGORITHM_IDS, outcome.goal_node, outcome.visited_order,
                    outcome.frontier_added_per_step, total_expanded, peak_frontier_size,
                )
            if not outcome.cutoff_occurred:
                return self._build_result(
                    ALGORITHM_IDS, None, outcome.visited_order,
                    outcome.frontier_added_per_step, total_expanded, peak_frontier_size,
                )
            depth_limit += 1

        return self._build_result(
            ALGORITHM_IDS, None, last_outcome.visited_order,
            last_outcome.frontier_added_per_step, total_expanded, peak_frontier_size,
            depth_cutoff=True, max_depth=max_depth,
        )

    # What it does : One depth-limited DFS pass used by IDS.
    # Inputs       : depth_limit (deepest step count allowed) and allow_diagonal.
    # Returns      : A DepthLimitedOutcome (goal node or None, order explored,
    #                counts, and whether the limit cut off any unexplored cell).
    # Steps        : 1) Use an explicit stack. 2) A cell is expanded again only
    #                when reached at a shallower depth than before (this keeps the
    #                pass fast on grids). 3) Nodes at the limit are not expanded.
    #                4) After the pass, look for limit-depth cells that still have
    #                unseen neighbors; if any exist the limit really cut something off.
    def _depth_limited_search(
        self, depth_limit: int, allow_diagonal: bool
    ) -> DepthLimitedOutcome:
        start_position = self.grid_model.start_pos
        goal_position = self.grid_model.goal_pos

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

            moves = self._get_moves(node.position, allow_diagonal)
            for next_position, step_cost in reversed(moves):
                known_next_depth = shallowest_depth.get(next_position)
                if known_next_depth is None or known_next_depth > node.depth + 1:
                    stack.append(
                        SearchNode(next_position, node, node.g_cost + step_cost, node.depth + 1)
                    )
                    newly_added.append(next_position)

            if len(stack) > outcome.peak_frontier_size:
                outcome.peak_frontier_size = len(stack)

        for position, depth in shallowest_depth.items():
            if depth == depth_limit:
                for next_position, step_cost in self._get_moves(position, allow_diagonal):
                    if next_position not in shallowest_depth:
                        outcome.cutoff_occurred = True
                        return outcome
        return outcome

    # What it does : Uniform Cost Search. Always expands the cheapest node so far
    #                (smallest g), so it returns the minimum-cost route.
    # Inputs       : allow_diagonal.
    # Returns      : A SearchResult.
    # Steps        : 1) Put the start in a min-heap ordered by g. 2) Pop the
    #                cheapest node; skip it if a cheaper copy was already expanded.
    #                3) Record it, stop if it is the goal. 4) For each neighbor
    #                compute new g = g + step cost, and push it if it is cheaper
    #                than any known g. 5) Track the biggest heap size.
    def _search_ucs(self, allow_diagonal: bool) -> SearchResult:
        start_position = self.grid_model.start_pos
        goal_position = self.grid_model.goal_pos

        tie_breaker = 0
        heap: list = []
        heapq.heappush(heap, (0.0, tie_breaker, SearchNode(start_position, None, 0.0, 0)))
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
                return self._build_result(
                    ALGORITHM_UCS, node, visited_order, frontier_added,
                    len(visited_order), peak_frontier_size,
                )

            for next_position, step_cost in self._get_moves(node.position, allow_diagonal):
                new_g_cost = node.g_cost + step_cost
                known_g_cost = best_g_cost.get(next_position)
                if known_g_cost is None or new_g_cost < known_g_cost:
                    best_g_cost[next_position] = new_g_cost
                    tie_breaker += 1
                    next_node = SearchNode(next_position, node, new_g_cost, node.depth + 1)
                    heapq.heappush(heap, (new_g_cost, tie_breaker, next_node))
                    newly_added.append(next_position)

            if len(heap) > peak_frontier_size:
                peak_frontier_size = len(heap)

        return self._build_result(
            ALGORITHM_UCS, None, visited_order, frontier_added,
            len(visited_order), peak_frontier_size,
        )

    # What it does : A* Search. Expands the node with the smallest f = g + h, where
    #                h is an admissible Manhattan or Euclidean estimate, so it
    #                returns the minimum-cost route while exploring fewer cells than UCS.
    # Inputs       : heuristic_name and allow_diagonal.
    # Returns      : A SearchResult.
    # Steps        : 1) Put the start in a min-heap ordered by f. 2) Pop the node
    #                with the lowest f; skip it if already expanded. 3) Record it,
    #                stop if it is the goal. 4) For each neighbor compute new g,
    #                and when it is cheaper than any known g, push it with
    #                f = new g + heuristic. 5) Track the biggest heap size.
    def _search_astar(self, heuristic_name: str, allow_diagonal: bool) -> SearchResult:
        start_position = self.grid_model.start_pos
        goal_position = self.grid_model.goal_pos

        start_h_cost = self.calculate_heuristic(start_position, heuristic_name, allow_diagonal)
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
                return self._build_result(
                    ALGORITHM_ASTAR, node, visited_order, frontier_added,
                    len(visited_order), peak_frontier_size,
                )

            for next_position, step_cost in self._get_moves(node.position, allow_diagonal):
                new_g_cost = node.g_cost + step_cost
                known_g_cost = best_g_cost.get(next_position)
                if known_g_cost is None or new_g_cost < known_g_cost:
                    best_g_cost[next_position] = new_g_cost
                    h_cost = self.calculate_heuristic(next_position, heuristic_name, allow_diagonal)
                    tie_breaker += 1
                    next_node = SearchNode(next_position, node, new_g_cost, node.depth + 1)
                    heapq.heappush(heap, (new_g_cost + h_cost, tie_breaker, next_node))
                    newly_added.append(next_position)

            if len(heap) > peak_frontier_size:
                peak_frontier_size = len(heap)

        return self._build_result(
            ALGORITHM_ASTAR, None, visited_order, frontier_added,
            len(visited_order), peak_frontier_size,
        )


# ==============================================================================
# 5. TKINTER GUI APPLICATION (AegisRouteApp)
# ==============================================================================


class AegisRouteApp:
    """Midnight-themed Tkinter GUI for AegisRoute AI (Phase 2)."""

    # What it does : Builds the whole application window and its state.
    # Inputs       : root - the Tk root window.
    # Returns      : Nothing.
    # Steps        : 1) Create the grid model, generators and search engine.
    #                2) Create all Tk variables used by the sidebar and footer.
    #                3) Configure the window, styles, layout and canvas.
    #                4) Bind mouse and keyboard events and draw everything.
    def __init__(self, root: tk.Tk) -> None:
        self.root: tk.Tk = root
        self.model: GridModel = GridModel(DEFAULT_ROWS, DEFAULT_COLS)
        self.maze_generator: MazeGenerator = MazeGenerator()
        self.scenario_generator: WeightedScenarioGenerator = WeightedScenarioGenerator()
        self.search_engine: SearchEngine = SearchEngine(self.model)

        self.active_mode: str = MODE_WALL
        self._hover_coords: Optional[Tuple[int, int]] = None

        self._cell_rects: List[List[int]] = []
        self._start_badge_id: Optional[int] = None
        self._goal_badge_id: Optional[int] = None
        self._cell_size: float = float(DEFAULT_CELL_SIZE)
        self._offset_x: float = 0.0
        self._offset_y: float = 0.0

        self._animation_job: Optional[str] = None
        self._animation_result: Optional[SearchResult] = None
        self._animation_visited_index: int = 0
        self._animation_path_index: int = 0
        self._search_marks_visible: bool = False

        self.var_start_pos = tk.StringVar()
        self.var_goal_pos = tk.StringVar()
        self.var_wall_stats = tk.StringVar()
        self.var_road_stats = tk.StringVar()
        self.var_rubble_stats = tk.StringVar()
        self.var_flood_stats = tk.StringVar()
        self.var_footer_cursor = tk.StringVar(
            value="Cursor: Row --, Col --  |  Move pointer over grid"
        )
        self.var_footer_mode = tk.StringVar(
            value=f"Active Mode: {MODE_LABELS[MODE_WALL]}"
        )

        self.var_algorithm = tk.StringVar(value=ALGORITHM_ASTAR)
        self.var_heuristic = tk.StringVar(value=HEURISTIC_MANHATTAN)
        self.var_allow_diagonal = tk.BooleanVar(value=False)
        self.var_speed = tk.IntVar(value=2)
        self.var_speed_label = tk.StringVar(value=f"Speed: {SPEED_NAMES[2]}")

        self.var_metric_algorithm = tk.StringVar()
        self.var_metric_status = tk.StringVar()
        self.var_metric_nodes = tk.StringVar()
        self.var_metric_cost = tk.StringVar()
        self.var_metric_length = tk.StringVar()
        self.var_metric_time = tk.StringVar()
        self.var_metric_frontier = tk.StringVar()
        self.var_status_message = tk.StringVar()
        self.metric_status_label: Optional[tk.Label] = None

        self._mode_buttons: Dict[str, tk.Button] = {}
        self._button_colors: Dict[tk.Widget, Tuple[str, str]] = {}
        self.heuristic_combo: Optional[ttk.Combobox] = None
        self.sidebar_canvas: Optional[tk.Canvas] = None
        self.sidebar_frame: Optional[tk.Frame] = None
        self._sidebar_window_id: Optional[int] = None

        self._dpi_scale: float = self._detect_dpi_scale()
        self._configure_window()
        self._configure_ttk_styles()
        self._build_layout()
        self._init_canvas_items()
        self._bind_events()
        self._fit_window_to_content()
        self._reset_metrics_panel()
        self._update_heuristic_state()
        self._refresh_all()

    # ------------------------------------------------------------------
    # Window & Layout Construction
    # ------------------------------------------------------------------

    # What it does : Finds how much bigger the screen is than a standard 96 DPI screen.
    # Inputs       : None.
    # Returns      : A scale factor (1.0 or more).
    # Steps        : 1) Ask Tk for its scaling value. 2) Divide by 96/72.
    #                3) Fall back to 1.0 if Tk cannot answer.
    def _detect_dpi_scale(self) -> float:
        try:
            tk_scaling = float(self.root.tk.call("tk", "scaling"))
            return max(1.0, tk_scaling / (96.0 / 72.0))
        except Exception:
            return 1.0

    # What it does : Scales a pixel size so the UI looks right on any display.
    # Inputs       : px - the size in standard 96 DPI pixels.
    # Returns      : The scaled size as an integer (at least 1).
    # Steps        : 1) Multiply by the DPI scale. 2) Round and return.
    def _s(self, px: int) -> int:
        return max(1, int(round(px * self._dpi_scale)))

    # What it does : Sets the window title, color, size and minimum size.
    # Inputs       : None.
    # Returns      : Nothing.
    # Steps        : 1) Set title and background. 2) Compute a window size that
    #                fits the screen. 3) Center it and set its minimum size.
    #                4) Make the close button stop any running animation first.
    def _configure_window(self) -> None:
        self.root.title("AegisRoute AI — Disaster Rescue Search Studio")
        self.root.configure(bg=MidnightTheme.BG_PRIMARY)

        screen_w = self.root.winfo_screenwidth()
        screen_h = self.root.winfo_screenheight()
        win_w = min(self._s(1240), int(screen_w * 0.94))
        win_h = min(self._s(720), int(screen_h * 0.90))
        pos_x = max(0, (screen_w - win_w) // 2)
        pos_y = max(0, (screen_h - win_h) // 2)

        self.root.geometry(f"{win_w}x{win_h}+{pos_x}+{pos_y}")
        self.root.minsize(min(self._s(980), int(screen_w * 0.85)), min(self._s(580), int(screen_h * 0.80)))
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

    # What it does : Gives the dropdowns and the scrollbar a dark Midnight look.
    # Inputs       : None.
    # Returns      : Nothing.
    # Steps        : 1) Switch to the "clam" ttk theme (it allows custom colors).
    #                2) Style the combobox and the vertical scrollbar.
    #                3) Style the dropdown list popup colors.
    def _configure_ttk_styles(self) -> None:
        style = ttk.Style(self.root)
        style.theme_use("clam")
        style.configure(
            "Midnight.TCombobox",
            fieldbackground=MidnightTheme.BG_CARD_INNER,
            background=MidnightTheme.BG_CARD_INNER,
            foreground=MidnightTheme.TEXT_PRIMARY,
            arrowcolor=MidnightTheme.TEXT_PRIMARY,
            bordercolor=MidnightTheme.BORDER_STRONG,
            lightcolor=MidnightTheme.BG_CARD_INNER,
            darkcolor=MidnightTheme.BG_CARD_INNER,
            selectbackground=MidnightTheme.BG_CARD_INNER,
            selectforeground=MidnightTheme.TEXT_PRIMARY,
        )
        style.map(
            "Midnight.TCombobox",
            fieldbackground=[("readonly", MidnightTheme.BG_CARD_INNER), ("disabled", MidnightTheme.BG_CARD)],
            foreground=[("disabled", MidnightTheme.TEXT_HINT)],
            selectbackground=[("readonly", MidnightTheme.BG_CARD_INNER)],
            selectforeground=[("readonly", MidnightTheme.TEXT_PRIMARY)],
        )
        style.configure(
            "Midnight.Vertical.TScrollbar",
            background=MidnightTheme.BORDER_STRONG,
            troughcolor=MidnightTheme.BG_SURFACE,
            bordercolor=MidnightTheme.BG_SURFACE,
            arrowcolor=MidnightTheme.TEXT_SECONDARY,
            lightcolor=MidnightTheme.BORDER_STRONG,
            darkcolor=MidnightTheme.BORDER_STRONG,
        )
        self.root.option_add("*TCombobox*Listbox.background", MidnightTheme.BG_CARD_INNER)
        self.root.option_add("*TCombobox*Listbox.foreground", MidnightTheme.TEXT_PRIMARY)
        self.root.option_add("*TCombobox*Listbox.selectBackground", MidnightTheme.ACCENT_PRIMARY)
        self.root.option_add("*TCombobox*Listbox.selectForeground", MidnightTheme.TEXT_PRIMARY)

    # What it does : Makes sure the first window size never clips the sidebar.
    # Inputs       : None.
    # Returns      : Nothing.
    # Steps        : 1) Let Tk finish layout work. 2) Read the requested size.
    #                3) Resize and center the window within the screen limits.
    def _fit_window_to_content(self) -> None:
        self.root.update_idletasks()
        screen_w = self.root.winfo_screenwidth()
        screen_h = self.root.winfo_screenheight()
        req_w = max(self.root.winfo_width(), self.root.winfo_reqwidth())
        req_h = max(self.root.winfo_height(), self.root.winfo_reqheight())

        target_w = min(max(req_w, self._s(1240)), int(screen_w * 0.94))
        target_h = min(max(req_h, self._s(720)), int(screen_h * 0.90))
        pos_x = max(0, (screen_w - target_w) // 2)
        pos_y = max(0, (screen_h - target_h) // 2)
        self.root.geometry(f"{target_w}x{target_h}+{pos_x}+{pos_y}")

    # What it does : Lays out header, workspace, footer and divider lines.
    # Inputs       : None.
    # Returns      : Nothing.
    # Steps        : 1) Let the workspace row stretch. 2) Build the header,
    #                a divider, the workspace, another divider and the footer.
    def _build_layout(self) -> None:
        self.root.grid_rowconfigure(2, weight=1)
        self.root.grid_columnconfigure(0, weight=1)

        self._build_header()
        tk.Frame(self.root, bg=MidnightTheme.BORDER_SUBTLE, height=1).grid(
            row=1, column=0, columnspan=2, sticky="ew"
        )
        self._build_workspace()
        tk.Frame(self.root, bg=MidnightTheme.BORDER_SUBTLE, height=1).grid(
            row=3, column=0, columnspan=2, sticky="ew"
        )
        self._build_footer()

    # What it does : Builds the top title bar with the grid-size badge.
    # Inputs       : None.
    # Returns      : Nothing.
    # Steps        : 1) Create the header frame. 2) Add the title and subtitle
    #                on the left. 3) Add the grid-size badge on the right.
    def _build_header(self) -> None:
        header = tk.Frame(
            self.root,
            bg=MidnightTheme.BG_SURFACE,
            padx=self._s(16),
            pady=self._s(7),
        )
        header.grid(row=0, column=0, columnspan=2, sticky="ew")

        title_box = tk.Frame(header, bg=MidnightTheme.BG_SURFACE)
        title_box.pack(side="left", fill="y")

        tk.Label(
            title_box,
            text="AegisRoute AI",
            font=("Segoe UI", 14, "bold"),
            fg=MidnightTheme.TEXT_PRIMARY,
            bg=MidnightTheme.BG_SURFACE,
        ).pack(anchor="w")

        tk.Label(
            title_box,
            text="Intelligent Disaster Rescue & Autonomous Emergency Navigation  |  CSC262 AI Lab",
            font=("Segoe UI", 8),
            fg=MidnightTheme.TEXT_MUTED,
            bg=MidnightTheme.BG_SURFACE,
        ).pack(anchor="w")

        badge = tk.Label(
            header,
            text=f"GRID {self.model.rows} × {self.model.cols}",
            font=("Consolas", 9, "bold"),
            fg=MidnightTheme.ACCENT_CYAN,
            bg=MidnightTheme.BG_CARD,
            padx=self._s(10),
            pady=self._s(4),
            highlightbackground=MidnightTheme.BORDER_SUBTLE,
            highlightthickness=1,
        )
        badge.pack(side="right", pady=2)

    # What it does : Builds the middle area: the grid canvas and the right sidebar.
    # Inputs       : None.
    # Returns      : Nothing.
    # Steps        : 1) Create the canvas container and the canvas.
    #                2) Create the sidebar wrapper with a left border line.
    #                3) Fill the scrollable sidebar with all the control cards.
    def _build_workspace(self) -> None:
        canvas_container = tk.Frame(
            self.root,
            bg=MidnightTheme.BG_PRIMARY,
            padx=self._s(14),
            pady=self._s(10),
        )
        canvas_container.grid(row=2, column=0, sticky="nsew")
        canvas_container.grid_rowconfigure(0, weight=1)
        canvas_container.grid_columnconfigure(0, weight=1)

        init_w = self._s(self.model.cols * DEFAULT_CELL_SIZE + 8)
        init_h = self._s(self.model.rows * DEFAULT_CELL_SIZE + 8)
        self.canvas = tk.Canvas(
            canvas_container,
            width=init_w,
            height=init_h,
            bg=MidnightTheme.BG_PRIMARY,
            highlightthickness=0,
            cursor="crosshair",
        )
        self.canvas.grid(row=0, column=0, sticky="nsew")

        sidebar_wrapper = tk.Frame(
            self.root,
            bg=MidnightTheme.BG_SURFACE,
            width=self._s(350),
        )
        sidebar_wrapper.grid(row=2, column=1, sticky="ns")
        sidebar_wrapper.pack_propagate(False)

        tk.Frame(
            sidebar_wrapper,
            bg=MidnightTheme.BORDER_SUBTLE,
            width=1,
        ).pack(side="left", fill="y")

        self._build_scrollable_sidebar(sidebar_wrapper)

        self._build_search_card(self.sidebar_frame)
        self._build_metrics_card(self.sidebar_frame)
        self._build_mode_card(self.sidebar_frame)
        self._build_controls_card(self.sidebar_frame)
        self._build_status_legend_card(self.sidebar_frame)
        self._build_hints_footer(self.sidebar_frame)

    # What it does : Creates a sidebar that scrolls, so every control fits on small screens.
    # Inputs       : wrapper - the frame that will hold the scrollable area.
    # Returns      : Nothing (stores sidebar_canvas and sidebar_frame on self).
    # Steps        : 1) Create a canvas and a dark scrollbar linked together.
    #                2) Put a frame inside the canvas to hold the cards.
    #                3) Bind resize events so the scroll area always matches.
    def _build_scrollable_sidebar(self, wrapper: tk.Frame) -> None:
        self.sidebar_canvas = tk.Canvas(
            wrapper,
            bg=MidnightTheme.BG_SURFACE,
            highlightthickness=0,
        )
        scrollbar = ttk.Scrollbar(
            wrapper,
            orient="vertical",
            style="Midnight.Vertical.TScrollbar",
            command=self.sidebar_canvas.yview,
        )
        self.sidebar_canvas.configure(yscrollcommand=scrollbar.set)
        scrollbar.pack(side="right", fill="y")
        self.sidebar_canvas.pack(side="left", fill="both", expand=True)

        self.sidebar_frame = tk.Frame(
            self.sidebar_canvas,
            bg=MidnightTheme.BG_SURFACE,
            padx=self._s(12),
            pady=self._s(10),
        )
        self._sidebar_window_id = self.sidebar_canvas.create_window(
            (0, 0), window=self.sidebar_frame, anchor="nw"
        )
        self.sidebar_frame.bind("<Configure>", self._on_sidebar_content_resize)
        self.sidebar_canvas.bind("<Configure>", self._on_sidebar_canvas_resize)

    # What it does : Updates the scrollable height when the sidebar content changes size.
    # Inputs       : _event - the Tk resize event (not used).
    # Returns      : Nothing.
    # Steps        : 1) Read the bounding box of everything in the sidebar canvas.
    #                2) Use it as the new scroll region.
    def _on_sidebar_content_resize(self, _event: tk.Event) -> None:
        self.sidebar_canvas.configure(scrollregion=self.sidebar_canvas.bbox("all"))

    # What it does : Keeps the sidebar content as wide as its canvas.
    # Inputs       : event - the Tk resize event holding the new width.
    # Returns      : Nothing.
    # Steps        : 1) Set the inner window width to the canvas width.
    def _on_sidebar_canvas_resize(self, event: tk.Event) -> None:
        self.sidebar_canvas.itemconfigure(self._sidebar_window_id, width=event.width)

    # What it does : Scrolls the sidebar with the mouse wheel when the pointer is over it.
    # Inputs       : event - the Tk mouse wheel event.
    # Returns      : Nothing.
    # Steps        : 1) Find which widget is under the pointer. 2) Walk up its
    #                parents to see if it belongs to the sidebar. 3) If yes, scroll
    #                the canvas by one unit per wheel notch.
    def _on_mouse_wheel(self, event: tk.Event) -> None:
        widget = self.root.winfo_containing(event.x_root, event.y_root)
        while widget is not None:
            if widget == self.sidebar_canvas:
                scroll_units = int(-1 * (event.delta / 120))
                self.sidebar_canvas.yview_scroll(scroll_units, "units")
                return
            widget = widget.master

    # What it does : Creates a titled card (rounded panel look) inside the sidebar.
    # Inputs       : parent frame and the card title text.
    # Returns      : The card Frame where the caller adds its widgets.
    # Steps        : 1) Create a bordered frame. 2) Add the cyan title label.
    #                3) Add a thin divider line under the title.
    def _create_sidebar_card(self, parent: tk.Frame, title: str) -> tk.Frame:
        card = tk.Frame(
            parent,
            bg=MidnightTheme.BG_CARD,
            padx=self._s(10),
            pady=self._s(7),
            highlightbackground=MidnightTheme.BORDER_SUBTLE,
            highlightthickness=1,
        )
        card.pack(fill="x", pady=(0, self._s(7)))

        tk.Label(
            card,
            text=title,
            font=("Segoe UI", 8, "bold"),
            fg=MidnightTheme.ACCENT_CYAN,
            bg=MidnightTheme.BG_CARD,
        ).pack(anchor="w")

        tk.Frame(card, bg=MidnightTheme.BORDER_STRONG, height=1).pack(
            fill="x", pady=(self._s(3), self._s(5))
        )
        return card

    # What it does : Creates a flat colored button with a hover color change.
    # Inputs       : parent widget, button text, normal color, hover color,
    #                text color, command to run on click, font size and padding.
    # Returns      : The new tk.Button (the caller places it with pack or grid).
    # Steps        : 1) Create the button with the given colors. 2) Remember its
    #                normal and hover colors. 3) Bind mouse enter/leave to change color.
    def _create_button(
        self,
        parent: tk.Widget,
        text: str,
        normal_bg: str,
        hover_bg: str,
        text_color: str,
        command,
        font_size: int = 8,
        vertical_padding: int = 4,
    ) -> tk.Button:
        button = tk.Button(
            parent,
            text=text,
            font=("Segoe UI", font_size, "bold"),
            fg=text_color,
            bg=normal_bg,
            activebackground=hover_bg,
            activeforeground=MidnightTheme.TEXT_PRIMARY,
            bd=0,
            relief="flat",
            pady=self._s(vertical_padding),
            cursor="hand2",
            command=command,
        )
        self._button_colors[button] = (normal_bg, hover_bg)
        button.bind("<Enter>", self._on_button_enter)
        button.bind("<Leave>", self._on_button_leave)
        return button

    # What it does : Changes a button to its hover color when the mouse enters.
    # Inputs       : event - the Tk event (event.widget is the button).
    # Returns      : Nothing.
    # Steps        : 1) Look up the hover color saved for this button.
    #                2) Apply it as the background.
    def _on_button_enter(self, event: tk.Event) -> None:
        colors = self._button_colors.get(event.widget)
        if colors is not None:
            event.widget.configure(bg=colors[1])

    # What it does : Restores a button's normal color when the mouse leaves.
    # Inputs       : event - the Tk event (event.widget is the button).
    # Returns      : Nothing.
    # Steps        : 1) Look up the normal color saved for this button.
    #                2) Apply it as the background.
    def _on_button_leave(self, event: tk.Event) -> None:
        colors = self._button_colors.get(event.widget)
        if colors is not None:
            event.widget.configure(bg=colors[0])

    # What it does : Builds the SEARCH card: algorithm, heuristic, diagonal toggle,
    #                speed slider and the Run Search / Clear Search buttons.
    # Inputs       : parent - the sidebar frame.
    # Returns      : Nothing.
    # Steps        : 1) Add the algorithm dropdown. 2) Add the heuristic dropdown.
    #                3) Add the Allow Diagonal checkbox. 4) Add the speed slider.
    #                5) Add the two action buttons.
    def _build_search_card(self, parent: tk.Frame) -> None:
        card = self._create_sidebar_card(parent, "SEARCH CONTROLS")

        tk.Label(
            card,
            text="Algorithm",
            font=("Segoe UI", 8),
            fg=MidnightTheme.TEXT_SECONDARY,
            bg=MidnightTheme.BG_CARD,
        ).pack(anchor="w")
        algorithm_combo = ttk.Combobox(
            card,
            textvariable=self.var_algorithm,
            values=ALGORITHM_NAMES,
            state="readonly",
            style="Midnight.TCombobox",
            font=("Segoe UI", 9),
        )
        algorithm_combo.pack(fill="x", pady=(0, self._s(4)))
        algorithm_combo.bind("<<ComboboxSelected>>", self._on_algorithm_changed)

        tk.Label(
            card,
            text="Heuristic (A* only)",
            font=("Segoe UI", 8),
            fg=MidnightTheme.TEXT_SECONDARY,
            bg=MidnightTheme.BG_CARD,
        ).pack(anchor="w")
        self.heuristic_combo = ttk.Combobox(
            card,
            textvariable=self.var_heuristic,
            values=HEURISTIC_NAMES,
            state="readonly",
            style="Midnight.TCombobox",
            font=("Segoe UI", 9),
        )
        self.heuristic_combo.pack(fill="x", pady=(0, self._s(4)))
        self.heuristic_combo.bind("<<ComboboxSelected>>", self._on_algorithm_changed)

        tk.Checkbutton(
            card,
            text="Allow Diagonal (8-way)",
            variable=self.var_allow_diagonal,
            font=("Segoe UI", 8),
            fg=MidnightTheme.TEXT_SECONDARY,
            bg=MidnightTheme.BG_CARD,
            activebackground=MidnightTheme.BG_CARD,
            activeforeground=MidnightTheme.TEXT_PRIMARY,
            selectcolor=MidnightTheme.BG_CARD_INNER,
            highlightthickness=0,
            bd=0,
            cursor="hand2",
        ).pack(anchor="w", pady=(0, self._s(4)))

        tk.Label(
            card,
            textvariable=self.var_speed_label,
            font=("Segoe UI", 8),
            fg=MidnightTheme.TEXT_SECONDARY,
            bg=MidnightTheme.BG_CARD,
        ).pack(anchor="w")
        tk.Scale(
            card,
            from_=0,
            to=5,
            orient="horizontal",
            showvalue=False,
            variable=self.var_speed,
            command=self._on_speed_changed,
            bg=MidnightTheme.BG_CARD,
            fg=MidnightTheme.TEXT_PRIMARY,
            troughcolor=MidnightTheme.BG_CARD_INNER,
            activebackground=MidnightTheme.ACCENT_PRIMARY,
            highlightthickness=0,
            bd=0,
            sliderrelief="flat",
        ).pack(fill="x", pady=(0, self._s(2)))

        speed_hint = tk.Frame(card, bg=MidnightTheme.BG_CARD)
        speed_hint.pack(fill="x", pady=(0, self._s(5)))
        tk.Label(
            speed_hint, text="Instant", font=("Segoe UI", 7),
            fg=MidnightTheme.TEXT_HINT, bg=MidnightTheme.BG_CARD,
        ).pack(side="left")
        tk.Label(
            speed_hint, text="Slow", font=("Segoe UI", 7),
            fg=MidnightTheme.TEXT_HINT, bg=MidnightTheme.BG_CARD,
        ).pack(side="right")

        run_button = self._create_button(
            card, "Run Search  [Enter]", MidnightTheme.ACCENT_RUN,
            MidnightTheme.ACCENT_RUN_HOVER, MidnightTheme.TEXT_PRIMARY,
            self.on_run_search, font_size=9, vertical_padding=5,
        )
        run_button.pack(fill="x", pady=(0, self._s(5)))

        clear_search_button = self._create_button(
            card, "Clear Search  [C]", MidnightTheme.BTN_SECONDARY,
            MidnightTheme.BTN_SECONDARY_HOVER, MidnightTheme.TEXT_SECONDARY,
            self.on_clear_search,
        )
        clear_search_button.pack(fill="x")

    # What it does : Builds the LIVE METRICS card with seven read-only rows.
    # Inputs       : parent - the sidebar frame.
    # Returns      : Nothing.
    # Steps        : 1) Create the card. 2) Add one row per metric (algorithm,
    #                status, nodes, cost, length, time, peak frontier).
    #                3) Add a short status message line under the rows.
    def _build_metrics_card(self, parent: tk.Frame) -> None:
        card = self._create_sidebar_card(parent, "LIVE METRICS")

        self._add_metric_row(card, "Active Algorithm", self.var_metric_algorithm)
        self.metric_status_label = self._add_metric_row(card, "Status", self.var_metric_status)
        self._add_metric_row(card, "Nodes Explored", self.var_metric_nodes)
        self._add_metric_row(card, "Path Cost", self.var_metric_cost)
        self._add_metric_row(card, "Path Length (steps)", self.var_metric_length)
        self._add_metric_row(card, "Execution Time", self.var_metric_time)
        self._add_metric_row(card, "Peak Frontier Size", self.var_metric_frontier)

        tk.Label(
            card,
            textvariable=self.var_status_message,
            font=("Segoe UI", 7),
            fg=MidnightTheme.TEXT_MUTED,
            bg=MidnightTheme.BG_CARD,
            wraplength=self._s(290),
            justify="left",
        ).pack(anchor="w", pady=(self._s(3), 0))

    # What it does : Adds one "title ... value" row to a metrics card.
    # Inputs       : card frame, the row title and the StringVar holding the value.
    # Returns      : The value Label (so its color can be changed later).
    # Steps        : 1) Create a row frame. 2) Add the title on the left.
    #                3) Add the value label on the right and return it.
    def _add_metric_row(
        self, card: tk.Frame, title: str, variable: tk.StringVar
    ) -> tk.Label:
        row = tk.Frame(card, bg=MidnightTheme.BG_CARD)
        row.pack(fill="x", pady=(0, self._s(2)))

        tk.Label(
            row,
            text=title,
            font=("Segoe UI", 8),
            fg=MidnightTheme.TEXT_SECONDARY,
            bg=MidnightTheme.BG_CARD,
        ).pack(side="left")

        value_label = tk.Label(
            row,
            textvariable=variable,
            font=("Consolas", 9, "bold"),
            fg=MidnightTheme.TEXT_PRIMARY,
            bg=MidnightTheme.BG_CARD,
        )
        value_label.pack(side="right")
        return value_label

    # What it does : Builds the TERRAIN BRUSH card with six mode buttons in two columns.
    # Inputs       : parent - the sidebar frame.
    # Returns      : Nothing.
    # Steps        : 1) Create the card and a two-column button grid.
    #                2) For every mode create a button that calls set_mode.
    #                3) Remember each button so it can be highlighted later.
    def _build_mode_card(self, parent: tk.Frame) -> None:
        card = self._create_sidebar_card(parent, "INTERACTION MODE / TERRAIN BRUSH")

        button_grid = tk.Frame(card, bg=MidnightTheme.BG_CARD)
        button_grid.pack(fill="x")
        button_grid.grid_columnconfigure(0, weight=1, uniform="modes")
        button_grid.grid_columnconfigure(1, weight=1, uniform="modes")

        for index, mode_key in enumerate(MODE_ORDER):
            button = tk.Button(
                button_grid,
                text=MODE_BUTTON_TEXT[mode_key],
                font=("Segoe UI", 8, "bold"),
                anchor="w",
                padx=self._s(8),
                pady=self._s(3),
                bd=0,
                relief="flat",
                cursor="hand2",
                command=partial(self.set_mode, mode_key),
            )
            grid_row = index // 2
            grid_col = index % 2
            button.grid(
                row=grid_row,
                column=grid_col,
                sticky="ew",
                padx=(0 if grid_col == 0 else self._s(3), self._s(3) if grid_col == 0 else 0),
                pady=(0, self._s(3)),
            )
            self._mode_buttons[mode_key] = button

    # What it does : Builds the GRID CONTROLS card (maze, weighted scenario, clear
    #                walls and full reset).
    # Inputs       : parent - the sidebar frame.
    # Returns      : Nothing.
    # Steps        : 1) Add the big Generate Maze button. 2) Add the Generate
    #                Weighted Scenario button. 3) Add Clear Walls and Full Reset
    #                side by side.
    def _build_controls_card(self, parent: tk.Frame) -> None:
        card = self._create_sidebar_card(parent, "GRID CONTROLS")

        maze_button = self._create_button(
            card, "Generate Maze  [M]", MidnightTheme.ACCENT_PRIMARY,
            MidnightTheme.ACCENT_PRIMARY_HOVER, MidnightTheme.TEXT_PRIMARY,
            self.on_generate_maze, font_size=9, vertical_padding=5,
        )
        maze_button.pack(fill="x", pady=(0, self._s(5)))

        scenario_button = self._create_button(
            card, "Generate Weighted Scenario  [W]", MidnightTheme.CELL_RUBBLE,
            "#9a3412", MidnightTheme.TEXT_PRIMARY,
            self.on_generate_weighted_scenario, font_size=9, vertical_padding=5,
        )
        scenario_button.pack(fill="x", pady=(0, self._s(5)))

        button_row = tk.Frame(card, bg=MidnightTheme.BG_CARD)
        button_row.pack(fill="x")
        button_row.grid_columnconfigure(0, weight=1)
        button_row.grid_columnconfigure(1, weight=1)

        clear_button = self._create_button(
            button_row, "Clear Walls", MidnightTheme.BTN_SECONDARY,
            MidnightTheme.BTN_SECONDARY_HOVER, MidnightTheme.TEXT_SECONDARY,
            self.on_clear_walls,
        )
        clear_button.grid(row=0, column=0, sticky="ew", padx=(0, self._s(4)))

        reset_button = self._create_button(
            button_row, "Full Reset", MidnightTheme.BTN_DANGER,
            MidnightTheme.BTN_DANGER_HOVER, MidnightTheme.TEXT_SECONDARY,
            self.on_full_reset,
        )
        reset_button.grid(row=0, column=1, sticky="ew", padx=(self._s(4), 0))

    # What it does : Builds the STATUS & LEGEND card listing every cell color.
    # Inputs       : parent - the sidebar frame.
    # Returns      : Nothing.
    # Steps        : 1) Create the card. 2) Describe each legend row as
    #                (fill color, border color, badge letter, text, value
    #                variable, value color). 3) Add every row with _add_legend_row.
    def _build_status_legend_card(self, parent: tk.Frame) -> None:
        card = self._create_sidebar_card(parent, "STATUS & LEGEND")

        rows = [
            (MidnightTheme.CELL_START, MidnightTheme.CELL_START, "S",
             "Start (Ambulance / Rescue)", self.var_start_pos, MidnightTheme.CELL_START),
            (MidnightTheme.CELL_GOAL, MidnightTheme.CELL_GOAL, "G",
             "Goal (Hospital)", self.var_goal_pos, MidnightTheme.CELL_GOAL),
            (MidnightTheme.CELL_WALL, MidnightTheme.BORDER_STRONG, "",
             "Fire / Collapsed Wall (Blocked)", self.var_wall_stats, MidnightTheme.TEXT_PRIMARY),
            (MidnightTheme.CELL_ROAD, MidnightTheme.BORDER_STRONG, "1",
             "Clear Road (Cost: 1)", self.var_road_stats, MidnightTheme.TEXT_SECONDARY),
            (MidnightTheme.CELL_RUBBLE, MidnightTheme.CELL_RUBBLE, "4",
             "Rubble / Traffic (Cost: 4)", self.var_rubble_stats, MidnightTheme.CELL_RUBBLE),
            (MidnightTheme.CELL_FLOOD, MidnightTheme.CELL_FLOOD, "8",
             "Flooded Street (Cost: 8)", self.var_flood_stats, MidnightTheme.CELL_FLOOD),
            (MidnightTheme.CELL_VISITED, MidnightTheme.CELL_VISITED, "",
             "Visited / Explored", None, MidnightTheme.TEXT_SECONDARY),
            (MidnightTheme.CELL_FRONTIER, MidnightTheme.CELL_FRONTIER, "",
             "Frontier (Waiting)", None, MidnightTheme.TEXT_SECONDARY),
            (MidnightTheme.CELL_PATH, MidnightTheme.CELL_PATH, "",
             "Final Rescue Path", None, MidnightTheme.TEXT_SECONDARY),
        ]

        for index, row_spec in enumerate(rows):
            is_last_row = index == len(rows) - 1
            self._add_legend_row(card, row_spec, is_last_row)

    # What it does : Adds one legend row (color swatch, description, optional value).
    # Inputs       : card frame, a row spec tuple and whether it is the last row.
    # Returns      : Nothing.
    # Steps        : 1) Unpack the tuple. 2) Add the color swatch on the left.
    #                3) Add the description. 4) If a value variable exists, add it
    #                on the right.
    def _add_legend_row(self, card: tk.Frame, row_spec: tuple, is_last_row: bool) -> None:
        fill_hex, border_hex, badge_char, description, variable, value_color = row_spec

        row = tk.Frame(card, bg=MidnightTheme.BG_CARD)
        pad_bottom = 0 if is_last_row else self._s(4)
        row.pack(fill="x", pady=(0, pad_bottom))

        tk.Label(
            row,
            text=badge_char,
            font=("Segoe UI", 8, "bold"),
            fg=MidnightTheme.TEXT_PRIMARY,
            bg=fill_hex,
            width=2,
            height=1,
            highlightbackground=border_hex,
            highlightthickness=1,
        ).pack(side="left", padx=(0, self._s(8)))

        tk.Label(
            row,
            text=description,
            font=("Segoe UI", 8),
            fg=MidnightTheme.TEXT_SECONDARY,
            bg=MidnightTheme.BG_CARD,
        ).pack(side="left", anchor="w")

        if variable is not None:
            tk.Label(
                row,
                textvariable=variable,
                font=("Consolas", 8, "bold"),
                fg=value_color,
                bg=MidnightTheme.BG_CARD,
            ).pack(side="right", anchor="e")

    # What it does : Adds small keyboard / mouse hint lines at the bottom of the sidebar.
    # Inputs       : parent - the sidebar frame.
    # Returns      : Nothing.
    # Steps        : 1) Create a frame. 2) Add one small label per hint line.
    def _build_hints_footer(self, parent: tk.Frame) -> None:
        hints = tk.Frame(parent, bg=MidnightTheme.BG_SURFACE)
        hints.pack(fill="x", pady=(2, 0))

        hint_lines = [
            "Left Drag: Apply Brush  |  Right Drag: Erase to Road",
            "Keys: [1] Fire  [2] Start  [3] Goal  [4] Road  [5] Rubble  [6] Flood",
            "[M] Maze  [W] Weighted  [Enter] Run  [C] Clear Search",
        ]
        for line in hint_lines:
            tk.Label(
                hints,
                text=line,
                font=("Segoe UI", 7),
                fg=MidnightTheme.TEXT_HINT,
                bg=MidnightTheme.BG_SURFACE,
            ).pack(anchor="center")

    # What it does : Builds the bottom status bar (cursor info and active mode).
    # Inputs       : None.
    # Returns      : Nothing.
    # Steps        : 1) Create the footer frame. 2) Add the cursor label on the
    #                left. 3) Add the mode label on the right.
    def _build_footer(self) -> None:
        footer = tk.Frame(
            self.root,
            bg=MidnightTheme.BG_SURFACE,
            padx=self._s(16),
            pady=self._s(4),
        )
        footer.grid(row=4, column=0, columnspan=2, sticky="ew")

        tk.Label(
            footer,
            textvariable=self.var_footer_cursor,
            font=("Consolas", 8),
            fg=MidnightTheme.TEXT_SECONDARY,
            bg=MidnightTheme.BG_SURFACE,
        ).pack(side="left")

        tk.Label(
            footer,
            textvariable=self.var_footer_mode,
            font=("Segoe UI", 8, "bold"),
            fg=MidnightTheme.ACCENT_CYAN,
            bg=MidnightTheme.BG_SURFACE,
        ).pack(side="right")

    # ------------------------------------------------------------------
    # Canvas Initialization & Rendering
    # ------------------------------------------------------------------

    # What it does : Creates one canvas rectangle per cell plus the S and G badges.
    # Inputs       : None.
    # Returns      : Nothing (stores the canvas item ids on self).
    # Steps        : 1) Delete anything on the canvas. 2) Create a placeholder
    #                rectangle for each grid cell and remember its id.
    #                3) Create the "S" and "G" text badges.
    def _init_canvas_items(self) -> None:
        self.canvas.delete("all")
        self._cell_rects = []

        for r in range(self.model.rows):
            row_rects: List[int] = []
            for c in range(self.model.cols):
                rect_id = self.canvas.create_rectangle(
                    0,
                    0,
                    1,
                    1,
                    fill=MidnightTheme.CELL_ROAD,
                    outline=MidnightTheme.CELL_ROAD_OUTLINE,
                    width=1,
                )
                row_rects.append(rect_id)
            self._cell_rects.append(row_rects)

        self._start_badge_id = self.canvas.create_text(
            0,
            0,
            text="S",
            fill=MidnightTheme.TEXT_PRIMARY,
            font=("Segoe UI", 10, "bold"),
        )
        self._goal_badge_id = self.canvas.create_text(
            0,
            0,
            text="G",
            fill=MidnightTheme.TEXT_PRIMARY,
            font=("Segoe UI", 10, "bold"),
        )

    # What it does : Sizes and positions every cell rectangle to fit the canvas.
    # Inputs       : None.
    # Returns      : Nothing.
    # Steps        : 1) Read the canvas size. 2) Choose the biggest square cell
    #                size that fits. 3) Center the grid. 4) Move every rectangle
    #                to its pixel box. 5) Re-position the S and G badges.
    def _layout_canvas_geometry(self) -> None:
        cw = max(self.canvas.winfo_width(), 1)
        ch = max(self.canvas.winfo_height(), 1)
        padding = 6.0

        usable_w = max(cw - 2 * padding, self.model.cols * 8)
        usable_h = max(ch - 2 * padding, self.model.rows * 8)

        self._cell_size = min(usable_w / self.model.cols, usable_h / self.model.rows)
        grid_w = self._cell_size * self.model.cols
        grid_h = self._cell_size * self.model.rows
        self._offset_x = (cw - grid_w) / 2.0
        self._offset_y = (ch - grid_h) / 2.0

        gap = 1.0 if self._cell_size >= 14 else 0.5
        for r in range(self.model.rows):
            y0 = self._offset_y + r * self._cell_size + gap
            y1 = self._offset_y + (r + 1) * self._cell_size - gap
            for c in range(self.model.cols):
                x0 = self._offset_x + c * self._cell_size + gap
                x1 = self._offset_x + (c + 1) * self._cell_size - gap
                self.canvas.coords(self._cell_rects[r][c], x0, y0, x1, y1)

        self._position_endpoint_badges()

    # What it does : Centers the S and G letters over the Start and Goal cells.
    # Inputs       : None.
    # Returns      : Nothing.
    # Steps        : 1) Pick a font size from the cell size. 2) Compute the pixel
    #                center of the Start cell and move the S badge there.
    #                3) Do the same for the Goal and the G badge.
    def _position_endpoint_badges(self) -> None:
        font_size = max(7, min(14, int(self._cell_size * 0.48)))
        badge_font = ("Segoe UI", font_size, "bold")

        sr, sc = self.model.start_pos
        sx = self._offset_x + (sc + 0.5) * self._cell_size
        sy = self._offset_y + (sr + 0.5) * self._cell_size
        if self._start_badge_id is not None:
            self.canvas.coords(self._start_badge_id, sx, sy)
            self.canvas.itemconfigure(self._start_badge_id, font=badge_font)
            self.canvas.tag_raise(self._start_badge_id)

        gr, gc = self.model.goal_pos
        gx = self._offset_x + (gc + 0.5) * self._cell_size
        gy = self._offset_y + (gr + 0.5) * self._cell_size
        if self._goal_badge_id is not None:
            self.canvas.coords(self._goal_badge_id, gx, gy)
            self.canvas.itemconfigure(self._goal_badge_id, font=badge_font)
            self.canvas.tag_raise(self._goal_badge_id)

    # What it does : Chooses the fill and outline color of a cell from its state.
    # Inputs       : cell - the Cell to color.
    # Returns      : A (fill color, outline color) tuple.
    # Steps        : 1) Check states in priority order: Start, Goal, Wall, final
    #                Path, Visited, Frontier, Rubble, Flood. 2) If none apply, use
    #                the hover color when the mouse is over the cell, else road color.
    def _cell_colors(self, cell: Cell) -> Tuple[str, str]:
        if cell.is_start:
            return (MidnightTheme.CELL_START, MidnightTheme.CELL_START)
        if cell.is_goal:
            return (MidnightTheme.CELL_GOAL, MidnightTheme.CELL_GOAL)
        if cell.is_wall:
            return (MidnightTheme.CELL_WALL, MidnightTheme.CELL_WALL_OUTLINE)
        if cell.is_path:
            return (MidnightTheme.CELL_PATH, MidnightTheme.CELL_PATH)
        if cell.is_visited:
            return (MidnightTheme.CELL_VISITED, MidnightTheme.CELL_ROAD_OUTLINE)
        if cell.is_frontier:
            return (MidnightTheme.CELL_FRONTIER, MidnightTheme.CELL_ROAD_OUTLINE)
        if cell.terrain == TERRAIN_RUBBLE:
            return (MidnightTheme.CELL_RUBBLE, MidnightTheme.CELL_ROAD_OUTLINE)
        if cell.terrain == TERRAIN_FLOOD:
            return (MidnightTheme.CELL_FLOOD, MidnightTheme.CELL_ROAD_OUTLINE)

        if self._hover_coords == (cell.row, cell.col):
            return (MidnightTheme.CELL_HOVER, MidnightTheme.BORDER_STRONG)
        return (MidnightTheme.CELL_ROAD, MidnightTheme.CELL_ROAD_OUTLINE)

    # What it does : Repaints one cell rectangle with its current colors.
    # Inputs       : row and col of the cell.
    # Returns      : Nothing.
    # Steps        : 1) Find the cell (do nothing if outside). 2) Ask for its
    #                colors. 3) Apply them to the canvas rectangle.
    def _redraw_cell(self, row: int, col: int) -> None:
        cell = self.model.get_cell(row, col)
        if cell is None:
            return
        fill, outline = self._cell_colors(cell)
        self.canvas.itemconfigure(
            self._cell_rects[row][col], fill=fill, outline=outline
        )

    # What it does : Repaints every cell and the S/G badges.
    # Inputs       : None.
    # Returns      : Nothing.
    # Steps        : 1) Loop over all rows and columns calling _redraw_cell.
    #                2) Re-position the badges.
    def _redraw_all_cells(self) -> None:
        for r in range(self.model.rows):
            for c in range(self.model.cols):
                self._redraw_cell(r, c)
        self._position_endpoint_badges()

    # What it does : Refreshes the grid, sidebar numbers, mode buttons and footer.
    # Inputs       : None.
    # Returns      : Nothing.
    # Steps        : 1) Redraw all cells. 2) Update counts. 3) Update the mode
    #                button highlight. 4) Update the footer cursor text.
    def _refresh_all(self) -> None:
        self._redraw_all_cells()
        self._update_status_labels()
        self._update_mode_buttons()
        self._update_footer_cursor(self._hover_coords)

    # ------------------------------------------------------------------
    # Event Binding & Interaction Handlers
    # ------------------------------------------------------------------

    # What it does : Connects mouse and keyboard events to their handler methods.
    # Inputs       : None.
    # Returns      : Nothing.
    # Steps        : 1) Bind canvas resize, click, drag, hover and leave events.
    #                2) Bind the mouse wheel for sidebar scrolling.
    #                3) Bind keys 1-6 to modes, M to maze, W to weighted
    #                scenario, Enter to run search and C to clear search.
    def _bind_events(self) -> None:
        self.canvas.bind("<Configure>", self._on_canvas_resize)
        self.canvas.bind("<Button-1>", self._on_left_press)
        self.canvas.bind("<B1-Motion>", self._on_left_press)
        self.canvas.bind("<Button-3>", self._on_right_press)
        self.canvas.bind("<B3-Motion>", self._on_right_press)
        self.canvas.bind("<Motion>", self._on_mouse_move)
        self.canvas.bind("<Leave>", self._on_mouse_leave)
        self.root.bind_all("<MouseWheel>", self._on_mouse_wheel)

        for key_name, mode_key in KEY_TO_MODE.items():
            self.root.bind(key_name, partial(self._on_key_set_mode, mode_key))
        self.root.bind("m", self._on_key_generate_maze)
        self.root.bind("M", self._on_key_generate_maze)
        self.root.bind("w", self._on_key_weighted_scenario)
        self.root.bind("W", self._on_key_weighted_scenario)
        self.root.bind("<Return>", self._on_key_run_search)
        self.root.bind("c", self._on_key_clear_search)
        self.root.bind("C", self._on_key_clear_search)

    # What it does : Re-fits the grid when the canvas is resized.
    # Inputs       : _event - the Tk resize event (not used).
    # Returns      : Nothing.
    # Steps        : 1) Recompute the cell size and positions.
    def _on_canvas_resize(self, _event: tk.Event) -> None:
        self._layout_canvas_geometry()

    # What it does : Keyboard shortcut handler that switches the interaction mode.
    # Inputs       : mode - the mode to switch to; _event - the key event.
    # Returns      : Nothing.
    # Steps        : 1) Call set_mode with the given mode.
    def _on_key_set_mode(self, mode: str, _event: tk.Event) -> None:
        self.set_mode(mode)

    # What it does : Keyboard shortcut handler for the Generate Maze button.
    # Inputs       : _event - the key event.
    # Returns      : Nothing.
    # Steps        : 1) Call on_generate_maze.
    def _on_key_generate_maze(self, _event: tk.Event) -> None:
        self.on_generate_maze()

    # What it does : Keyboard shortcut handler for Generate Weighted Scenario.
    # Inputs       : _event - the key event.
    # Returns      : Nothing.
    # Steps        : 1) Call on_generate_weighted_scenario.
    def _on_key_weighted_scenario(self, _event: tk.Event) -> None:
        self.on_generate_weighted_scenario()

    # What it does : Keyboard shortcut handler for Run Search.
    # Inputs       : _event - the key event.
    # Returns      : Nothing.
    # Steps        : 1) Call on_run_search.
    def _on_key_run_search(self, _event: tk.Event) -> None:
        self.on_run_search()

    # What it does : Keyboard shortcut handler for Clear Search.
    # Inputs       : _event - the key event.
    # Returns      : Nothing.
    # Steps        : 1) Call on_clear_search.
    def _on_key_clear_search(self, _event: tk.Event) -> None:
        self.on_clear_search()

    # What it does : Converts canvas pixel coordinates to a grid cell position.
    # Inputs       : x and y pixel coordinates.
    # Returns      : (row, col), or None when the pixel is outside the grid.
    # Steps        : 1) Subtract the grid offset and divide by the cell size.
    #                2) Round down to whole cells. 3) Return None if out of bounds.
    def _pixel_to_cell(self, x: float, y: float) -> Optional[Tuple[int, int]]:
        if self._cell_size <= 0:
            return None
        col = int(math.floor((x - self._offset_x) / self._cell_size))
        row = int(math.floor((y - self._offset_y) / self._cell_size))
        if self.model.in_bounds(row, col):
            return (row, col)
        return None

    # What it does : Applies the active brush / mode to the clicked or dragged cell.
    # Inputs       : event - the Tk mouse event holding the pixel position.
    # Returns      : Nothing.
    # Steps        : 1) Convert the pixel to a cell. 2) Depending on the mode,
    #                draw a wall, paint a terrain, or move the Start / Goal.
    #                3) If the grid really changed, throw away old search marks
    #                (they are now out of date) and redraw the touched cells.
    def _on_left_press(self, event: tk.Event) -> None:
        coords = self._pixel_to_cell(event.x, event.y)
        if coords is None:
            return
        r, c = coords
        self._set_hover(coords)

        previous_position: Optional[Tuple[int, int]] = None
        changed = False

        if self.active_mode == MODE_WALL:
            changed = self.model.set_wall(r, c, True)
        elif self.active_mode in MODE_TO_TERRAIN:
            changed = self.model.set_terrain_at(r, c, MODE_TO_TERRAIN[self.active_mode])
        elif self.active_mode == MODE_START:
            previous_position = self.model.start_pos
            changed = self.model.set_start(r, c)
        elif self.active_mode == MODE_GOAL:
            previous_position = self.model.goal_pos
            changed = self.model.set_goal(r, c)

        if changed:
            self._discard_stale_search()
            self._redraw_cell(r, c)
            if previous_position is not None:
                self._redraw_cell(previous_position[0], previous_position[1])
            self._position_endpoint_badges()
            self._update_status_labels()

        self._update_footer_cursor(coords)

    # What it does : Erases the clicked or dragged cell back to a plain Clear Road.
    # Inputs       : event - the Tk mouse event holding the pixel position.
    # Returns      : Nothing.
    # Steps        : 1) Convert the pixel to a cell. 2) Erase it in the model.
    #                3) If it changed, discard stale search marks and redraw it.
    def _on_right_press(self, event: tk.Event) -> None:
        coords = self._pixel_to_cell(event.x, event.y)
        if coords is None:
            return
        r, c = coords
        self._set_hover(coords)

        if self.model.erase_cell(r, c):
            self._discard_stale_search()
            self._redraw_cell(r, c)
            self._update_status_labels()
        self._update_footer_cursor(coords)

    # What it does : Tracks the mouse so the hovered cell is highlighted.
    # Inputs       : event - the Tk motion event.
    # Returns      : Nothing.
    # Steps        : 1) Convert the pixel to a cell. 2) Update the hover cell.
    #                3) Update the footer text.
    def _on_mouse_move(self, event: tk.Event) -> None:
        coords = self._pixel_to_cell(event.x, event.y)
        self._set_hover(coords)
        self._update_footer_cursor(coords)

    # What it does : Clears the hover highlight when the mouse leaves the canvas.
    # Inputs       : _event - the Tk leave event (not used).
    # Returns      : Nothing.
    # Steps        : 1) Set hover to None. 2) Update the footer text.
    def _on_mouse_leave(self, _event: tk.Event) -> None:
        self._set_hover(None)
        self._update_footer_cursor(None)

    # What it does : Moves the hover highlight from the old cell to the new one.
    # Inputs       : new_coords - (row, col) or None.
    # Returns      : Nothing.
    # Steps        : 1) Do nothing if unchanged. 2) Remember the new hover.
    #                3) Redraw the old and the new hovered cells.
    def _set_hover(self, new_coords: Optional[Tuple[int, int]]) -> None:
        if new_coords == self._hover_coords:
            return
        old_coords = self._hover_coords
        self._hover_coords = new_coords
        if old_coords is not None:
            self._redraw_cell(*old_coords)
        if new_coords is not None:
            self._redraw_cell(*new_coords)

    # ------------------------------------------------------------------
    # Sidebar Actions & Search Animation
    # ------------------------------------------------------------------

    # What it does : Switches the active interaction mode / terrain brush.
    # Inputs       : mode - one of the MODE_* constants.
    # Returns      : Nothing.
    # Steps        : 1) Ignore unknown modes. 2) Save the mode. 3) Update the
    #                button highlight and the footer label.
    def set_mode(self, mode: str) -> None:
        if mode not in MODE_LABELS:
            return
        self.active_mode = mode
        self._update_mode_buttons()
        self.var_footer_mode.set(f"Active Mode: {MODE_LABELS[mode]}")

    # What it does : Turns the Heuristic dropdown on only when A* is selected.
    # Inputs       : None.
    # Returns      : Nothing.
    # Steps        : 1) Read the chosen algorithm. 2) Enable the heuristic
    #                dropdown for A*, otherwise disable it.
    def _update_heuristic_state(self) -> None:
        if self.heuristic_combo is None:
            return
        if self.var_algorithm.get() == ALGORITHM_ASTAR:
            self.heuristic_combo.configure(state="readonly")
        else:
            self.heuristic_combo.configure(state="disabled")

    # What it does : Reacts to a dropdown choice and gives keyboard focus back to the canvas.
    # Inputs       : _event - the Tk combobox event (not used).
    # Returns      : Nothing.
    # Steps        : 1) Update the heuristic dropdown state. 2) Move focus to the
    #                canvas so keyboard shortcuts keep working.
    def _on_algorithm_changed(self, _event: tk.Event) -> None:
        self._update_heuristic_state()
        self.canvas.focus_set()

    # What it does : Updates the speed label when the slider moves.
    # Inputs       : _value - the slider value as text (not used, we read var_speed).
    # Returns      : Nothing.
    # Steps        : 1) Read the slider number. 2) Show its name (Instant ... Very Slow).
    def _on_speed_changed(self, _value: str) -> None:
        speed_level = self.var_speed.get()
        self.var_speed_label.set(f"Speed: {SPEED_NAMES[speed_level]}")

    # What it does : Runs the chosen search and starts its animation.
    # Inputs       : None (reads dropdowns, checkbox and slider).
    # Returns      : Nothing.
    # Steps        : 1) Cancel any running animation and clear old search marks.
    #                2) Read the algorithm, heuristic and diagonal choices.
    #                3) Run the SearchEngine (this is quick, only drawing is slow).
    #                4) Show "Searching..." in the metrics panel and start animating.
    def on_run_search(self) -> None:
        self._clear_search_display()
        self._redraw_all_cells()

        algorithm = self.var_algorithm.get()
        heuristic_name = self.var_heuristic.get()
        allow_diagonal = self.var_allow_diagonal.get()

        result = self.search_engine.run(
            algorithm,
            heuristic_name=heuristic_name,
            allow_diagonal=allow_diagonal,
            max_depth=DEFAULT_IDS_MAX_DEPTH,
        )

        self._search_marks_visible = True
        self._show_running_metrics(algorithm, heuristic_name, allow_diagonal)
        self._start_animation(result)

    # What it does : Removes the search drawing but keeps walls, terrain, Start and Goal.
    # Inputs       : None.
    # Returns      : Nothing.
    # Steps        : 1) Cancel any animation. 2) Clear marks, reset the metrics
    #                panel. 3) Redraw all cells.
    def on_clear_search(self) -> None:
        self._clear_search_display()
        self._redraw_all_cells()

    # What it does : Generates a maze, replacing walls and terrain.
    # Inputs       : None.
    # Returns      : Nothing.
    # Steps        : 1) Cancel any animation and clear search marks.
    #                2) Ask the maze generator to carve a maze. 3) Refresh the UI.
    def on_generate_maze(self) -> None:
        self._clear_search_display()
        self.maze_generator.generate_recursive_backtracking(self.model)
        self._refresh_all()

    # What it does : Scatters rubble / flood terrain (and a flood barrier) for quick tests.
    # Inputs       : None.
    # Returns      : Nothing.
    # Steps        : 1) Cancel any animation and clear search marks.
    #                2) Ask the scenario generator to paint terrain. 3) Refresh the UI.
    def on_generate_weighted_scenario(self) -> None:
        self._clear_search_display()
        self.scenario_generator.generate(self.model)
        self._refresh_all()

    # What it does : Removes all walls but keeps terrain, Start and Goal.
    # Inputs       : None.
    # Returns      : Nothing.
    # Steps        : 1) Cancel any animation and clear search marks.
    #                2) Clear walls in the model. 3) Refresh the UI.
    def on_clear_walls(self) -> None:
        self._clear_search_display()
        self.model.clear_walls()
        self._refresh_all()

    # What it does : Resets everything: walls, terrain, search and endpoints.
    # Inputs       : None.
    # Returns      : Nothing.
    # Steps        : 1) Cancel any animation and clear search marks.
    #                2) Fully reset the model. 3) Go back to wall mode and refresh.
    def on_full_reset(self) -> None:
        self._clear_search_display()
        self.model.full_reset()
        self.set_mode(MODE_WALL)
        self._refresh_all()

    # What it does : Stops the window safely, cancelling any pending animation tick.
    # Inputs       : None.
    # Returns      : Nothing.
    # Steps        : 1) Cancel the animation. 2) Destroy the window.
    def _on_close(self) -> None:
        self._cancel_animation()
        self.root.destroy()

    # What it does : Stops a running animation so no more ticks happen.
    # Inputs       : None.
    # Returns      : Nothing.
    # Steps        : 1) If a tick is scheduled, cancel it with canvas.after_cancel
    #                (the same widget that scheduled it with canvas.after).
    #                2) Forget the result that was being animated.
    def _cancel_animation(self) -> None:
        if self._animation_job is not None:
            self.canvas.after_cancel(self._animation_job)
            self._animation_job = None
        self._animation_result = None

    # What it does : Cancels animation, wipes search marks from the model and
    #                resets the metrics panel (it does not redraw the canvas).
    # Inputs       : None.
    # Returns      : Nothing.
    # Steps        : 1) Cancel the animation. 2) Reset search state on all cells.
    #                3) Reset the metrics panel. 4) Remember no search is shown.
    def _clear_search_display(self) -> None:
        self._cancel_animation()
        self.model.reset_search_state()
        self._reset_metrics_panel()
        self._search_marks_visible = False

    # What it does : Throws away a search drawing that no longer matches the grid
    #                (called after the user edits the grid).
    # Inputs       : None.
    # Returns      : Nothing.
    # Steps        : 1) Do nothing if no search is shown. 2) Otherwise clear the
    #                search display and redraw every cell.
    def _discard_stale_search(self) -> None:
        if not self._search_marks_visible:
            return
        self._clear_search_display()
        self._redraw_all_cells()

    # What it does : Starts animating a search result on the canvas.
    # Inputs       : result - the SearchResult to display.
    # Returns      : Nothing.
    # Steps        : 1) Remember the result and reset the animation counters.
    #                2) If speed is Instant, draw everything at once.
    #                3) Otherwise schedule the first animation tick with canvas.after.
    def _start_animation(self, result: SearchResult) -> None:
        self._animation_result = result
        self._animation_visited_index = 0
        self._animation_path_index = 0

        delay_ms, _cells_per_tick = SPEED_SETTINGS[self.var_speed.get()]
        if delay_ms == 0:
            self._draw_result_instantly(result)
            return
        self._animation_job = self.canvas.after(delay_ms, self._animation_tick)

    # What it does : One animation step: reveals a few explored cells, then the path.
    # Inputs       : None (reads the animation counters and the speed slider).
    # Returns      : Nothing.
    # Steps        : 1) Read the delay and batch size from the speed slider.
    #                2) While explored cells remain, reveal a batch of them and
    #                update the live Nodes Explored number. 3) Afterwards reveal
    #                one path cell per tick. 4) When all is shown, finish.
    #                5) Otherwise schedule the next tick with canvas.after.
    def _animation_tick(self) -> None:
        self._animation_job = None
        result = self._animation_result
        if result is None:
            return

        delay_ms, cells_per_tick = SPEED_SETTINGS[self.var_speed.get()]
        if delay_ms == 0:
            self._draw_result_instantly(result)
            return

        if self._animation_visited_index < len(result.visited_order):
            revealed_count = 0
            while (
                revealed_count < cells_per_tick
                and self._animation_visited_index < len(result.visited_order)
            ):
                self._reveal_visited_step(result, self._animation_visited_index)
                self._animation_visited_index += 1
                revealed_count += 1
            self.var_metric_nodes.set(str(self._animation_visited_index))
        elif self._animation_path_index < len(result.path):
            path_row, path_col = result.path[self._animation_path_index]
            self.model.grid[path_row][path_col].is_path = True
            self._redraw_cell(path_row, path_col)
            self._animation_path_index += 1
        else:
            self._finish_animation(result)
            return

        self._animation_job = self.canvas.after(delay_ms, self._animation_tick)

    # What it does : Marks one explored cell and the frontier cells it created.
    # Inputs       : result - the SearchResult, and step_index - which explored step.
    # Returns      : Nothing.
    # Steps        : 1) Mark the explored cell visited (and no longer frontier).
    #                2) Mark every cell added to the frontier at this step.
    #                3) Redraw those cells.
    def _reveal_visited_step(self, result: SearchResult, step_index: int) -> None:
        visited_row, visited_col = result.visited_order[step_index]
        visited_cell = self.model.grid[visited_row][visited_col]
        visited_cell.is_frontier = False
        visited_cell.is_visited = True
        self._redraw_cell(visited_row, visited_col)

        for frontier_row, frontier_col in result.frontier_added_per_step[step_index]:
            frontier_cell = self.model.grid[frontier_row][frontier_col]
            if not frontier_cell.is_visited:
                frontier_cell.is_frontier = True
                self._redraw_cell(frontier_row, frontier_col)

    # What it does : Draws the whole search result at once (Instant speed).
    # Inputs       : result - the SearchResult to display.
    # Returns      : Nothing.
    # Steps        : 1) Reveal every explored step in the model without redrawing.
    #                2) Mark every path cell. 3) Redraw the whole grid once.
    #                4) Finish and show the final metrics.
    def _draw_result_instantly(self, result: SearchResult) -> None:
        for step_index in range(len(result.visited_order)):
            visited_row, visited_col = result.visited_order[step_index]
            visited_cell = self.model.grid[visited_row][visited_col]
            visited_cell.is_frontier = False
            visited_cell.is_visited = True
            for frontier_row, frontier_col in result.frontier_added_per_step[step_index]:
                frontier_cell = self.model.grid[frontier_row][frontier_col]
                if not frontier_cell.is_visited:
                    frontier_cell.is_frontier = True

        for path_row, path_col in result.path:
            self.model.grid[path_row][path_col].is_path = True

        self._redraw_all_cells()
        self._finish_animation(result)

    # What it does : Ends the animation and shows the final metrics.
    # Inputs       : result - the finished SearchResult.
    # Returns      : Nothing.
    # Steps        : 1) Forget the animation state. 2) Fill the metrics panel.
    def _finish_animation(self, result: SearchResult) -> None:
        self._animation_job = None
        self._animation_result = None
        self._show_final_metrics(result)

    # ------------------------------------------------------------------
    # Live Metrics Panel
    # ------------------------------------------------------------------

    # What it does : Builds a readable name such as "A* (Manhattan, 8-way)".
    # Inputs       : algorithm, heuristic_name and allow_diagonal.
    # Returns      : The text to show as the Active Algorithm.
    # Steps        : 1) Start with the algorithm name. 2) Add the heuristic for
    #                A*. 3) Add "8-way" or "4-way" movement.
    def _describe_algorithm(
        self, algorithm: str, heuristic_name: str, allow_diagonal: bool
    ) -> str:
        movement_text = "8-way" if allow_diagonal else "4-way"
        if algorithm == ALGORITHM_ASTAR:
            return f"{algorithm} ({heuristic_name}, {movement_text})"
        return f"{algorithm} ({movement_text})"

    # What it does : Formats a cost number: whole numbers without decimals.
    # Inputs       : cost - a float.
    # Returns      : A string such as "24" or "26.97".
    # Steps        : 1) If the cost is a whole number, show it as an integer.
    #                2) Otherwise show two decimals.
    def _format_cost(self, cost: float) -> str:
        if abs(cost - round(cost)) < 0.000001:
            return str(int(round(cost)))
        return f"{cost:.2f}"

    # What it does : Sets the status text and its color in the metrics panel.
    # Inputs       : status_text and color.
    # Returns      : Nothing.
    # Steps        : 1) Set the text variable. 2) Recolor the status label.
    def _set_status_text(self, status_text: str, color: str) -> None:
        self.var_metric_status.set(status_text)
        if self.metric_status_label is not None:
            self.metric_status_label.configure(fg=color)

    # What it does : Puts the metrics panel into its empty "Idle" state.
    # Inputs       : None.
    # Returns      : Nothing.
    # Steps        : 1) Set every metric to "--" and the status to Idle.
    #                2) Clear the short status message.
    def _reset_metrics_panel(self) -> None:
        self.var_metric_algorithm.set("--")
        self._set_status_text("Idle", MidnightTheme.TEXT_MUTED)
        self.var_metric_nodes.set("--")
        self.var_metric_cost.set("--")
        self.var_metric_length.set("--")
        self.var_metric_time.set("--")
        self.var_metric_frontier.set("--")
        self.var_status_message.set("Pick an algorithm and press Run Search.")

    # What it does : Shows a "Searching..." state while the animation runs.
    # Inputs       : algorithm, heuristic_name and allow_diagonal.
    # Returns      : Nothing.
    # Steps        : 1) Show the active algorithm name. 2) Show Searching status.
    #                3) Start the live Nodes Explored counter at 0.
    def _show_running_metrics(
        self, algorithm: str, heuristic_name: str, allow_diagonal: bool
    ) -> None:
        self.var_metric_algorithm.set(
            self._describe_algorithm(algorithm, heuristic_name, allow_diagonal)
        )
        self._set_status_text("Searching...", MidnightTheme.ACCENT_CYAN)
        self.var_metric_nodes.set("0")
        self.var_metric_cost.set("--")
        self.var_metric_length.set("--")
        self.var_metric_time.set("--")
        self.var_metric_frontier.set("--")
        self.var_status_message.set("Animating the search...")

    # What it does : Fills the metrics panel with the final numbers of a search.
    # Inputs       : result - the finished SearchResult.
    # Returns      : Nothing.
    # Steps        : 1) Pick a status color (green found, red no path, amber cutoff).
    #                2) Show nodes explored, time and peak frontier.
    #                3) Show path cost and length only when a path was found.
    #                4) Show the short status message.
    def _show_final_metrics(self, result: SearchResult) -> None:
        if result.status == STATUS_FOUND:
            status_color = MidnightTheme.STATUS_GOOD
        elif result.status == STATUS_CUTOFF:
            status_color = MidnightTheme.STATUS_WARN
        else:
            status_color = MidnightTheme.STATUS_BAD
        self._set_status_text(result.status, status_color)

        self.var_metric_nodes.set(str(result.nodes_explored))
        self.var_metric_time.set(f"{result.runtime_ms:.3f} ms")
        self.var_metric_frontier.set(str(result.peak_frontier_size))

        if result.found:
            self.var_metric_cost.set(self._format_cost(result.total_cost))
            self.var_metric_length.set(str(result.path_length))
        else:
            self.var_metric_cost.set("--")
            self.var_metric_length.set("--")
        self.var_status_message.set(result.status_message)

    # What it does : Highlights the active mode button and dims the others.
    # Inputs       : None.
    # Returns      : Nothing.
    # Steps        : 1) Define an active color per mode. 2) For each button use
    #                its active color if it is the current mode, else the dim color.
    def _update_mode_buttons(self) -> None:
        active_colors = {
            MODE_WALL: MidnightTheme.ACCENT_PRIMARY,
            MODE_START: MidnightTheme.CELL_START,
            MODE_GOAL: MidnightTheme.CELL_GOAL,
            MODE_ROAD: MidnightTheme.BORDER_STRONG,
            MODE_RUBBLE: MidnightTheme.CELL_RUBBLE,
            MODE_FLOOD: MidnightTheme.CELL_FLOOD,
        }
        for mode_key, btn in self._mode_buttons.items():
            if mode_key == self.active_mode:
                bg = active_colors[mode_key]
                fg = MidnightTheme.TEXT_PRIMARY
                btn.configure(bg=bg, fg=fg, activebackground=bg, activeforeground=fg)
            else:
                btn.configure(
                    bg=MidnightTheme.BG_CARD_INNER,
                    fg=MidnightTheme.TEXT_SECONDARY,
                    activebackground=MidnightTheme.BTN_SECONDARY_HOVER,
                    activeforeground=MidnightTheme.TEXT_PRIMARY,
                )

    # What it does : Refreshes the legend numbers (positions and cell counts).
    # Inputs       : None.
    # Returns      : Nothing.
    # Steps        : 1) Read Start/Goal positions. 2) Count walls and each terrain.
    #                3) Format and store them in the legend variables.
    def _update_status_labels(self) -> None:
        sr, sc = self.model.start_pos
        gr, gc = self.model.goal_pos
        walls = self.model.count_walls()
        total = self.model.rows * self.model.cols
        density_pct = (walls / total) * 100.0

        self.var_start_pos.set(f"({sr}, {sc})")
        self.var_goal_pos.set(f"({gr}, {gc})")
        self.var_wall_stats.set(f"{walls} ({density_pct:.1f}%)")
        self.var_road_stats.set(f"{self.model.count_terrain(TERRAIN_ROAD)} cells")
        self.var_rubble_stats.set(f"{self.model.count_terrain(TERRAIN_RUBBLE)} cells")
        self.var_flood_stats.set(f"{self.model.count_terrain(TERRAIN_FLOOD)} cells")

    # What it does : Updates the footer with the cell under the mouse.
    # Inputs       : coords - (row, col) or None when the mouse is outside the grid.
    # Returns      : Nothing.
    # Steps        : 1) If no cell, show "Outside Grid". 2) Otherwise describe the
    #                cell (Start, Goal, Wall, or terrain with its cost).
    #                3) Put the text in the footer variable.
    def _update_footer_cursor(self, coords: Optional[Tuple[int, int]]) -> None:
        if coords is None:
            self.var_footer_cursor.set(
                "Cursor: Row --, Col --  |  Cell: Outside Grid"
            )
            return

        r, c = coords
        cell = self.model.get_cell(r, c)
        if cell is None:
            return

        if cell.is_start:
            cell_desc = "Start (Ambulance / Rescue)"
        elif cell.is_goal:
            cell_desc = "Goal (Hospital)"
        elif cell.is_wall:
            cell_desc = "Fire / Collapsed Wall (Blocked)"
        else:
            cell_desc = f"{TERRAIN_LABELS[cell.terrain]} (Cost: {cell.cost})"

        self.var_footer_cursor.set(f"Cursor: Row {r:02d}, Col {c:02d}  |  Cell: {cell_desc}")


# ==============================================================================
# 6. ENTRY POINT
# ==============================================================================


# What it does : Makes text and the canvas sharper on high-DPI Windows screens.
# Inputs       : None.
# Returns      : Nothing.
# Steps        : 1) Ask Windows for DPI awareness. 2) Ignore the error if this
#                is not Windows or the call is not available.
def _enable_windows_dpi_awareness() -> None:
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except Exception:
        pass


# What it does : Starts the AegisRoute AI Phase 2 application.
# Inputs       : None.
# Returns      : Nothing (runs until the window is closed).
# Steps        : 1) Enable DPI awareness. 2) Create the Tk root window.
#                3) Create the application. 4) Start the Tk main loop.
def main() -> None:
    _enable_windows_dpi_awareness()
    root = tk.Tk()
    AegisRouteApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
