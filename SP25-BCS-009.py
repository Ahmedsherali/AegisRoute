"""
================================================================================
Project Title : AegisRoute AI — Intelligent Disaster Rescue & Autonomous
                Emergency Navigation System
Course        : CSC262 Artificial Intelligence Lab (COMSATS Lahore)
Group Leader  : [Leader Name] | SP25-BCS-009
Member 2      : [Member 2 Name | Reg No]
Member 3      : [Member 3 Name | Reg No]
Phase         : Phase 4 — Multi-Victim Optimization (Genetic Algorithm & Hill
                Climbing), 5 Built-in Test Cases & Dynamic Live Obstacle
                Re-routing (builds on Phases 1, 2 & 3)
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
MODE_MEDKIT: str = "MEDKIT"
MODE_VICTIM: str = "VICTIM"
MODE_ROAD: str = "ROAD"
MODE_RUBBLE: str = "RUBBLE"
MODE_FLOOD: str = "FLOOD"

MAX_VICTIMS: int = 6

MODE_LABELS: Dict[str, str] = {
    MODE_WALL: "Fire / Collapsed Wall (Blocked)",
    MODE_START: "Move Start (Rescue)",
    MODE_GOAL: "Move Goal (Hospital)",
    MODE_MEDKIT: "Place / Toggle Medkit Depot",
    MODE_VICTIM: "Place / Toggle Victim (Max 6)",
    MODE_ROAD: "Paint Clear Road (Cost 1)",
    MODE_RUBBLE: "Paint Rubble / Traffic (Cost 4)",
    MODE_FLOOD: "Paint Flooded Street (Cost 8)",
}

MODE_BUTTON_TEXT: Dict[str, str] = {
    MODE_WALL: "Fire / Wall  [1]",
    MODE_START: "Move Start  [2]",
    MODE_GOAL: "Move Goal  [3]",
    MODE_MEDKIT: "Medkit Depot [7]",
    MODE_VICTIM: "Victim (V)   [8]",
    MODE_ROAD: "Clear Road  [4]",
    MODE_RUBBLE: "Rubble (4)  [5]",
    MODE_FLOOD: "Flood (8)   [6]",
}

MODE_ORDER: List[str] = [
    MODE_WALL,
    MODE_START,
    MODE_GOAL,
    MODE_ROAD,
    MODE_RUBBLE,
    MODE_FLOOD,
    MODE_MEDKIT,
    MODE_VICTIM,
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
    "7": MODE_MEDKIT,
    "8": MODE_VICTIM,
}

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
    CELL_MEDKIT = "#d946ef"
    CELL_MEDKIT_OUTLINE = "#f0abfc"
    CELL_VICTIM = "#ec4899"
    CELL_VICTIM_OUTLINE = "#fbcfe8"
    CELL_AGENT = "#38bdf8"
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
    #                4) Make Start, Goal, Medkit and Victims open and connect them.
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

        medkit_cell = grid_model.medkit_cell
        if medkit_cell is not None:
            medkit_cell.is_wall = False
            self._ensure_connected_to_maze(grid_model, medkit_cell)

        for victim_cell in grid_model.victim_cells:
            victim_cell.is_wall = False
            self._ensure_connected_to_maze(grid_model, victim_cell)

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

    # What it does : Paints one rectangle of terrain, skipping walls and key markers.
    # Inputs       : grid_model, top-left row/col, height, width and terrain name.
    # Returns      : Nothing (terrain is changed in place).
    # Steps        : 1) Loop over every cell in the rectangle. 2) Skip cells that
    #                are outside the grid, walls, Start, Goal, Medkit or Victims.
    #                3) Set terrain.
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
                if (
                    cell is None
                    or cell.is_wall
                    or cell.is_start
                    or cell.is_goal
                    or cell.is_medkit
                    or cell.is_victim
                ):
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
    # Steps        : 1) Measure the row gap and column gap to the target.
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
        goal_pos: Optional[Tuple[int, int]] = None,
    ) -> float:
        target = goal_pos if goal_pos is not None else self.grid_model.goal_pos
        goal_row, goal_col = target
        row_gap = abs(position[0] - goal_row)
        col_gap = abs(position[1] - goal_col)

        if heuristic_name == HEURISTIC_EUCLIDEAN:
            return math.sqrt(row_gap * row_gap + col_gap * col_gap) * MIN_TERRAIN_COST

        manhattan_distance = (row_gap + col_gap) * MIN_TERRAIN_COST
        if allow_diagonal:
            return manhattan_distance * (DIAGONAL_COST_FACTOR / 2.0)
        return float(manhattan_distance)

    # What it does : Checks whether a cell has a wall / fire cell right next to it.
    # Inputs       : row and col of the cell to test.
    # Returns      : True if any cardinal neighbor (N, S, E, W) is a wall.
    # Steps        : 1) Check all 4 cardinal neighbors. 2) Return True if any
    #                neighbor is inside the grid and is a wall.
    def _is_adjacent_to_wall(self, row: int, col: int) -> bool:
        for row_step, col_step in CARDINAL_DIRECTIONS:
            nbr_row = row + row_step
            nbr_col = col + col_step
            if self.grid_model.in_bounds(nbr_row, nbr_col):
                if self.grid_model.grid[nbr_row][nbr_col].is_wall:
                    return True
        return False

    # What it does : Checks whether a cell is inside the grid and not a wall.
    # Inputs       : row and col.
    # Returns      : True if passable (ignores the safe buffer rule).
    # Steps        : 1) Look up the cell. 2) Return False if outside or a wall.
    def _is_unblocked_cell(self, row: int, col: int) -> bool:
        cell = self.grid_model.get_cell(row, col)
        if cell is None:
            return False
        return not cell.is_wall

    # What it does : Checks whether a grid position can be entered during search.
    # Inputs       : row, col, safe_buffer flag, and allowed_positions (endpoints
    #                that may be visited even if next to a wall).
    # Returns      : True if open and allowed by the hazard buffer rule.
    # Steps        : 1) Reject outside or wall cells. 2) If safe_buffer is True
    #                and the cell is not an endpoint, reject cells next to a wall.
    def _is_open(
        self,
        row: int,
        col: int,
        safe_buffer: bool = False,
        allowed_positions: Tuple[Tuple[int, int], ...] = (),
    ) -> bool:
        if not self._is_unblocked_cell(row, col):
            return False
        if safe_buffer and (row, col) not in allowed_positions:
            if self._is_adjacent_to_wall(row, col):
                return False
        return True

    # What it does : Lists every legal move from a position with its step cost.
    # Inputs       : position (row, col), allow_diagonal, safe_buffer flag and
    #                allowed_positions (endpoints exempt from the buffer check).
    # Returns      : A list of (next_position, step_cost) pairs.
    # Steps        : 1) Try the 4 cardinal moves; the step cost is the terrain
    #                cost of the cell we enter. 2) If diagonals are allowed, try
    #                the 4 diagonal moves; they cost terrain cost times sqrt(2),
    #                and are refused when either side cell is a wall (no corner cutting).
    def _get_moves(
        self,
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
            if self._is_open(new_row, new_col, safe_buffer, allowed_positions):
                step_cost = float(self.grid_model.grid[new_row][new_col].cost)
                moves.append(((new_row, new_col), step_cost))

        if allow_diagonal:
            for row_step, col_step in DIAGONAL_DIRECTIONS:
                new_row = row + row_step
                new_col = col + col_step
                target_open = self._is_open(new_row, new_col, safe_buffer, allowed_positions)
                side_one_open = self._is_unblocked_cell(row + row_step, col)
                side_two_open = self._is_unblocked_cell(row, col + col_step)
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
    # Inputs       : start_position, goal_position, allow_diagonal and safe_buffer.
    # Returns      : A SearchResult.
    # Steps        : 1) Put the start in a queue. 2) Take the oldest node, record
    #                it as explored, stop if it is the goal. 3) Add every unseen
    #                neighbor to the back of the queue. 4) Track the biggest queue
    #                size. 5) If the queue empties, there is no path.
    def _search_bfs(
        self,
        start_position: Tuple[int, int],
        goal_position: Tuple[int, int],
        allow_diagonal: bool,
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
                return self._build_result(
                    ALGORITHM_BFS, node, visited_order, frontier_added,
                    len(visited_order), peak_frontier_size,
                )

            for next_position, step_cost in self._get_moves(
                node.position, allow_diagonal, safe_buffer, allowed_positions
            ):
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
    # Inputs       : start_position, goal_position, allow_diagonal and safe_buffer.
    # Returns      : A SearchResult.
    # Steps        : 1) Put the start on a stack. 2) Pop the newest node and skip
    #                it if already explored. 3) Record it, stop if it is the goal.
    #                4) Push all unexplored neighbors on top of the stack.
    #                5) Track the biggest stack size. 6) Empty stack means no path.
    def _search_dfs(
        self,
        start_position: Tuple[int, int],
        goal_position: Tuple[int, int],
        allow_diagonal: bool,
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
                return self._build_result(
                    ALGORITHM_DFS, node, visited_order, frontier_added,
                    len(visited_order), peak_frontier_size,
                )

            moves = self._get_moves(
                node.position, allow_diagonal, safe_buffer, allowed_positions
            )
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
    # Inputs       : start_position, goal_position, allow_diagonal, max_depth
    #                (safeguard that stops the loop) and safe_buffer.
    # Returns      : A SearchResult. nodes_explored counts expansions over ALL
    #                passes; visited_order holds only the last pass (what is animated).
    # Steps        : 1) Start with depth limit 0. 2) Run one depth-limited pass.
    #                3) If it found the goal, return it. 4) If the pass was never
    #                cut off by the limit, nothing deeper exists, so report No Path.
    #                5) Otherwise raise the limit by 1 and repeat. 6) If the
    #                limit passes max_depth, report a Depth Cutoff failure.
    def _search_ids(
        self,
        start_position: Tuple[int, int],
        goal_position: Tuple[int, int],
        allow_diagonal: bool,
        max_depth: int,
        safe_buffer: bool = False,
    ) -> SearchResult:
        total_expanded = 0
        peak_frontier_size = 1
        depth_limit = 0
        last_outcome = DepthLimitedOutcome()

        while depth_limit <= max_depth:
            outcome = self._depth_limited_search(
                start_position, goal_position, depth_limit, allow_diagonal, safe_buffer
            )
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
    # Inputs       : start_position, goal_position, depth_limit (deepest step
    #                count allowed), allow_diagonal and safe_buffer.
    # Returns      : A DepthLimitedOutcome (goal node or None, order explored,
    #                counts, and whether the limit cut off any unexplored cell).
    # Steps        : 1) Use an explicit stack. 2) A cell is expanded again only
    #                when reached at a shallower depth than before (this keeps the
    #                pass fast on grids). 3) Nodes at the limit are not expanded.
    #                4) After the pass, look for limit-depth cells that still have
    #                unseen neighbors; if any exist the limit really cut something off.
    def _depth_limited_search(
        self,
        start_position: Tuple[int, int],
        goal_position: Tuple[int, int],
        depth_limit: int,
        allow_diagonal: bool,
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

            moves = self._get_moves(
                node.position, allow_diagonal, safe_buffer, allowed_positions
            )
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
                for next_position, step_cost in self._get_moves(
                    position, allow_diagonal, safe_buffer, allowed_positions
                ):
                    if next_position not in shallowest_depth:
                        outcome.cutoff_occurred = True
                        return outcome
        return outcome

    # What it does : Uniform Cost Search. Always expands the cheapest node so far
    #                (smallest g), so it returns the minimum-cost route.
    # Inputs       : start_position, goal_position, allow_diagonal and safe_buffer.
    # Returns      : A SearchResult.
    # Steps        : 1) Put the start in a min-heap ordered by g. 2) Pop the
    #                cheapest node; skip it if a cheaper copy was already expanded.
    #                3) Record it, stop if it is the goal. 4) For each neighbor
    #                compute new g = g + step cost, and push it if it is cheaper
    #                than any known g. 5) Track the biggest heap size.
    def _search_ucs(
        self,
        start_position: Tuple[int, int],
        goal_position: Tuple[int, int],
        allow_diagonal: bool,
        safe_buffer: bool = False,
    ) -> SearchResult:
        allowed_positions = (start_position, goal_position)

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

            for next_position, step_cost in self._get_moves(
                node.position, allow_diagonal, safe_buffer, allowed_positions
            ):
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
    # Inputs       : start_position, goal_position, heuristic_name, allow_diagonal
    #                and safe_buffer.
    # Returns      : A SearchResult.
    # Steps        : 1) Put the start in a min-heap ordered by f. 2) Pop the node
    #                with the lowest f; skip it if already expanded. 3) Record it,
    #                stop if it is the goal. 4) For each neighbor compute new g,
    #                and when it is cheaper than any known g, push it with
    #                f = new g + heuristic. 5) Track the biggest heap size.
    def _search_astar(
        self,
        start_position: Tuple[int, int],
        goal_position: Tuple[int, int],
        heuristic_name: str,
        allow_diagonal: bool,
        safe_buffer: bool = False,
    ) -> SearchResult:
        allowed_positions = (start_position, goal_position)

        start_h_cost = self.calculate_heuristic(
            start_position, heuristic_name, allow_diagonal, goal_pos=goal_position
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
                return self._build_result(
                    ALGORITHM_ASTAR, node, visited_order, frontier_added,
                    len(visited_order), peak_frontier_size,
                )

            for next_position, step_cost in self._get_moves(
                node.position, allow_diagonal, safe_buffer, allowed_positions
            ):
                new_g_cost = node.g_cost + step_cost
                known_g_cost = best_g_cost.get(next_position)
                if known_g_cost is None or new_g_cost < known_g_cost:
                    best_g_cost[next_position] = new_g_cost
                    h_cost = self.calculate_heuristic(
                        next_position, heuristic_name, allow_diagonal, goal_pos=goal_position
                    )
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
# 5. OPTIMIZATION LAYER (Multi-Victim Genetic Algorithm & Hill Climbing)
# ==============================================================================


@dataclass
class OptimizationResult:
    """Stores the best victim visit sequence and cost/runtime comparison."""

    optimizer_name: str
    best_order: List[Tuple[int, int]] = field(default_factory=list)
    best_cost: float = 0.0
    feasible: bool = True
    runtime_ms: float = 0.0
    generations_or_steps: int = 0
    initial_cost: float = 0.0
    comparison_summary: str = ""


# What it does : Computes pairwise A* path costs between anchor_start, every
#                victim and goal_pos so route evaluation runs in O(1) per leg.
# Inputs       : search_engine, anchor_start (Medkit if placed else Start),
#                victims list, goal_pos, heuristic_name, allow_diagonal, safe_buffer.
# Returns      : Dictionary mapping (point_a, point_b) -> A* total_cost (or inf).
# Steps        : 1) Collect all unique points [anchor_start] + victims + [goal_pos].
#                2) For each ordered pair (u, v) where u != v, run A* and record
#                its total_cost (or math.inf when unreachable).
def build_pairwise_astar_costs(
    search_engine: SearchEngine,
    anchor_start: Tuple[int, int],
    victims: List[Tuple[int, int]],
    goal_pos: Tuple[int, int],
    heuristic_name: str = HEURISTIC_MANHATTAN,
    allow_diagonal: bool = False,
    safe_buffer: bool = False,
) -> Dict[Tuple[Tuple[int, int], Tuple[int, int]], float]:
    points: List[Tuple[int, int]] = [anchor_start]
    for victim in victims:
        if victim not in points:
            points.append(victim)
    if goal_pos not in points:
        points.append(goal_pos)

    pair_costs: Dict[Tuple[Tuple[int, int], Tuple[int, int]], float] = {}
    for source in points:
        for target in points:
            if source == target:
                pair_costs[(source, target)] = 0.0
                continue
            res = search_engine.run(
                ALGORITHM_ASTAR,
                heuristic_name=heuristic_name,
                allow_diagonal=allow_diagonal,
                start_pos=source,
                goal_pos=target,
                safe_buffer=safe_buffer,
            )
            pair_costs[(source, target)] = res.total_cost if res.found else math.inf
    return pair_costs


# What it does : Sums pairwise A* leg costs for one candidate victim visit order.
# Inputs       : order (list of victim coordinates), anchor_start, goal_pos,
#                and precomputed pair_costs dictionary.
# Returns      : Total route cost as float, or math.inf if any leg is blocked.
# Steps        : 1) If order is empty, return cost directly from anchor_start
#                to goal_pos. 2) Sum anchor_start -> order[0], each consecutive
#                victim pair, and order[-1] -> goal_pos. 3) Return math.inf
#                immediately if any leg cost is infinite.
def evaluate_victim_route(
    order: List[Tuple[int, int]],
    anchor_start: Tuple[int, int],
    goal_pos: Tuple[int, int],
    pair_costs: Dict[Tuple[Tuple[int, int], Tuple[int, int]], float],
) -> float:
    if not order:
        return pair_costs.get((anchor_start, goal_pos), math.inf)

    total_cost = pair_costs.get((anchor_start, order[0]), math.inf)
    if math.isinf(total_cost):
        return math.inf

    for idx in range(len(order) - 1):
        leg_cost = pair_costs.get((order[idx], order[idx + 1]), math.inf)
        if math.isinf(leg_cost):
            return math.inf
        total_cost += leg_cost

    last_leg = pair_costs.get((order[-1], goal_pos), math.inf)
    if math.isinf(last_leg):
        return math.inf
    return total_cost + last_leg


# What it does : Converts a route cost into a GA fitness score (higher is better).
# Inputs       : route_cost - total cost of the candidate route.
# Returns      : 1 / route_cost for finite positive costs, 1.0 for zero, 0.0 for inf.
# Steps        : 1) Return 0.0 when unreachable (infinite cost).
#                2) Return 1.0 when cost is zero. 3) Otherwise return 1.0 / cost.
def compute_route_fitness(route_cost: float) -> float:
    if math.isinf(route_cost):
        return 0.0
    if route_cost <= 0.0:
        return 1.0
    return 1.0 / route_cost


class GeneticRouteOptimizer:
    """Optimizes multi-victim visit order using a beginner-friendly Genetic Algorithm."""

    # What it does : Configures the Genetic Algorithm parameters.
    # Inputs       : population_size, generations, mutation_rate, tournament_size, seed.
    # Returns      : Nothing.
    # Steps        : 1) Save all GA hyperparameters on the optimizer object.
    def __init__(
        self,
        population_size: int = 30,
        generations: int = 50,
        mutation_rate: float = 0.25,
        tournament_size: int = 3,
        seed: int = 42,
    ) -> None:
        self.population_size: int = population_size
        self.generations: int = generations
        self.mutation_rate: float = mutation_rate
        self.tournament_size: int = tournament_size
        self.seed: int = seed

    # What it does : Runs the Genetic Algorithm to find the cheapest victim visit order.
    # Inputs       : search_engine, anchor_start, victims list, goal_pos,
    #                heuristic_name, allow_diagonal, safe_buffer and optional pair_costs.
    # Returns      : An OptimizationResult with best_order, best_cost and runtime_ms.
    # Steps        : 1) Build pairwise A* cost lookup if not provided.
    #                2) Handle 0 or 1 victim trivially. 3) Create initial population
    #                of shuffled chromosomes. 4) Over generations: compute fitness,
    #                keep the top 2 elites, select parents via tournament, apply
    #                Order Crossover (OX) and swap mutation. 5) Return best route.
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

        initial_order = list(victims)
        initial_cost = evaluate_victim_route(initial_order, anchor_start, goal_pos, pair_costs)
        if len(victims) <= 1:
            elapsed_ms = (time.perf_counter() - started_at) * 1000.0
            return OptimizationResult(
                optimizer_name=OPTIMIZER_GA,
                best_order=initial_order,
                best_cost=initial_cost,
                feasible=not math.isinf(initial_cost),
                runtime_ms=elapsed_ms,
                generations_or_steps=0,
                initial_cost=initial_cost,
            )

        rng = random.Random(self.seed)
        population: List[List[Tuple[int, int]]] = [list(initial_order)]
        for _ in range(self.population_size - 1):
            candidate = list(initial_order)
            rng.shuffle(candidate)
            population.append(candidate)

        best_order = list(initial_order)
        best_cost = initial_cost

        for _ in range(self.generations):
            scored: List[Tuple[float, float, List[Tuple[int, int]]]] = []
            for chromosome in population:
                cost = evaluate_victim_route(chromosome, anchor_start, goal_pos, pair_costs)
                fitness = compute_route_fitness(cost)
                scored.append((cost, fitness, chromosome))
                if cost < best_cost:
                    best_cost = cost
                    best_order = list(chromosome)

            scored.sort(key=self._sort_key_cost)
            next_population: List[List[Tuple[int, int]]] = []
            elite_count = min(2, len(scored))
            for idx in range(elite_count):
                next_population.append(list(scored[idx][2]))

            while len(next_population) < self.population_size:
                parent_a = self._tournament_select(scored, rng)
                parent_b = self._tournament_select(scored, rng)
                child = self._order_crossover(parent_a, parent_b, rng)
                if rng.random() < self.mutation_rate:
                    self._swap_mutate(child, rng)
                next_population.append(child)

            population = next_population

        elapsed_ms = (time.perf_counter() - started_at) * 1000.0
        return OptimizationResult(
            optimizer_name=OPTIMIZER_GA,
            best_order=best_order,
            best_cost=best_cost,
            feasible=not math.isinf(best_cost),
            runtime_ms=elapsed_ms,
            generations_or_steps=self.generations,
            initial_cost=initial_cost,
        )

    # What it does : Returns the cost element of a scored tuple so list.sort needs no lambda.
    # Inputs       : scored_item - tuple (cost, fitness, chromosome).
    # Returns      : The numeric cost.
    # Steps        : 1) Return element 0 of the tuple.
    @staticmethod
    def _sort_key_cost(scored_item: Tuple[float, float, List[Tuple[int, int]]]) -> float:
        return scored_item[0]

    # What it does : Picks one strong parent chromosome using tournament selection.
    # Inputs       : scored population list and random.Random instance.
    # Returns      : A copy of the winning chromosome.
    # Steps        : 1) Pick tournament_size random individuals from the population.
    #                2) Return the one with the highest fitness score.
    def _tournament_select(
        self,
        scored: List[Tuple[float, float, List[Tuple[int, int]]]],
        rng: random.Random,
    ) -> List[Tuple[int, int]]:
        k = min(self.tournament_size, len(scored))
        contenders = rng.sample(scored, k)
        best = contenders[0]
        for entry in contenders[1:]:
            if entry[1] > best[1]:
                best = entry
        return list(best[2])

    # What it does : Combines two parent routes with textbook Order Crossover (OX).
    # Inputs       : parent_a, parent_b and random.Random instance.
    # Returns      : One valid child chromosome visiting every victim once.
    # Steps        : 1) Choose two cut positions start_idx <= end_idx.
    #                2) Copy parent_a[start_idx : end_idx + 1] into child.
    #                3) Fill remaining empty slots in order from parent_b,
    #                skipping victims already copied from parent_a.
    def _order_crossover(
        self,
        parent_a: List[Tuple[int, int]],
        parent_b: List[Tuple[int, int]],
        rng: random.Random,
    ) -> List[Tuple[int, int]]:
        length = len(parent_a)
        if length <= 1:
            return list(parent_a)
        idx_one = rng.randint(0, length - 1)
        idx_two = rng.randint(0, length - 1)
        start_idx = min(idx_one, idx_two)
        end_idx = max(idx_one, idx_two)

        child: List[Optional[Tuple[int, int]]] = [None] * length
        chosen = set()
        for idx in range(start_idx, end_idx + 1):
            gene = parent_a[idx]
            child[idx] = gene
            chosen.add(gene)

        b_items: List[Tuple[int, int]] = []
        for gene in parent_b:
            if gene not in chosen:
                b_items.append(gene)

        b_pos = 0
        result: List[Tuple[int, int]] = []
        for idx in range(length):
            existing = child[idx]
            if existing is not None:
                result.append(existing)
            else:
                result.append(b_items[b_pos])
                b_pos += 1
        return result

    # What it does : Mutates a chromosome in place by swapping two random victims.
    # Inputs       : chromosome list and random.Random instance.
    # Returns      : Nothing (updates chromosome in place).
    # Steps        : 1) Stop if fewer than 2 victims. 2) Pick two distinct
    #                positions and swap their values.
    @staticmethod
    def _swap_mutate(chromosome: List[Tuple[int, int]], rng: random.Random) -> None:
        if len(chromosome) < 2:
            return
        i, j = rng.sample(range(len(chromosome)), 2)
        chromosome[i], chromosome[j] = chromosome[j], chromosome[i]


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
        initial_cost = evaluate_victim_route(current_order, anchor_start, goal_pos, pair_costs)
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


# ==============================================================================
# 6. CSP CONSTRAINT VALIDATOR (Hazard Exclusion, Medkit, Victims, Battery)
# ==============================================================================


# What it does : Creates an empty default SearchResult for CSPResult fields.
# Inputs       : None.
# Returns      : A blank SearchResult marked with A*.
# Steps        : 1) Construct and return a fresh SearchResult.
def _default_search_result() -> SearchResult:
    return SearchResult(algorithm=ALGORITHM_ASTAR)


@dataclass
class CSPResult:
    """Constraint validation report covering hazard, medkit, victims and battery."""

    is_valid: bool
    violated_constraints: List[str] = field(default_factory=list)
    required_cost: float = 0.0
    battery_budget: float = math.inf
    remaining_battery: float = math.inf
    summary: str = ""
    search_result: SearchResult = field(default_factory=_default_search_result)
    leg_results: List[SearchResult] = field(default_factory=list)
    medkit_used: bool = False
    medkit_visited: bool = False
    safe_buffer_enabled: bool = False
    battery_unlimited: bool = True
    hazard_buffer_blocked: bool = False
    medkit_leg_failed: bool = False
    leg1_cost: float = 0.0
    leg2_cost: float = 0.0
    victims_count: int = 0
    victims_visited: bool = False
    victim_leg_failed: bool = False
    optimization_result: Optional[OptimizationResult] = None
    dynamic_hazard_active: bool = False
    dynamic_reroute_pos: Optional[Tuple[int, int]] = None
    dynamic_reroute_failed: bool = False


class CSPValidator:
    """Validates rescue routes against Hard Constraints (Hazard, Medkit, Victims, Battery)."""

    # What it does : Creates a CSP validator with search engine and route optimizers.
    # Inputs       : grid_model and search_engine.
    # Returns      : Nothing.
    # Steps        : 1) Save grid_model and search_engine. 2) Create GA and
    #                Hill Climbing optimizers for multi-victim missions.
    def __init__(self, grid_model: GridModel, search_engine: SearchEngine) -> None:
        self.grid_model: GridModel = grid_model
        self.search_engine: SearchEngine = search_engine
        self.ga_optimizer: GeneticRouteOptimizer = GeneticRouteOptimizer()
        self.hc_optimizer: HillClimbingOptimizer = HillClimbingOptimizer()

    # What it does : Runs the mission search (with Medkit & Victim stops) and checks all CSP constraints.
    # Inputs       : algorithm, heuristic_name, allow_diagonal, max_depth,
    #                battery_budget (number or None for unlimited), safe_buffer,
    #                optimizer_name and optional override stops for live re-routing.
    # Returns      : A CSPResult describing route validity, costs and violations.
    # Steps        : 1) Determine Start, Medkit, Victims and Goal (from grid or overrides).
    #                2) If 2+ victims exist, optimize visit order using pairwise A* costs
    #                and compare GA vs Hill Climbing. 3) Run search across all ordered
    #                legs and merge into one SearchResult. 4) Check Hazard, Medkit,
    #                Victim and Battery constraints. 5) Build summary and return CSPResult.
    def validate(
        self,
        algorithm: str,
        heuristic_name: str = HEURISTIC_MANHATTAN,
        allow_diagonal: bool = False,
        max_depth: Optional[int] = None,
        battery_budget: Optional[float] = None,
        safe_buffer: bool = False,
        optimizer_name: str = OPTIMIZER_GA,
        start_pos_override: Optional[Tuple[int, int]] = None,
        remaining_medkit: Optional[Tuple[int, int]] = None,
        remaining_victims: Optional[List[Tuple[int, int]]] = None,
        use_overrides: bool = False,
    ) -> CSPResult:
        if use_overrides:
            start_pos = (
                start_pos_override
                if start_pos_override is not None
                else self.grid_model.start_pos
            )
            medkit_pos = remaining_medkit
            victims = list(remaining_victims) if remaining_victims is not None else []
        else:
            start_pos = self.grid_model.start_pos
            medkit_pos = self.grid_model.medkit_pos
            victims = list(self.grid_model.victim_positions)

        goal_pos = self.grid_model.goal_pos
        medkit_used = medkit_pos is not None
        anchor_start = medkit_pos if medkit_pos is not None else start_pos

        optimization_result: Optional[OptimizationResult] = None
        if len(victims) >= 2:
            optimization_result = self._optimize_victims_with_comparison(
                anchor_start,
                victims,
                goal_pos,
                optimizer_name,
                heuristic_name,
                allow_diagonal,
                safe_buffer,
            )
            ordered_victims = list(optimization_result.best_order)
        else:
            ordered_victims = list(victims)

        stops, stop_labels = self._build_mission_stops(
            start_pos, medkit_pos, ordered_victims, goal_pos
        )
        combined_result, leg_results, failed_label = self._run_multi_leg_search(
            stops,
            stop_labels,
            algorithm,
            heuristic_name,
            allow_diagonal,
            max_depth,
            safe_buffer,
        )

        leg1_cost = leg_results[0].total_cost if leg_results and leg_results[0].found else 0.0
        leg2_cost = (
            leg_results[1].total_cost
            if len(leg_results) >= 2 and leg_results[1].found
            else 0.0
        )

        medkit_visited = medkit_used and combined_result.found and (medkit_pos in combined_result.path)
        victims_visited = self._all_stops_in_path(ordered_victims, combined_result)

        violated_constraints: List[str] = []
        hazard_buffer_blocked = False
        medkit_leg_failed = False
        victim_leg_failed = False

        if not combined_result.found:
            if safe_buffer:
                hazard_buffer_blocked = self._check_safe_buffer_blocked(
                    stops, algorithm, heuristic_name, allow_diagonal, max_depth
                )
            if hazard_buffer_blocked:
                violated_constraints.append(
                    "Hazard Exclusion (Safe Buffer): Fire safety buffer blocked the path."
                )
            if failed_label == "Medkit Depot":
                medkit_leg_failed = True
                violated_constraints.append(
                    "Mandatory Medkit Pickup: Cannot reach Medkit Depot from Start."
                )
            elif failed_label.startswith("Victim"):
                victim_leg_failed = True
                violated_constraints.append(
                    f"Victim Rescue: Cannot reach {failed_label}."
                )
            elif medkit_used and len(ordered_victims) == 0:
                medkit_leg_failed = True
                violated_constraints.append(
                    "Mandatory Medkit Pickup: Cannot reach Goal (Hospital) from Medkit Depot."
                )
            elif not hazard_buffer_blocked:
                violated_constraints.append(
                    "Hazard Exclusion: Blocked cells prevent reaching Goal (Hospital)."
                )

        battery_unlimited = (battery_budget is None) or math.isinf(battery_budget)
        effective_budget = math.inf if battery_unlimited else float(battery_budget)
        required_cost = combined_result.total_cost if combined_result.found else 0.0

        if battery_unlimited:
            remaining_battery = math.inf
        elif combined_result.found:
            remaining_battery = effective_budget - required_cost
            if remaining_battery < -1e-9:
                shortage = required_cost - effective_budget
                violated_constraints.append(
                    f"Battery Budget Exceeded: Need {required_cost:.2f}, "
                    f"Have {effective_budget:.2f} (Short by {shortage:.2f})."
                )
        else:
            remaining_battery = effective_budget

        is_valid = combined_result.found and len(violated_constraints) == 0

        csp_result = CSPResult(
            is_valid=is_valid,
            violated_constraints=violated_constraints,
            required_cost=required_cost,
            battery_budget=effective_budget,
            remaining_battery=remaining_battery,
            summary="",
            search_result=combined_result,
            leg_results=leg_results,
            medkit_used=medkit_used,
            medkit_visited=medkit_visited,
            safe_buffer_enabled=safe_buffer,
            battery_unlimited=battery_unlimited,
            hazard_buffer_blocked=hazard_buffer_blocked,
            medkit_leg_failed=medkit_leg_failed,
            leg1_cost=leg1_cost,
            leg2_cost=leg2_cost,
            victims_count=len(ordered_victims),
            victims_visited=victims_visited,
            victim_leg_failed=victim_leg_failed,
            optimization_result=optimization_result,
        )
        csp_result.summary = self._build_csp_summary(csp_result)
        return csp_result

    # What it does : Re-plans a mission from the agent's current position after
    #                a dynamic fire obstacle blocks the active path.
    # Inputs       : current_pos, already_spent_cost, remaining_medkit,
    #                remaining_victims, algorithm, heuristic_name, allow_diagonal,
    #                max_depth, battery_budget, safe_buffer and optimizer_name.
    # Returns      : A CSPResult reflecting the alternate route and full mission cost.
    # Steps        : 1) Subtract already_spent_cost from battery_budget when limited.
    #                2) Call validate(...) from current_pos to remaining targets.
    #                3) Mark dynamic_hazard_active, dynamic_reroute_pos and update
    #                total mission cost and violation messages if needed.
    def reroute_from_position(
        self,
        current_pos: Tuple[int, int],
        already_spent_cost: float,
        remaining_medkit: Optional[Tuple[int, int]],
        remaining_victims: List[Tuple[int, int]],
        algorithm: str,
        heuristic_name: str = HEURISTIC_MANHATTAN,
        allow_diagonal: bool = False,
        max_depth: Optional[int] = None,
        battery_budget: Optional[float] = None,
        safe_buffer: bool = False,
        optimizer_name: str = OPTIMIZER_GA,
    ) -> CSPResult:
        battery_unlimited = (battery_budget is None) or math.isinf(battery_budget)
        remaining_budget = (
            None if battery_unlimited else float(battery_budget) - already_spent_cost
        )
        rerouted = self.validate(
            algorithm=algorithm,
            heuristic_name=heuristic_name,
            allow_diagonal=allow_diagonal,
            max_depth=max_depth,
            battery_budget=remaining_budget,
            safe_buffer=safe_buffer,
            optimizer_name=optimizer_name,
            start_pos_override=current_pos,
            remaining_medkit=remaining_medkit,
            remaining_victims=remaining_victims,
            use_overrides=True,
        )
        rerouted.dynamic_hazard_active = True
        rerouted.dynamic_reroute_pos = current_pos
        rerouted.dynamic_reroute_failed = not rerouted.search_result.found
        if not battery_unlimited:
            rerouted.battery_budget = float(battery_budget)
        if rerouted.search_result.found:
            total_mission_cost = already_spent_cost + rerouted.required_cost
            rerouted.required_cost = total_mission_cost
            if not battery_unlimited:
                rerouted.remaining_battery = float(battery_budget) - total_mission_cost
                if rerouted.remaining_battery < -1e-9:
                    shortage = total_mission_cost - float(battery_budget)
                    rerouted.is_valid = False
                    rerouted.violated_constraints = [
                        v
                        for v in rerouted.violated_constraints
                        if not v.startswith("Battery Budget Exceeded")
                    ]
                    rerouted.violated_constraints.append(
                        f"Battery Budget Exceeded: Need {total_mission_cost:.2f}, "
                        f"Have {float(battery_budget):.2f} (Short by {shortage:.2f})."
                    )
        rerouted.summary = self._build_csp_summary(rerouted)
        return rerouted

    # What it does : Builds the ordered stop list and readable labels for each stop.
    # Inputs       : start_pos, optional medkit_pos, ordered_victims and goal_pos.
    # Returns      : (stops list, labels list) matching 1-to-1.
    # Steps        : 1) Start with Start. 2) Add Medkit Depot if placed.
    #                3) Add each Victim labeled V1, V2, ... 4) Finish with Goal.
    def _build_mission_stops(
        self,
        start_pos: Tuple[int, int],
        medkit_pos: Optional[Tuple[int, int]],
        ordered_victims: List[Tuple[int, int]],
        goal_pos: Tuple[int, int],
    ) -> Tuple[List[Tuple[int, int]], List[str]]:
        stops: List[Tuple[int, int]] = [start_pos]
        labels: List[str] = ["Start"]
        if medkit_pos is not None:
            stops.append(medkit_pos)
            labels.append("Medkit Depot")
        for idx, victim_pos in enumerate(ordered_victims, start=1):
            stops.append(victim_pos)
            labels.append(f"Victim V{idx}")
        stops.append(goal_pos)
        labels.append("Goal (Hospital)")
        return (stops, labels)

    # What it does : Optimizes victim visit order and compares GA vs Hill Climbing.
    # Inputs       : anchor_start, victims, goal_pos, optimizer_name,
    #                heuristic_name, allow_diagonal and safe_buffer.
    # Returns      : OptimizationResult of the chosen optimizer with comparison text.
    # Steps        : 1) Build pairwise A* cost cache once. 2) Run both GA and
    #                Hill Climbing on the same cache. 3) Pick the requested result
    #                and attach a plain-English comparison summary.
    def _optimize_victims_with_comparison(
        self,
        anchor_start: Tuple[int, int],
        victims: List[Tuple[int, int]],
        goal_pos: Tuple[int, int],
        optimizer_name: str,
        heuristic_name: str,
        allow_diagonal: bool,
        safe_buffer: bool,
    ) -> OptimizationResult:
        pair_costs = build_pairwise_astar_costs(
            self.search_engine,
            anchor_start,
            victims,
            goal_pos,
            heuristic_name=heuristic_name,
            allow_diagonal=allow_diagonal,
            safe_buffer=safe_buffer,
        )
        ga_result = self.ga_optimizer.optimize(
            self.search_engine,
            anchor_start,
            victims,
            goal_pos,
            heuristic_name=heuristic_name,
            allow_diagonal=allow_diagonal,
            safe_buffer=safe_buffer,
            pair_costs=pair_costs,
        )
        hc_result = self.hc_optimizer.optimize(
            self.search_engine,
            anchor_start,
            victims,
            goal_pos,
            heuristic_name=heuristic_name,
            allow_diagonal=allow_diagonal,
            safe_buffer=safe_buffer,
            pair_costs=pair_costs,
        )

        chosen = hc_result if optimizer_name == OPTIMIZER_HC else ga_result
        ga_text = "Unreachable" if not ga_result.feasible else f"{ga_result.best_cost:.2f}"
        hc_text = "Unreachable" if not hc_result.feasible else f"{hc_result.best_cost:.2f}"
        order_text = " -> ".join(f"({r},{c})" for r, c in chosen.best_order)
        chosen.comparison_summary = (
            f"GA: {ga_text} ({ga_result.runtime_ms:.2f} ms) vs "
            f"Hill Climbing: {hc_text} ({hc_result.runtime_ms:.2f} ms) | "
            f"Chosen ({chosen.optimizer_name}) Order: {order_text}"
        )
        return chosen

    # What it does : Executes the selected search algorithm across every consecutive stop pair.
    # Inputs       : stops, stop_labels, algorithm, heuristic_name, allow_diagonal,
    #                max_depth and safe_buffer.
    # Returns      : (combined SearchResult, list of leg SearchResults, failed target label).
    # Steps        : 1) Loop through consecutive pairs (stops[i], stops[i + 1]).
    #                2) Run search for each leg and stop early if a leg fails.
    #                3) Merge all leg results into one SearchResult.
    def _run_multi_leg_search(
        self,
        stops: List[Tuple[int, int]],
        stop_labels: List[str],
        algorithm: str,
        heuristic_name: str,
        allow_diagonal: bool,
        max_depth: Optional[int],
        safe_buffer: bool,
    ) -> Tuple[SearchResult, List[SearchResult], str]:
        leg_results: List[SearchResult] = []
        failed_label = ""
        for idx in range(len(stops) - 1):
            leg = self.search_engine.run(
                algorithm,
                heuristic_name=heuristic_name,
                allow_diagonal=allow_diagonal,
                max_depth=max_depth,
                start_pos=stops[idx],
                goal_pos=stops[idx + 1],
                safe_buffer=safe_buffer,
            )
            leg_results.append(leg)
            if not leg.found:
                failed_label = stop_labels[idx + 1]
                break

        combined = self._combine_multi_leg_results(
            algorithm, leg_results, stop_labels, failed_label
        )
        return (combined, leg_results, failed_label)

    # What it does : Merges a list of leg SearchResults into one continuous SearchResult.
    # Inputs       : algorithm name, leg_results list, stop_labels list and failed_label.
    # Returns      : One combined SearchResult.
    # Steps        : 1) Accumulate visited_order, frontier steps, node counts,
    #                peak frontier and runtime across legs. 2) If any leg failed,
    #                keep its failure status and report which stop could not be reached.
    #                3) If all legs succeeded, concatenate paths without duplicating
    #                junction cells and sum total_cost.
    def _combine_multi_leg_results(
        self,
        algorithm: str,
        leg_results: List[SearchResult],
        stop_labels: List[str],
        failed_label: str,
    ) -> SearchResult:
        combined = SearchResult(algorithm=algorithm)
        full_path: List[Tuple[int, int]] = []
        total_cost = 0.0

        for idx, leg in enumerate(leg_results):
            combined.visited_order.extend(leg.visited_order)
            combined.frontier_added_per_step.extend(leg.frontier_added_per_step)
            combined.nodes_explored += leg.nodes_explored
            if leg.peak_frontier_size > combined.peak_frontier_size:
                combined.peak_frontier_size = leg.peak_frontier_size
            combined.runtime_ms += leg.runtime_ms

            if not leg.found:
                combined.depth_cutoff = leg.depth_cutoff
                combined.status = leg.status
                combined.status_message = (
                    f"{algorithm} could not reach {failed_label} from {stop_labels[idx]}."
                )
                return combined

            if idx == 0:
                full_path.extend(leg.path)
            else:
                full_path.extend(leg.path[1:])
            total_cost += leg.total_cost

        combined.found = True
        combined.path = full_path
        combined.path_length = max(0, len(full_path) - 1)
        combined.total_cost = total_cost
        combined.status = STATUS_FOUND
        if len(leg_results) == 1:
            combined.status_message = leg_results[0].status_message
        else:
            combined.status_message = (
                f"{algorithm} completed {len(leg_results)} legs in "
                f"{combined.path_length} steps with total cost {combined.total_cost:.2f}."
            )
        return combined

    # What it does : Checks whether every required victim coordinate appears on the path.
    # Inputs       : victims list and combined SearchResult.
    # Returns      : True when victims exist, path was found and all appear in path.
    # Steps        : 1) Return False if no victims or path not found.
    #                2) Verify every victim coordinate is inside search_result.path.
    @staticmethod
    def _all_stops_in_path(
        victims: List[Tuple[int, int]], search_result: SearchResult
    ) -> bool:
        if not victims or not search_result.found:
            return False
        path_set = set(search_result.path)
        for victim in victims:
            if victim not in path_set:
                return False
        return True

    # What it does : Tests whether all stops would be reachable with Safe Buffer off.
    # Inputs       : stops list, algorithm, heuristic_name, allow_diagonal and max_depth.
    # Returns      : True if turning Safe Buffer off makes every leg reachable.
    # Steps        : 1) Run each consecutive leg with safe_buffer=False.
    #                2) Return False immediately if any leg fails, else True.
    def _check_safe_buffer_blocked(
        self,
        stops: List[Tuple[int, int]],
        algorithm: str,
        heuristic_name: str,
        allow_diagonal: bool,
        max_depth: Optional[int],
    ) -> bool:
        for idx in range(len(stops) - 1):
            leg = self.search_engine.run(
                algorithm,
                heuristic_name=heuristic_name,
                allow_diagonal=allow_diagonal,
                max_depth=max_depth,
                start_pos=stops[idx],
                goal_pos=stops[idx + 1],
                safe_buffer=False,
            )
            if not leg.found:
                return False
        return True

    # What it does : Writes one clear sentence explaining the CSP result.
    # Inputs       : result - the CSPResult to summarize.
    # Returns      : A plain-English summary string.
    # Steps        : 1) If valid, say PASS and report the remaining battery.
    #                2) If invalid, say FAIL and join the violated constraints.
    def _build_csp_summary(self, result: CSPResult) -> str:
        if result.is_valid:
            if result.battery_unlimited:
                return (
                    f"CSP PASS: Mission constraints satisfied with cost "
                    f"{result.required_cost:.2f} (Battery: Unlimited)."
                )
            return (
                f"CSP PASS: Cost {result.required_cost:.2f} within budget "
                f"{result.battery_budget:.2f} (Remaining: {result.remaining_battery:.2f})."
            )
        joined_violations = " | ".join(result.violated_constraints)
        return f"CSP FAIL: {joined_violations}"


# ==============================================================================
# 7. RULE-BASED EXPERT SYSTEM (Forward Chaining Advisor & Explanations)
# ==============================================================================


@dataclass
class ExpertAdvice:
    """Output produced by the forward-chaining Expert System."""

    facts: Dict[str, object] = field(default_factory=dict)
    recommended_algorithm: str = ALGORITHM_ASTAR
    fired_rules: List[str] = field(default_factory=list)
    advice_lines: List[str] = field(default_factory=list)
    formatted_report: str = ""


class ExpertSystem:
    """Forward-chaining rule-based advisor that recommends algorithms and explains outcomes."""

    # What it does : Collects live facts from the grid, settings and optional CSPResult.
    # Inputs       : grid_model, selected_algorithm, heuristic_name, allow_diagonal,
    #                safe_buffer, battery_budget, optional csp_result and optimizer_name.
    # Returns      : A dictionary of named facts for the rule engine.
    # Steps        : 1) Count rubble, flood, victims and wall density on the grid.
    #                2) Record active settings (medkit, safe buffer, diagonals,
    #                battery budget, optimizer). 3) Copy search, optimization and
    #                dynamic re-routing outcomes if a CSPResult is provided.
    def extract_facts(
        self,
        grid_model: GridModel,
        selected_algorithm: str,
        heuristic_name: str,
        allow_diagonal: bool,
        safe_buffer: bool,
        battery_budget: Optional[float],
        csp_result: Optional[CSPResult] = None,
        optimizer_name: str = OPTIMIZER_GA,
    ) -> Dict[str, object]:
        rubble_count = grid_model.count_terrain(TERRAIN_RUBBLE)
        flood_count = grid_model.count_terrain(TERRAIN_FLOOD)
        has_weighted_terrain = (rubble_count + flood_count) > 0
        density = grid_model.obstacle_density()
        num_victims = len(grid_model.victim_positions)

        battery_limited = (battery_budget is not None) and (not math.isinf(battery_budget))
        budget_value = float(battery_budget) if battery_limited else math.inf

        facts: Dict[str, object] = {
            "rubble_count": rubble_count,
            "flood_count": flood_count,
            "has_weighted_terrain": has_weighted_terrain,
            "obstacle_density": density,
            "high_obstacle_density": density >= 0.25,
            "medkit_placed": grid_model.medkit_pos is not None,
            "num_victims": num_victims,
            "multi_victim_mode": num_victims >= 2,
            "optimizer_name": optimizer_name,
            "optimization_summary": "",
            "safe_buffer_active": safe_buffer,
            "allow_diagonal": allow_diagonal,
            "selected_algorithm": selected_algorithm,
            "heuristic_name": heuristic_name,
            "battery_limited": battery_limited,
            "battery_budget": budget_value,
            "battery_tight": battery_limited and budget_value <= 40.0,
            "has_run_search": csp_result is not None,
            "path_found": False,
            "depth_cutoff": False,
            "csp_valid": False,
            "required_cost": 0.0,
            "remaining_battery": budget_value,
            "battery_shortage": False,
            "hazard_buffer_blocked": False,
            "medkit_leg_failed": False,
            "victim_leg_failed": False,
            "dynamic_hazard_active": False,
            "dynamic_reroute_pos": None,
            "dynamic_reroute_failed": False,
            "needs_cost_aware_search": False,
            "recommended_algorithm": ALGORITHM_ASTAR,
        }

        if csp_result is not None:
            search_res = csp_result.search_result
            facts["path_found"] = search_res.found
            facts["depth_cutoff"] = search_res.depth_cutoff
            facts["csp_valid"] = csp_result.is_valid
            facts["required_cost"] = csp_result.required_cost
            facts["remaining_battery"] = csp_result.remaining_battery
            facts["hazard_buffer_blocked"] = csp_result.hazard_buffer_blocked
            facts["medkit_leg_failed"] = csp_result.medkit_leg_failed
            facts["victim_leg_failed"] = csp_result.victim_leg_failed
            facts["dynamic_hazard_active"] = csp_result.dynamic_hazard_active
            facts["dynamic_reroute_pos"] = csp_result.dynamic_reroute_pos
            facts["dynamic_reroute_failed"] = csp_result.dynamic_reroute_failed
            if csp_result.optimization_result is not None:
                facts["optimization_summary"] = csp_result.optimization_result.comparison_summary
            if battery_limited and search_res.found:
                facts["battery_shortage"] = csp_result.remaining_battery < -1e-9
                if not facts["battery_shortage"] and budget_value > 0:
                    facts["battery_tight"] = csp_result.remaining_battery <= (0.20 * budget_value)

        return facts

    # What it does : Runs forward chaining over 12 IF-THEN rules to produce advice.
    # Inputs       : grid_model, selected_algorithm, heuristic_name, allow_diagonal,
    #                safe_buffer, battery_budget, optional csp_result and optimizer_name.
    # Returns      : An ExpertAdvice object containing fired rules and full report text.
    # Steps        : 1) Extract live facts into working memory. 2) Build the ordered
    #                list of 12 rule methods. 3) Loop until a pass fires no new rules:
    #                each unfired rule tests its IF condition, asserts any new derived
    #                facts and adds its explanation. 4) Format the readable report.
    def evaluate(
        self,
        grid_model: GridModel,
        selected_algorithm: str,
        heuristic_name: str,
        allow_diagonal: bool,
        safe_buffer: bool,
        battery_budget: Optional[float],
        csp_result: Optional[CSPResult] = None,
        optimizer_name: str = OPTIMIZER_GA,
    ) -> ExpertAdvice:
        facts = self.extract_facts(
            grid_model,
            selected_algorithm,
            heuristic_name,
            allow_diagonal,
            safe_buffer,
            battery_budget,
            csp_result,
            optimizer_name=optimizer_name,
        )

        rule_methods = [
            self._rule_r1_weighted_terrain,
            self._rule_r2_unweighted_open,
            self._rule_r3_dense_obstacles,
            self._rule_r4_uninformed_on_weights,
            self._rule_r5_diagonal_admissibility,
            self._rule_r6_medkit_two_leg,
            self._rule_r7_safe_buffer_impact,
            self._rule_r8_unreachable_explanation,
            self._rule_r9_battery_diagnosis,
            self._rule_r10_mission_pass,
            self._rule_r11_multi_victim_optimization,
            self._rule_r12_dynamic_rerouting,
        ]

        fired_rules: List[str] = []
        fired_set = set()
        advice_lines: List[str] = []

        rule_fired_in_pass = True
        while rule_fired_in_pass:
            rule_fired_in_pass = False
            for rule_method in rule_methods:
                rule_id, message = rule_method(facts, fired_set)
                if rule_id is not None and rule_id not in fired_set:
                    fired_set.add(rule_id)
                    fired_rules.append(rule_id)
                    advice_lines.append(f"[{rule_id}] {message}")
                    rule_fired_in_pass = True

        recommended = str(facts["recommended_algorithm"])
        formatted_report = self._format_report(facts, recommended, fired_rules, advice_lines)
        return ExpertAdvice(
            facts=facts,
            recommended_algorithm=recommended,
            fired_rules=fired_rules,
            advice_lines=advice_lines,
            formatted_report=formatted_report,
        )

    # What it does : Rule R1 — Weighted terrain makes cost-aware search necessary.
    # Inputs       : facts dict and set of already-fired rule IDs.
    # Returns      : ("R1", message) if triggered, else (None, "").
    # Steps        : 1) Check if rubble or flood cells exist. 2) Assert derived facts
    #                needs_cost_aware_search=True and recommended_algorithm="A*".
    #                3) Return an explanation recommending A* or UCS.
    def _rule_r1_weighted_terrain(
        self, facts: Dict[str, object], fired_set: set
    ) -> Tuple[Optional[str], str]:
        if "R1" in fired_set or not facts["has_weighted_terrain"]:
            return (None, "")
        facts["needs_cost_aware_search"] = True
        facts["recommended_algorithm"] = ALGORITHM_ASTAR
        rubble = facts["rubble_count"]
        flood = facts["flood_count"]
        return (
            "R1",
            f"Weighted terrain detected (Rubble: {rubble}, Flood: {flood}). "
            f"Recommend A* or UCS so expensive zones are avoided.",
        )

    # What it does : Rule R2 — Open unweighted grids work cleanly with BFS/A* or IDS.
    # Inputs       : facts dict and set of already-fired rule IDs.
    # Returns      : ("R2", message) if triggered, else (None, "").
    # Steps        : 1) Check if there is no weighted terrain and low wall density.
    #                2) Recommend BFS (or IDS for strict low-memory use).
    def _rule_r2_unweighted_open(
        self, facts: Dict[str, object], fired_set: set
    ) -> Tuple[Optional[str], str]:
        if "R2" in fired_set:
            return (None, "")
        if facts["has_weighted_terrain"] or facts["high_obstacle_density"]:
            return (None, "")
        facts["recommended_algorithm"] = ALGORITHM_BFS
        return (
            "R2",
            "Grid is open and unweighted (all costs = 1). BFS or A* finds "
            "the fewest steps; IDS also works with minimal memory.",
        )

    # What it does : Rule R3 — Dense walls or mazes favor heuristic-guided A*.
    # Inputs       : facts dict and set of already-fired rule IDs.
    # Returns      : ("R3", message) if triggered, else (None, "").
    # Steps        : 1) Check for high obstacle density without weighted terrain.
    #                2) Assert recommended_algorithm="A*" and explain why.
    def _rule_r3_dense_obstacles(
        self, facts: Dict[str, object], fired_set: set
    ) -> Tuple[Optional[str], str]:
        if "R3" in fired_set:
            return (None, "")
        if not facts["high_obstacle_density"] or facts["has_weighted_terrain"]:
            return (None, "")
        facts["recommended_algorithm"] = ALGORITHM_ASTAR
        pct = float(facts["obstacle_density"]) * 100.0
        return (
            "R3",
            f"High obstacle density ({pct:.1f}% blocked). Recommend A* "
            f"to guide search through corridors and explore fewer cells.",
        )

    # What it does : Rule R4 — Warns when an unweighted algorithm runs on weighted terrain.
    # Inputs       : facts dict and set of already-fired rule IDs.
    # Returns      : ("R4", message) if triggered, else (None, "").
    # Steps        : 1) Check derived fact needs_cost_aware_search and whether the
    #                selected algorithm is BFS, DFS or IDS. 2) Warn and advise A*/UCS.
    def _rule_r4_uninformed_on_weights(
        self, facts: Dict[str, object], fired_set: set
    ) -> Tuple[Optional[str], str]:
        if "R4" in fired_set or not facts["needs_cost_aware_search"]:
            return (None, "")
        algo = str(facts["selected_algorithm"])
        if algo not in (ALGORITHM_BFS, ALGORITHM_DFS, ALGORITHM_IDS):
            return (None, "")
        return (
            "R4",
            f"Warning: {algo} ignores Rubble (cost 4) and Flood (cost 8) weights, "
            f"risking high cost. Switch to A* or UCS for optimal cost.",
        )

    # What it does : Rule R5 — Explains 8-way diagonal step cost and admissibility.
    # Inputs       : facts dict and set of already-fired rule IDs.
    # Returns      : ("R5", message) if triggered, else (None, "").
    # Steps        : 1) Check if allow_diagonal is True and A* is selected.
    #                2) Explain that diagonal moves cost terrain * sqrt(2).
    def _rule_r5_diagonal_admissibility(
        self, facts: Dict[str, object], fired_set: set
    ) -> Tuple[Optional[str], str]:
        if "R5" in fired_set or not facts["allow_diagonal"]:
            return (None, "")
        if facts["selected_algorithm"] != ALGORITHM_ASTAR:
            return (None, "")
        heuristic = facts["heuristic_name"]
        return (
            "R5",
            f"8-way diagonals enabled with A* ({heuristic}): diagonal steps cost "
            f"terrain * 1.414 and heuristic stays admissible.",
        )

    # What it does : Rule R6 — Explains the mandatory Medkit two-leg detour.
    # Inputs       : facts dict and set of already-fired rule IDs.
    # Returns      : ("R6", message) if triggered, else (None, "").
    # Steps        : 1) Check if a Medkit Depot is placed. 2) Explain the two-leg
    #                route requirement (Start -> Medkit -> Goal) and any leg failure.
    def _rule_r6_medkit_two_leg(
        self, facts: Dict[str, object], fired_set: set
    ) -> Tuple[Optional[str], str]:
        if "R6" in fired_set or not facts["medkit_placed"]:
            return (None, "")
        if facts["has_run_search"] and facts["medkit_leg_failed"]:
            return (
                "R6",
                "Mandatory Medkit constraint failed: either Start -> Medkit or "
                "Medkit -> Goal is blocked.",
            )
        return (
            "R6",
            "Medkit Depot placed: CSP requires a two-leg route (Start -> Medkit -> Goal), "
            "which increases total path cost over a direct trip.",
        )

    # What it does : Rule R7 — Explains Safe Buffer Around Fire behavior or blockage.
    # Inputs       : facts dict and set of already-fired rule IDs.
    # Returns      : ("R7", message) if triggered, else (None, "").
    # Steps        : 1) Check if Safe Buffer is active. 2) If it blocked the route,
    #                report that clearly; otherwise note that buffer cells are avoided.
    def _rule_r7_safe_buffer_impact(
        self, facts: Dict[str, object], fired_set: set
    ) -> Tuple[Optional[str], str]:
        if "R7" in fired_set or not facts["safe_buffer_active"]:
            return (None, "")
        if facts["hazard_buffer_blocked"]:
            return (
                "R7",
                "Safe Buffer Around Fire blocked the only available corridor/shortcut! "
                "Route is reachable only if you widen corridors or disable the buffer.",
            )
        return (
            "R7",
            "Safe Buffer Around Fire is ON: cells orthogonally next to walls/fire "
            "are avoided, which may force a safer detour.",
        )

    # What it does : Rule R8 — Explains why no path was found when target is unreachable.
    # Inputs       : facts dict and set of already-fired rule IDs.
    # Returns      : ("R8", message) if triggered, else (None, "").
    # Steps        : 1) Check that search ran, failed, and was not caused by Safe Buffer.
    #                2) Distinguish IDS depth cutoff from a completely sealed target.
    def _rule_r8_unreachable_explanation(
        self, facts: Dict[str, object], fired_set: set
    ) -> Tuple[Optional[str], str]:
        if "R8" in fired_set or not facts["has_run_search"]:
            return (None, "")
        if facts["path_found"] or facts["hazard_buffer_blocked"]:
            return (None, "")
        if facts["depth_cutoff"]:
            return (
                "R8",
                "Search stopped due to IDS max-depth cutoff before reaching the target.",
            )
        return (
            "R8",
            "Route failed: walls/fire completely seal off the Goal or Medkit Depot.",
        )

    # What it does : Rule R9 — Diagnoses Battery Budget failure or tight battery margin.
    # Inputs       : facts dict and set of already-fired rule IDs.
    # Returns      : ("R9", message) if triggered, else (None, "").
    # Steps        : 1) If battery is limited and shortage occurred after search,
    #                report exact Need vs Have and suggest A*/UCS or higher budget.
    #                2) Else if battery margin is tight, warn the operator.
    def _rule_r9_battery_diagnosis(
        self, facts: Dict[str, object], fired_set: set
    ) -> Tuple[Optional[str], str]:
        if "R9" in fired_set or not facts["battery_limited"]:
            return (None, "")
        budget = float(facts["battery_budget"])
        if facts["has_run_search"] and facts["path_found"] and facts["battery_shortage"]:
            needed = float(facts["required_cost"])
            short = needed - budget
            return (
                "R9",
                f"Battery shortage! Route needs {needed:.2f} energy but budget is "
                f"{budget:.2f} (short by {short:.2f}). Raise budget or optimize route.",
            )
        if facts["battery_tight"]:
            if facts["has_run_search"] and facts["path_found"]:
                rem = float(facts["remaining_battery"])
                return (
                    "R9",
                    f"Battery margin is tight (Remaining: {rem:.2f} out of {budget:.2f}).",
                )
            return (
                "R9",
                f"Battery budget ({budget:.0f}) is tight; prefer A* or UCS to save energy.",
            )
        return (None, "")

    # What it does : Rule R10 — Confirms mission success when all CSP rules pass.
    # Inputs       : facts dict and set of already-fired rule IDs.
    # Returns      : ("R10", message) if triggered, else (None, "").
    # Steps        : 1) Check that search ran and csp_valid is True.
    #                2) Print a clear pass confirmation with cost and battery status.
    def _rule_r10_mission_pass(
        self, facts: Dict[str, object], fired_set: set
    ) -> Tuple[Optional[str], str]:
        if "R10" in fired_set or not facts["has_run_search"]:
            return (None, "")
        if not facts["csp_valid"]:
            return (None, "")
        cost = float(facts["required_cost"])
        if facts["battery_limited"]:
            rem = float(facts["remaining_battery"])
            return (
                "R10",
                f"Mission approved: all CSP constraints passed (Cost: {cost:.2f}, "
                f"Battery Left: {rem:.2f}).",
            )
        return (
            "R10",
            f"Mission approved: all CSP constraints passed (Cost: {cost:.2f}, "
            f"Battery: Unlimited).",
        )

    # What it does : Rule R11 — Explains multi-victim route optimization and GA vs HC comparison.
    # Inputs       : facts dict and set of already-fired rule IDs.
    # Returns      : ("R11", message) if triggered, else (None, "").
    # Steps        : 1) Check if 2+ victims are placed or a victim leg failed.
    #                2) Report the optimizer choice and comparison summary if present.
    def _rule_r11_multi_victim_optimization(
        self, facts: Dict[str, object], fired_set: set
    ) -> Tuple[Optional[str], str]:
        if "R11" in fired_set:
            return (None, "")
        num_victims = int(facts["num_victims"])
        if num_victims == 0 and not facts["victim_leg_failed"]:
            return (None, "")
        if facts["has_run_search"] and facts["victim_leg_failed"]:
            return (
                "R11",
                "Multi-victim rescue failed: one or more Victim locations are unreachable.",
            )
        if not facts["multi_victim_mode"]:
            return (
                "R11",
                "1 Victim placed: mission routes Start -> (Medkit) -> V1 -> Goal directly.",
            )
        summary = str(facts["optimization_summary"])
        optimizer_name = str(facts["optimizer_name"])
        if summary:
            return (
                "R11",
                f"Multi-victim mode ({num_victims} victims) optimized with "
                f"{optimizer_name}: {summary}",
            )
        return (
            "R11",
            f"Multi-victim mode ({num_victims} victims): {optimizer_name} will "
            f"optimize stop order using pairwise A* costs.",
        )

    # What it does : Rule R12 — Explains dynamic live fire re-routing events.
    # Inputs       : facts dict and set of already-fired rule IDs.
    # Returns      : ("R12", message) if triggered, else (None, "").
    # Steps        : 1) Check if dynamic_hazard_active is True.
    #                2) Report the re-routing alert from the agent's position and
    #                whether an alternate route was found or completely blocked.
    def _rule_r12_dynamic_rerouting(
        self, facts: Dict[str, object], fired_set: set
    ) -> Tuple[Optional[str], str]:
        if "R12" in fired_set or not facts["dynamic_hazard_active"]:
            return (None, "")
        pos = facts["dynamic_reroute_pos"]
        if facts["dynamic_reroute_failed"]:
            return (
                "R12",
                f"Dynamic obstacle detected — re-routing from {pos} failed because "
                f"the new fire completely blocked all remaining paths.",
            )
        return (
            "R12",
            f"Dynamic obstacle detected — re-routing from {pos} succeeded with an "
            f"alternate safe rescue path.",
        )

    # What it does : Formats the fired rules and summary header for the AI Advisor box.
    # Inputs       : facts dict, recommended algorithm, fired_rules and advice_lines.
    # Returns      : A multi-line string ready for display in tk.Text.
    # Steps        : 1) Build a header line showing Recommended Algorithm and fired IDs.
    #                2) Append every fired rule's explanation line. 3) Return joined text.
    def _format_report(
        self,
        facts: Dict[str, object],
        recommended: str,
        fired_rules: List[str],
        advice_lines: List[str],
    ) -> str:
        header = (
            f"Recommended: {recommended}  |  Selected: {facts['selected_algorithm']}\n"
            f"Fired Rules: {', '.join(fired_rules) if fired_rules else 'None'}\n"
            + ("-" * 42)
        )
        if not advice_lines:
            return header + "\nNo special advisories for current grid."
        return header + "\n" + "\n".join(advice_lines)


RuleEngine = ExpertSystem


# ==============================================================================
# 8. BUILT-IN TEST SCENARIOS (5 Deterministic Cases for Evaluation & Viva)
# ==============================================================================


@dataclass
class TestCaseConfig:
    """Recommended algorithm and constraint settings for one built-in test case."""

    name: str
    description: str
    algorithm: str
    heuristic_name: str = HEURISTIC_MANHATTAN
    allow_diagonal: bool = False
    safe_buffer: bool = False
    battery_budget: int = DEFAULT_BATTERY_BUDGET
    battery_unlimited: bool = False
    optimizer_name: str = OPTIMIZER_GA


class TestScenarioLoader:
    """Populates a GridModel with any of the 5 deterministic CSC262 test scenarios."""

    # What it does : Loads the named built-in test case onto grid_model.
    # Inputs       : grid_model and case_name (one of TEST_CASE_NAMES).
    # Returns      : A TestCaseConfig holding matching sidebar settings.
    # Steps        : 1) Reset grid_model completely. 2) Dispatch to the matching
    #                scenario builder method. 3) Raise ValueError if unknown name.
    def load(self, grid_model: GridModel, case_name: str) -> TestCaseConfig:
        if case_name not in TEST_CASE_NAMES:
            raise ValueError(f"Unknown test case: {case_name!r}")
        grid_model.full_reset()
        if case_name == TEST_CASE_EASY:
            return self._load_easy_corridor(grid_model)
        if case_name == TEST_CASE_FLOOD_TRAP:
            return self._load_weighted_flood_trap(grid_model)
        if case_name == TEST_CASE_MULTI_VICTIM:
            return self._load_multi_victim_rescue(grid_model)
        if case_name == TEST_CASE_BLOCKED:
            return self._load_blocked_target(grid_model)
        return self._load_low_battery_failure(grid_model)

    # What it does : Places Start and Goal cleanly even if Start/Goal overlap defaults.
    # Inputs       : grid_model, start_pos and goal_pos.
    # Returns      : Nothing (updates grid_model endpoints).
    # Steps        : 1) Clear Start/Goal flags at current positions.
    #                2) Call _apply_endpoints with the new positions.
    @staticmethod
    def _place_endpoints(
        grid_model: GridModel,
        start_pos: Tuple[int, int],
        goal_pos: Tuple[int, int],
    ) -> None:
        old_sr, old_sc = grid_model.start_pos
        old_gr, old_gc = grid_model.goal_pos
        grid_model.grid[old_sr][old_sc].is_start = False
        grid_model.grid[old_gr][old_gc].is_goal = False
        grid_model._apply_endpoints(start_pos, goal_pos)

    # What it does : Case 1 — Simple unweighted corridor where all 5 algorithms pass.
    # Inputs       : grid_model.
    # Returns      : TestCaseConfig for Easy Corridor.
    # Steps        : 1) Place Start on left and Goal on right of the center row.
    #                2) Frame a closed 3-row corridor with top, bottom and end walls.
    def _load_easy_corridor(self, grid_model: GridModel) -> TestCaseConfig:
        mid_row = grid_model.rows // 2
        left_wall_col = 3
        right_wall_col = grid_model.cols - 4
        self._place_endpoints(grid_model, (mid_row, 5), (mid_row, grid_model.cols - 6))
        for col in range(left_wall_col, right_wall_col + 1):
            grid_model.set_wall(mid_row - 2, col, True)
            grid_model.set_wall(mid_row + 2, col, True)
        for row in range(mid_row - 2, mid_row + 3):
            grid_model.set_wall(row, left_wall_col, True)
            grid_model.set_wall(row, right_wall_col, True)
        return TestCaseConfig(
            name=TEST_CASE_EASY,
            description="Unweighted 3-row corridor; all 5 search algorithms find a valid path.",
            algorithm=ALGORITHM_ASTAR,
            battery_budget=100,
        )

    # What it does : Case 2 — Weighted Flood Trap showing BFS vs UCS/A* cost gap.
    # Inputs       : grid_model.
    # Returns      : TestCaseConfig for Weighted Flood Trap.
    # Steps        : 1) Place Start and Goal horizontally across the middle row.
    #                2) Place a wide Flood (cost 8) and Rubble (cost 4) zone directly
    #                between them while keeping a Clear Road detour around the top.
    #                3) Seal the lower bypass with walls so UCS/A* take the cheap
    #                Clear Road detour while BFS charges straight through the flood.
    def _load_weighted_flood_trap(self, grid_model: GridModel) -> TestCaseConfig:
        mid_row = grid_model.rows // 2
        mid_col = grid_model.cols // 2
        self._place_endpoints(grid_model, (mid_row, 6), (mid_row, grid_model.cols - 7))

        for row in range(mid_row - 2, mid_row + 2):
            for col in range(mid_col - 2, mid_col + 3):
                grid_model.set_terrain_at(row, col, TERRAIN_FLOOD)

        for col in range(mid_col - 2, mid_col + 3):
            grid_model.set_terrain_at(mid_row - 3, col, TERRAIN_RUBBLE)

        for row in range(mid_row + 2, grid_model.rows):
            grid_model.set_wall(row, mid_col, True)
        for row in range(0, mid_row - 5):
            grid_model.set_wall(row, mid_col, True)

        return TestCaseConfig(
            name=TEST_CASE_FLOOD_TRAP,
            description="Direct path crosses Flood (cost 8); UCS & A* take the cheaper Clear Road detour.",
            algorithm=ALGORITHM_ASTAR,
            battery_budget=100,
        )

    # What it does : Case 3 — Multi-Victim Rescue with Medkit, 4 Victims & mixed terrain.
    # Inputs       : grid_model.
    # Returns      : TestCaseConfig for Multi-Victim Rescue (GA + A*).
    # Steps        : 1) Place Start, Medkit Depot, Goal and 4 spread-out Victims.
    #                2) Add moderate rubble/flood patches and obstacle walls.
    #                3) Return config selecting Genetic Algorithm + A*.
    def _load_multi_victim_rescue(self, grid_model: GridModel) -> TestCaseConfig:
        mid_row = grid_model.rows // 2
        self._place_endpoints(grid_model, (mid_row, 4), (mid_row, grid_model.cols - 5))
        grid_model.set_medkit(6, 9)

        victim_spots = [
            (4, 18),
            (grid_model.rows - 6, 12),
            (grid_model.rows - 7, 24),
            (7, 26),
        ]
        for vr, vc in victim_spots:
            grid_model.add_victim(vr, vc)

        for row in range(9, 15):
            for col in range(13, 17):
                grid_model.set_terrain_at(row, col, TERRAIN_RUBBLE)
        for row in range(10, 14):
            for col in range(21, 24):
                grid_model.set_terrain_at(row, col, TERRAIN_FLOOD)
        for row in range(8, 17):
            grid_model.set_wall(row, 19, True)

        return TestCaseConfig(
            name=TEST_CASE_MULTI_VICTIM,
            description="4 Victims + Medkit Depot + mixed terrain; triggers GA + A* route optimization.",
            algorithm=ALGORITHM_ASTAR,
            battery_budget=180,
            optimizer_name=OPTIMIZER_GA,
        )

    # What it does : Case 4 — Blocked Target failure case where Goal is sealed off.
    # Inputs       : grid_model.
    # Returns      : TestCaseConfig for Blocked Target (Failure).
    # Steps        : 1) Place Start, Goal and 1 Victim. 2) Seal Goal behind a
    #                full wall barrier and an enclosing box so all paths fail cleanly.
    def _load_blocked_target(self, grid_model: GridModel) -> TestCaseConfig:
        mid_row = grid_model.rows // 2
        goal_col = grid_model.cols - 7
        self._place_endpoints(grid_model, (mid_row, 6), (mid_row, goal_col))
        grid_model.add_victim(mid_row - 4, 12)

        for row in range(grid_model.rows):
            grid_model.set_wall(row, goal_col - 5, True)
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                if (dr, dc) != (0, 0):
                    grid_model.set_wall(mid_row + dr, goal_col + dc, True)

        return TestCaseConfig(
            name=TEST_CASE_BLOCKED,
            description="Hospital (Goal) is completely sealed off by fire walls; reports No Path cleanly.",
            algorithm=ALGORITHM_ASTAR,
            battery_budget=100,
        )

    # What it does : Case 5 — Low-Battery Failure where optimal route exceeds budget.
    # Inputs       : grid_model.
    # Returns      : TestCaseConfig for Low-Battery Failure (CSP Failure).
    # Steps        : 1) Place Start, Medkit and Goal with rubble along the route.
    #                2) Set Battery Budget to 20 (strictly below optimal cost)
    #                so search finds a path but CSPValidator flags exact shortage.
    def _load_low_battery_failure(self, grid_model: GridModel) -> TestCaseConfig:
        mid_row = grid_model.rows // 2
        mid_col = grid_model.cols // 2
        self._place_endpoints(grid_model, (mid_row, 5), (mid_row, grid_model.cols - 6))
        grid_model.set_medkit(6, mid_col)

        for row in range(8, 15):
            for col in range(mid_col - 2, mid_col + 3):
                grid_model.set_terrain_at(row, col, TERRAIN_RUBBLE)

        return TestCaseConfig(
            name=TEST_CASE_LOW_BATTERY,
            description="Valid path exists via Medkit, but Battery Budget (20) is too low -> CSP FAIL.",
            algorithm=ALGORITHM_ASTAR,
            battery_budget=20,
        )


# ==============================================================================
# 9. TKINTER GUI APPLICATION (AegisRouteApp)
# ==============================================================================


class AegisRouteApp:
    """Midnight-themed Tkinter GUI for AegisRoute AI (Phase 4)."""

    # What it does : Builds the whole application window and its state.
    # Inputs       : root - the Tk root window.
    # Returns      : Nothing.
    # Steps        : 1) Create grid model, generators, search engine, CSP
    #                validator, expert system and test scenario loader.
    #                2) Create all Tk variables for controls, metrics and legend.
    #                3) Configure window, styles, layout and canvas.
    #                4) Bind events, populate initial metrics and AI advice.
    def __init__(self, root: tk.Tk) -> None:
        self.root: tk.Tk = root
        self.model: GridModel = GridModel(DEFAULT_ROWS, DEFAULT_COLS)
        self.maze_generator: MazeGenerator = MazeGenerator()
        self.scenario_generator: WeightedScenarioGenerator = WeightedScenarioGenerator()
        self.search_engine: SearchEngine = SearchEngine(self.model)
        self.csp_validator: CSPValidator = CSPValidator(self.model, self.search_engine)
        self.expert_system: ExpertSystem = ExpertSystem()
        self.test_loader: TestScenarioLoader = TestScenarioLoader()

        self.active_mode: str = MODE_WALL
        self._hover_coords: Optional[Tuple[int, int]] = None

        self._cell_rects: List[List[int]] = []
        self._start_badge_id: Optional[int] = None
        self._goal_badge_id: Optional[int] = None
        self._medkit_badge_id: Optional[int] = None
        self._victim_badge_ids: List[int] = []
        self._agent_badge_id: Optional[int] = None
        self._cell_size: float = float(DEFAULT_CELL_SIZE)
        self._offset_x: float = 0.0
        self._offset_y: float = 0.0

        self._animation_job: Optional[str] = None
        self._reroute_job: Optional[str] = None
        self._animation_result: Optional[SearchResult] = None
        self._last_csp_result: Optional[CSPResult] = None
        self._animation_visited_index: int = 0
        self._animation_path_index: int = 0
        self._search_marks_visible: bool = False
        self._active_agent_pos: Optional[Tuple[int, int]] = None
        self._traversed_prefix: List[Tuple[int, int]] = []
        self._traversed_cost: float = 0.0
        self._mission_medkit_done: bool = False
        self._mission_victims_done: set = set()

        self.var_start_pos = tk.StringVar()
        self.var_goal_pos = tk.StringVar()
        self.var_medkit_pos = tk.StringVar()
        self.var_victim_stats = tk.StringVar()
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

        self.var_test_case = tk.StringVar(value=TEST_CASE_NAMES[0])
        self.var_algorithm = tk.StringVar(value=ALGORITHM_ASTAR)
        self.var_heuristic = tk.StringVar(value=HEURISTIC_MANHATTAN)
        self.var_optimizer = tk.StringVar(value=OPTIMIZER_GA)
        self.var_allow_diagonal = tk.BooleanVar(value=False)
        self.var_drop_live_fire = tk.BooleanVar(value=True)
        self.var_speed = tk.IntVar(value=2)
        self.var_speed_label = tk.StringVar(value=f"Speed: {SPEED_NAMES[2]}")

        self.var_safe_buffer = tk.BooleanVar(value=False)
        self.var_battery_budget = tk.IntVar(value=DEFAULT_BATTERY_BUDGET)
        self.var_battery_unlimited = tk.BooleanVar(value=False)
        self.var_battery_label = tk.StringVar(
            value=f"Battery Budget: {DEFAULT_BATTERY_BUDGET}"
        )

        self.var_metric_algorithm = tk.StringVar()
        self.var_metric_status = tk.StringVar()
        self.var_metric_csp = tk.StringVar()
        self.var_metric_battery = tk.StringVar()
        self.var_metric_nodes = tk.StringVar()
        self.var_metric_cost = tk.StringVar()
        self.var_metric_length = tk.StringVar()
        self.var_metric_time = tk.StringVar()
        self.var_metric_frontier = tk.StringVar()
        self.var_status_message = tk.StringVar()
        self.metric_status_label: Optional[tk.Label] = None
        self.metric_csp_label: Optional[tk.Label] = None

        self._mode_buttons: Dict[str, tk.Button] = {}
        self._button_colors: Dict[tk.Widget, Tuple[str, str]] = {}
        self.heuristic_combo: Optional[ttk.Combobox] = None
        self.optimizer_combo: Optional[ttk.Combobox] = None
        self.battery_scale: Optional[tk.Scale] = None
        self.battery_spinbox: Optional[tk.Spinbox] = None
        self.advisor_text: Optional[tk.Text] = None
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
        self._update_battery_controls_state()
        self._refresh_all()
        self.on_check_ai_advice()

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

        self._build_test_cases_card(self.sidebar_frame)
        self._build_search_card(self.sidebar_frame)
        self._build_csp_card(self.sidebar_frame)
        self._build_metrics_card(self.sidebar_frame)
        self._build_advisor_card(self.sidebar_frame)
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

    # What it does : Builds the 1-click TEST SCENARIOS card with dropdown and Load button.
    # Inputs       : parent - the sidebar frame.
    # Returns      : Nothing.
    # Steps        : 1) Create the card. 2) Add the Test Case combobox listing all
    #                5 built-in scenarios. 3) Add the Load Test Case button.
    def _build_test_cases_card(self, parent: tk.Frame) -> None:
        card = self._create_sidebar_card(parent, "TEST SCENARIOS (1-CLICK)")

        test_combo = ttk.Combobox(
            card,
            textvariable=self.var_test_case,
            values=TEST_CASE_NAMES,
            state="readonly",
            style="Midnight.TCombobox",
            font=("Segoe UI", 9),
        )
        test_combo.pack(fill="x", pady=(0, self._s(5)))

        load_button = self._create_button(
            card,
            "Load Test Case",
            MidnightTheme.ACCENT_PRIMARY,
            MidnightTheme.ACCENT_PRIMARY_HOVER,
            MidnightTheme.TEXT_PRIMARY,
            self.on_load_test_case,
            font_size=9,
            vertical_padding=4,
        )
        load_button.pack(fill="x")

    # What it does : Builds the SEARCH card: algorithm, heuristic, optimizer,
    #                diagonal/live-fire toggles, speed slider and Run/Clear buttons.
    # Inputs       : parent - the sidebar frame.
    # Returns      : Nothing.
    # Steps        : 1) Add Algorithm, Heuristic and Victim Optimizer dropdowns.
    #                2) Add Allow Diagonal and Drop Live Fire checkboxes.
    #                3) Add the speed slider and Run Search / Clear Search buttons.
    def _build_search_card(self, parent: tk.Frame) -> None:
        card = self._create_sidebar_card(parent, "SEARCH & OPTIMIZATION")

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

        tk.Label(
            card,
            text="Victim Optimizer (2+ Victims)",
            font=("Segoe UI", 8),
            fg=MidnightTheme.TEXT_SECONDARY,
            bg=MidnightTheme.BG_CARD,
        ).pack(anchor="w")
        self.optimizer_combo = ttk.Combobox(
            card,
            textvariable=self.var_optimizer,
            values=OPTIMIZER_NAMES,
            state="readonly",
            style="Midnight.TCombobox",
            font=("Segoe UI", 9),
        )
        self.optimizer_combo.pack(fill="x", pady=(0, self._s(4)))
        self.optimizer_combo.bind("<<ComboboxSelected>>", self._on_algorithm_changed)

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
        ).pack(anchor="w", pady=(0, self._s(2)))

        tk.Checkbutton(
            card,
            text="Drop Live Fire (click path during run)",
            variable=self.var_drop_live_fire,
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

    # What it does : Builds the CSP CONSTRAINTS card (Safe Buffer and Battery Budget).
    # Inputs       : parent - the sidebar frame.
    # Returns      : Nothing.
    # Steps        : 1) Create the card. 2) Add the Safe Buffer Around Fire checkbox.
    #                3) Add the Battery Budget header, numeric Spinbox and slider.
    #                4) Add the Unlimited Battery checkbox.
    def _build_csp_card(self, parent: tk.Frame) -> None:
        card = self._create_sidebar_card(parent, "CSP CONSTRAINTS")

        tk.Checkbutton(
            card,
            text="Safe Buffer Around Fire (avoid adj.)",
            variable=self.var_safe_buffer,
            command=self._on_csp_setting_changed,
            font=("Segoe UI", 8),
            fg=MidnightTheme.TEXT_SECONDARY,
            bg=MidnightTheme.BG_CARD,
            activebackground=MidnightTheme.BG_CARD,
            activeforeground=MidnightTheme.TEXT_PRIMARY,
            selectcolor=MidnightTheme.BG_CARD_INNER,
            highlightthickness=0,
            bd=0,
            cursor="hand2",
        ).pack(anchor="w", pady=(0, self._s(5)))

        budget_header = tk.Frame(card, bg=MidnightTheme.BG_CARD)
        budget_header.pack(fill="x", pady=(0, self._s(2)))
        tk.Label(
            budget_header,
            textvariable=self.var_battery_label,
            font=("Segoe UI", 8),
            fg=MidnightTheme.TEXT_SECONDARY,
            bg=MidnightTheme.BG_CARD,
        ).pack(side="left")

        self.battery_spinbox = tk.Spinbox(
            budget_header,
            from_=MIN_BATTERY_BUDGET,
            to=MAX_BATTERY_BUDGET,
            width=5,
            textvariable=self.var_battery_budget,
            command=self._on_battery_spinbox_changed,
            font=("Consolas", 8, "bold"),
            fg=MidnightTheme.TEXT_PRIMARY,
            bg=MidnightTheme.BG_CARD_INNER,
            buttonbackground=MidnightTheme.BORDER_STRONG,
            insertbackground=MidnightTheme.TEXT_PRIMARY,
            highlightthickness=1,
            highlightbackground=MidnightTheme.BORDER_STRONG,
            bd=0,
        )
        self.battery_spinbox.pack(side="right")
        self.battery_spinbox.bind("<FocusOut>", self._on_battery_spinbox_event)
        self.battery_spinbox.bind("<Return>", self._on_battery_spinbox_event)

        self.battery_scale = tk.Scale(
            card,
            from_=MIN_BATTERY_BUDGET,
            to=MAX_BATTERY_BUDGET,
            orient="horizontal",
            showvalue=False,
            variable=self.var_battery_budget,
            command=self._on_battery_slider_changed,
            bg=MidnightTheme.BG_CARD,
            fg=MidnightTheme.TEXT_PRIMARY,
            troughcolor=MidnightTheme.BG_CARD_INNER,
            activebackground=MidnightTheme.ACCENT_PRIMARY,
            highlightthickness=0,
            bd=0,
            sliderrelief="flat",
        )
        self.battery_scale.pack(fill="x", pady=(0, self._s(2)))

        tk.Checkbutton(
            card,
            text="Unlimited Battery (ignore budget)",
            variable=self.var_battery_unlimited,
            command=self._on_csp_setting_changed,
            font=("Segoe UI", 8),
            fg=MidnightTheme.TEXT_SECONDARY,
            bg=MidnightTheme.BG_CARD,
            activebackground=MidnightTheme.BG_CARD,
            activeforeground=MidnightTheme.TEXT_PRIMARY,
            selectcolor=MidnightTheme.BG_CARD_INNER,
            highlightthickness=0,
            bd=0,
            cursor="hand2",
        ).pack(anchor="w")

    # What it does : Builds the LIVE METRICS card with search and CSP status rows.
    # Inputs       : parent - the sidebar frame.
    # Returns      : Nothing.
    # Steps        : 1) Create the card. 2) Add rows for algorithm, status,
    #                CSP status, remaining battery, nodes, cost, length, time
    #                and peak frontier. 3) Add the short status message below.
    def _build_metrics_card(self, parent: tk.Frame) -> None:
        card = self._create_sidebar_card(parent, "LIVE METRICS")

        self._add_metric_row(card, "Active Algorithm", self.var_metric_algorithm)
        self.metric_status_label = self._add_metric_row(card, "Status", self.var_metric_status)
        self.metric_csp_label = self._add_metric_row(card, "CSP Status", self.var_metric_csp)
        self._add_metric_row(card, "Remaining Battery", self.var_metric_battery)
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

    # What it does : Builds the AI ADVISOR card with the Check AI Advice button
    #                and a compact scrollable explanation log.
    # Inputs       : parent - the sidebar frame.
    # Returns      : Nothing.
    # Steps        : 1) Create the card. 2) Add the Check AI Advice button.
    #                3) Add a frame with a dark read-only tk.Text and scrollbar.
    def _build_advisor_card(self, parent: tk.Frame) -> None:
        card = self._create_sidebar_card(parent, "AI ADVISOR (EXPERT SYSTEM)")

        advice_button = self._create_button(
            card,
            "Check AI Advice  [A]",
            MidnightTheme.ACCENT_PRIMARY,
            MidnightTheme.ACCENT_PRIMARY_HOVER,
            MidnightTheme.TEXT_PRIMARY,
            self.on_check_ai_advice,
        )
        advice_button.pack(fill="x", pady=(0, self._s(5)))

        log_frame = tk.Frame(card, bg=MidnightTheme.BG_CARD_INNER)
        log_frame.pack(fill="x")

        scrollbar = ttk.Scrollbar(
            log_frame,
            orient="vertical",
            style="Midnight.Vertical.TScrollbar",
        )
        self.advisor_text = tk.Text(
            log_frame,
            height=7,
            wrap="word",
            font=("Consolas", 8),
            fg=MidnightTheme.TEXT_SECONDARY,
            bg=MidnightTheme.BG_CARD_INNER,
            insertbackground=MidnightTheme.TEXT_PRIMARY,
            relief="flat",
            bd=0,
            padx=self._s(6),
            pady=self._s(5),
            yscrollcommand=scrollbar.set,
            state="disabled",
        )
        scrollbar.configure(command=self.advisor_text.yview)
        scrollbar.pack(side="right", fill="y")
        self.advisor_text.pack(side="left", fill="both", expand=True)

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

    # What it does : Builds the TERRAIN BRUSH card with mode buttons and Clear buttons.
    # Inputs       : parent - the sidebar frame.
    # Returns      : Nothing.
    # Steps        : 1) Create the card and a two-column button grid.
    #                2) Add a button for each mode in MODE_ORDER.
    #                3) Add Clear Medkit and Clear Victims buttons in the last row.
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

        clear_row = len(MODE_ORDER) // 2
        clear_medkit_btn = self._create_button(
            button_grid,
            "Clear Medkit",
            MidnightTheme.BTN_SECONDARY,
            MidnightTheme.BTN_SECONDARY_HOVER,
            MidnightTheme.TEXT_SECONDARY,
            self.on_clear_medkit,
            vertical_padding=3,
        )
        clear_medkit_btn.grid(
            row=clear_row,
            column=0,
            sticky="ew",
            padx=(0, self._s(3)),
            pady=(0, self._s(3)),
        )

        clear_victims_btn = self._create_button(
            button_grid,
            "Clear Victims",
            MidnightTheme.BTN_SECONDARY,
            MidnightTheme.BTN_SECONDARY_HOVER,
            MidnightTheme.TEXT_SECONDARY,
            self.on_clear_victims,
            vertical_padding=3,
        )
        clear_victims_btn.grid(
            row=clear_row,
            column=1,
            sticky="ew",
            padx=(self._s(3), 0),
            pady=(0, self._s(3)),
        )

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
            (MidnightTheme.CELL_MEDKIT, MidnightTheme.CELL_MEDKIT_OUTLINE, "M",
             "Medkit Depot (Pickup)", self.var_medkit_pos, MidnightTheme.CELL_MEDKIT),
            (MidnightTheme.CELL_VICTIM, MidnightTheme.CELL_VICTIM_OUTLINE, "V1",
             "Victims (Rescue Stops)", self.var_victim_stats, MidnightTheme.CELL_VICTIM),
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
            "Left Drag: Brush  |  Right Drag: Erase  |  Live Run Click: Drop Fire",
            "Keys: [1] Fire [2] Start [3] Goal [4] Road [5] Rubble [6] Flood [7] Medkit [8] Victim",
            "[M] Maze  [W] Weighted  [A] AI Advice  [Enter] Run  [C] Clear Search",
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

    # What it does : Creates one canvas rectangle per cell plus S, G, M, Victim and Agent badges.
    # Inputs       : None.
    # Returns      : Nothing (stores the canvas item ids on self).
    # Steps        : 1) Delete anything on the canvas. 2) Create a placeholder
    #                rectangle for each grid cell and remember its id.
    #                3) Create S, G, M, V1..V6 and moving Agent badges.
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
        self._medkit_badge_id = self.canvas.create_text(
            0,
            0,
            text="M",
            fill=MidnightTheme.TEXT_PRIMARY,
            font=("Segoe UI", 10, "bold"),
            state="hidden",
        )
        self._victim_badge_ids = []
        for idx in range(MAX_VICTIMS):
            badge_id = self.canvas.create_text(
                0,
                0,
                text=f"V{idx + 1}",
                fill=MidnightTheme.TEXT_PRIMARY,
                font=("Segoe UI", 8, "bold"),
                state="hidden",
            )
            self._victim_badge_ids.append(badge_id)

        self._agent_badge_id = self.canvas.create_oval(
            0,
            0,
            1,
            1,
            fill=MidnightTheme.CELL_AGENT,
            outline=MidnightTheme.TEXT_PRIMARY,
            width=2,
            state="hidden",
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

    # What it does : Centers S, G, M, Victim and moving Agent badges over their cells.
    # Inputs       : None.
    # Returns      : Nothing.
    # Steps        : 1) Pick font sizes from cell_size. 2) Position S and G badges.
    #                3) Show and center M if Medkit exists, else hide it.
    #                4) Show and label V1..Vk for placed victims, hide unused badges.
    #                5) Show the moving rescue agent circle if animating along a path.
    def _position_endpoint_badges(self) -> None:
        font_size = max(7, min(14, int(self._cell_size * 0.48)))
        victim_font_size = max(6, min(11, int(self._cell_size * 0.38)))
        badge_font = ("Segoe UI", font_size, "bold")
        victim_font = ("Segoe UI", victim_font_size, "bold")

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

        if self._medkit_badge_id is not None:
            if self.model.medkit_pos is not None:
                mr, mc = self.model.medkit_pos
                mx = self._offset_x + (mc + 0.5) * self._cell_size
                my = self._offset_y + (mr + 0.5) * self._cell_size
                self.canvas.coords(self._medkit_badge_id, mx, my)
                self.canvas.itemconfigure(
                    self._medkit_badge_id, font=badge_font, state="normal"
                )
                self.canvas.tag_raise(self._medkit_badge_id)
            else:
                self.canvas.itemconfigure(self._medkit_badge_id, state="hidden")

        for idx, badge_id in enumerate(self._victim_badge_ids):
            if idx < len(self.model.victim_positions):
                vr, vc = self.model.victim_positions[idx]
                vx = self._offset_x + (vc + 0.5) * self._cell_size
                vy = self._offset_y + (vr + 0.5) * self._cell_size
                self.canvas.coords(badge_id, vx, vy)
                self.canvas.itemconfigure(
                    badge_id, text=f"V{idx + 1}", font=victim_font, state="normal"
                )
                self.canvas.tag_raise(badge_id)
            else:
                self.canvas.itemconfigure(badge_id, state="hidden")

        self._position_agent_badge()

    # What it does : Draws or hides the moving rescue vehicle marker during path animation.
    # Inputs       : None (reads self._active_agent_pos).
    # Returns      : Nothing.
    # Steps        : 1) Hide the marker if _active_agent_pos is None.
    #                2) Otherwise place a centered circle inside that cell and raise it.
    def _position_agent_badge(self) -> None:
        if self._agent_badge_id is None:
            return
        if self._active_agent_pos is None:
            self.canvas.itemconfigure(self._agent_badge_id, state="hidden")
            return
        ar, ac = self._active_agent_pos
        radius = max(3.0, self._cell_size * 0.28)
        cx = self._offset_x + (ac + 0.5) * self._cell_size
        cy = self._offset_y + (ar + 0.5) * self._cell_size
        self.canvas.coords(
            self._agent_badge_id, cx - radius, cy - radius, cx + radius, cy + radius
        )
        self.canvas.itemconfigure(self._agent_badge_id, state="normal")
        self.canvas.tag_raise(self._agent_badge_id)

    # What it does : Chooses the fill and outline color of a cell from its state.
    # Inputs       : cell - the Cell to color.
    # Returns      : A (fill color, outline color) tuple.
    # Steps        : 1) Check states in priority order: Start, Goal, Medkit, Victim,
    #                Wall, final Path, Visited, Frontier, Rubble, Flood. 2) If none
    #                apply, use hover color when mouse is over the cell, else road.
    def _cell_colors(self, cell: Cell) -> Tuple[str, str]:
        if cell.is_start:
            return (MidnightTheme.CELL_START, MidnightTheme.CELL_START)
        if cell.is_goal:
            return (MidnightTheme.CELL_GOAL, MidnightTheme.CELL_GOAL)
        if cell.is_medkit:
            return (MidnightTheme.CELL_MEDKIT, MidnightTheme.CELL_MEDKIT_OUTLINE)
        if cell.is_victim:
            return (MidnightTheme.CELL_VICTIM, MidnightTheme.CELL_VICTIM_OUTLINE)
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
    #                3) Bind keys 1-7 to modes, M to maze, W to weighted
    #                scenario, A to AI advice, Enter to run search and C to clear.
    def _bind_events(self) -> None:
        self.canvas.bind("<Configure>", self._on_canvas_resize)
        self.canvas.bind("<Button-1>", self._on_left_click)
        self.canvas.bind("<B1-Motion>", self._on_left_drag)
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
        self.root.bind("a", self._on_key_check_advice)
        self.root.bind("A", self._on_key_check_advice)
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

    # What it does : Keyboard shortcut handler for Run Search (unless typing in Spinbox).
    # Inputs       : _event - the key event.
    # Returns      : Nothing.
    # Steps        : 1) If focus is inside the battery spinbox, let it commit
    #                the number without triggering a search. 2) Otherwise run search.
    def _on_key_run_search(self, event: tk.Event) -> None:
        if event.widget == self.battery_spinbox:
            return
        self.on_run_search()

    # What it does : Keyboard shortcut handler for Check AI Advice.
    # Inputs       : event - the key event.
    # Returns      : Nothing.
    # Steps        : 1) Ignore if focus is inside the battery spinbox.
    #                2) Call on_check_ai_advice.
    def _on_key_check_advice(self, event: tk.Event) -> None:
        if event.widget == self.battery_spinbox:
            return
        self.on_check_ai_advice()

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

    # What it does : Handles a single left click on the grid canvas.
    # Inputs       : event - the Tk mouse click event.
    # Returns      : Nothing.
    # Steps        : 1) Give focus to the canvas so typed spinbox edits commit.
    #                2) Apply the active brush with is_drag=False.
    def _on_left_click(self, event: tk.Event) -> None:
        self.canvas.focus_set()
        self._apply_left_brush(event, is_drag=False)

    # What it does : Handles dragging with the left mouse button held down.
    # Inputs       : event - the Tk mouse motion event.
    # Returns      : Nothing.
    # Steps        : 1) Apply the active brush with is_drag=True.
    def _on_left_drag(self, event: tk.Event) -> None:
        self._apply_left_brush(event, is_drag=True)

    # What it does : Applies the active brush / mode, or drops live fire during animation.
    # Inputs       : event - the Tk mouse event; is_drag - True while dragging.
    # Returns      : Nothing.
    # Steps        : 1) Convert pixel to cell. 2) If animation is running and Drop
    #                Live Fire is enabled, handle live obstacle click on non-drag.
    #                3) Otherwise apply wall, terrain, Start, Goal, Medkit or Victim.
    #                4) Redraw changed cells, update badges/legend and AI advice.
    def _apply_left_brush(self, event: tk.Event, is_drag: bool) -> None:
        coords = self._pixel_to_cell(event.x, event.y)
        if coords is None:
            return
        r, c = coords
        self._set_hover(coords)

        if self._animation_result is not None and self.var_drop_live_fire.get():
            if not is_drag:
                self._handle_live_fire_click(r, c)
            self._update_footer_cursor(coords)
            return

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
        elif self.active_mode == MODE_MEDKIT:
            previous_position = self.model.medkit_pos
            if is_drag:
                changed = self.model.set_medkit(r, c)
            else:
                changed = self.model.toggle_medkit(r, c)
        elif self.active_mode == MODE_VICTIM:
            if is_drag:
                changed = self.model.add_victim(r, c)
            else:
                changed = self.model.toggle_victim(r, c)

        if changed:
            self._discard_stale_search()
            self._redraw_cell(r, c)
            if previous_position is not None:
                self._redraw_cell(previous_position[0], previous_position[1])
            self._position_endpoint_badges()
            self._update_status_labels()
            self.on_check_ai_advice()

        self._update_footer_cursor(coords)

    # What it does : Erases the clicked or dragged cell back to a plain Clear Road.
    # Inputs       : event - the Tk mouse event holding the pixel position.
    # Returns      : Nothing.
    # Steps        : 1) Convert the pixel to a cell. 2) Erase it in the model.
    #                3) If it changed, discard stale search marks, update badges,
    #                redraw it and refresh AI advice.
    def _on_right_press(self, event: tk.Event) -> None:
        coords = self._pixel_to_cell(event.x, event.y)
        if coords is None:
            return
        r, c = coords
        self._set_hover(coords)

        if self.model.erase_cell(r, c):
            self._discard_stale_search()
            self._redraw_cell(r, c)
            self._position_endpoint_badges()
            self._update_status_labels()
            self.on_check_ai_advice()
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
    # Steps        : 1) Update the heuristic dropdown state. 2) Refresh AI advice.
    #                3) Move focus to the canvas so keyboard shortcuts keep working.
    def _on_algorithm_changed(self, _event: tk.Event) -> None:
        self._update_heuristic_state()
        self.on_check_ai_advice()
        self.canvas.focus_set()

    # What it does : Updates the speed label when the slider moves.
    # Inputs       : _value - the slider value as text (not used, we read var_speed).
    # Returns      : Nothing.
    # Steps        : 1) Read the slider number. 2) Show its name (Instant ... Very Slow).
    def _on_speed_changed(self, _value: str) -> None:
        speed_level = self.var_speed.get()
        self.var_speed_label.set(f"Speed: {SPEED_NAMES[speed_level]}")

    # What it does : Returns the active battery budget, or None when set to Unlimited.
    # Inputs       : None (reads var_battery_unlimited and var_battery_budget).
    # Returns      : Float battery limit, or None if unlimited.
    # Steps        : 1) Return None if Unlimited is checked. 2) Read the numeric
    #                budget safely and clamp it to [MIN_BATTERY_BUDGET, MAX_BATTERY_BUDGET].
    def _get_effective_battery_budget(self) -> Optional[float]:
        if self.var_battery_unlimited.get():
            return None
        try:
            raw_budget = int(self.var_battery_budget.get())
        except Exception:
            raw_budget = DEFAULT_BATTERY_BUDGET
        clamped = max(MIN_BATTERY_BUDGET, min(MAX_BATTERY_BUDGET, raw_budget))
        if clamped != raw_budget:
            self.var_battery_budget.set(clamped)
        return float(clamped)

    # What it does : Enables or disables the battery slider/spinbox and updates its label.
    # Inputs       : None.
    # Returns      : Nothing.
    # Steps        : 1) Check if Unlimited Battery is enabled. 2) Update the label
    #                text and disable or enable the slider and spinbox accordingly.
    def _update_battery_controls_state(self) -> None:
        if self.var_battery_unlimited.get():
            self.var_battery_label.set("Battery Budget: Unlimited")
            widget_state = "disabled"
        else:
            budget = self._get_effective_battery_budget()
            self.var_battery_label.set(f"Battery Budget: {int(budget)}")
            widget_state = "normal"

        if self.battery_scale is not None:
            self.battery_scale.configure(state=widget_state)
        if self.battery_spinbox is not None:
            self.battery_spinbox.configure(state=widget_state)

    # What it does : Reacts when the Battery Budget slider moves.
    # Inputs       : _value - slider value text (unused).
    # Returns      : Nothing.
    # Steps        : 1) Delegate to _on_csp_setting_changed.
    def _on_battery_slider_changed(self, _value: str) -> None:
        self._on_csp_setting_changed()

    # What it does : Reacts when the Battery Budget spinbox arrows are clicked.
    # Inputs       : None.
    # Returns      : Nothing.
    # Steps        : 1) Delegate to _on_csp_setting_changed.
    def _on_battery_spinbox_changed(self) -> None:
        self._on_csp_setting_changed()

    # What it does : Commits a manually typed Battery Budget and refreshes CSP state.
    # Inputs       : _event - FocusOut or Return key event.
    # Returns      : Nothing.
    # Steps        : 1) Refresh CSP settings and return focus to canvas.
    def _on_battery_spinbox_event(self, _event: tk.Event) -> None:
        self._on_csp_setting_changed()
        self.canvas.focus_set()

    # What it does : Updates CSP controls, clears stale search marks and updates AI advice.
    # Inputs       : None.
    # Returns      : Nothing.
    # Steps        : 1) Update battery control label and enabled states.
    #                2) Discard any displayed search that no longer matches.
    #                3) Refresh the AI Advisor log.
    def _on_csp_setting_changed(self) -> None:
        self._update_battery_controls_state()
        self._discard_stale_search()
        self.on_check_ai_advice()

    # What it does : Loads the selected built-in test scenario and applies its settings.
    # Inputs       : None (reads var_test_case).
    # Returns      : Nothing (updates grid, sidebar controls, legend and AI advice).
    # Steps        : 1) Cancel any animation and clear search marks. 2) Load the
    #                selected scenario onto self.model via test_loader. 3) Apply
    #                recommended algorithm, optimizer, heuristic, buffer and battery
    #                settings from TestCaseConfig. 4) Refresh UI and AI advice.
    def on_load_test_case(self) -> None:
        self._clear_search_display()
        case_name = self.var_test_case.get()
        config = self.test_loader.load(self.model, case_name)

        self.var_algorithm.set(config.algorithm)
        self.var_heuristic.set(config.heuristic_name)
        self.var_optimizer.set(config.optimizer_name)
        self.var_allow_diagonal.set(config.allow_diagonal)
        self.var_safe_buffer.set(config.safe_buffer)
        self.var_battery_budget.set(config.battery_budget)
        self.var_battery_unlimited.set(config.battery_unlimited)

        self._update_heuristic_state()
        self._update_battery_controls_state()
        self._reset_metrics_panel()
        self._refresh_all()
        self.var_status_message.set(config.description)
        self.on_check_ai_advice()

    # What it does : Runs the chosen search through CSPValidator and animates the result.
    # Inputs       : None (reads search, optimizer and CSP controls).
    # Returns      : Nothing.
    # Steps        : 1) Cancel any running animation and clear old search marks.
    #                2) Read algorithm, heuristic, diagonal, optimizer, buffer and battery.
    #                3) Run CSPValidator.validate(...) for single or multi-leg routing.
    #                4) Save CSPResult, show Searching status and start animation.
    def on_run_search(self) -> None:
        self._clear_search_display()
        self._redraw_all_cells()

        algorithm = self.var_algorithm.get()
        heuristic_name = self.var_heuristic.get()
        allow_diagonal = self.var_allow_diagonal.get()
        safe_buffer = self.var_safe_buffer.get()
        battery_budget = self._get_effective_battery_budget()
        optimizer_name = self.var_optimizer.get()

        csp_result = self.csp_validator.validate(
            algorithm,
            heuristic_name=heuristic_name,
            allow_diagonal=allow_diagonal,
            max_depth=DEFAULT_IDS_MAX_DEPTH,
            battery_budget=battery_budget,
            safe_buffer=safe_buffer,
            optimizer_name=optimizer_name,
        )

        self._last_csp_result = csp_result
        self._search_marks_visible = True
        self._show_running_metrics(algorithm, heuristic_name, allow_diagonal)
        self._start_animation(csp_result.search_result, reset_mission_progress=True)

    # What it does : Evaluates the Expert System rules and writes the log box.
    # Inputs       : None.
    # Returns      : Nothing (updates the AI Advisor text widget).
    # Steps        : 1) Read current algorithm, heuristic, diagonal, buffer,
    #                battery and optimizer settings plus any active CSPResult.
    #                2) Call expert_system.evaluate(...). 3) Write formatted report.
    def on_check_ai_advice(self) -> None:
        advice = self.expert_system.evaluate(
            self.model,
            selected_algorithm=self.var_algorithm.get(),
            heuristic_name=self.var_heuristic.get(),
            allow_diagonal=self.var_allow_diagonal.get(),
            safe_buffer=self.var_safe_buffer.get(),
            battery_budget=self._get_effective_battery_budget(),
            csp_result=self._last_csp_result,
            optimizer_name=self.var_optimizer.get(),
        )
        self._set_advisor_text(advice.formatted_report)

    # What it does : Replaces the text inside the AI Advisor log widget safely.
    # Inputs       : report_text - multi-line explanation string.
    # Returns      : Nothing.
    # Steps        : 1) Do nothing if widget is not built yet. 2) Enable editing,
    #                replace all text, scroll to top and lock the widget again.
    def _set_advisor_text(self, report_text: str) -> None:
        if self.advisor_text is None:
            return
        self.advisor_text.configure(state="normal")
        self.advisor_text.delete("1.0", tk.END)
        self.advisor_text.insert("1.0", report_text)
        self.advisor_text.see("1.0")
        self.advisor_text.configure(state="disabled")

    # What it does : Removes the Medkit Depot from the grid and refreshes the UI.
    # Inputs       : None.
    # Returns      : Nothing.
    # Steps        : 1) Remember old medkit position. 2) Clear it in the model.
    #                3) If removed, clear stale search, redraw cell, update
    #                badges/legend and refresh AI advice.
    def on_clear_medkit(self) -> None:
        old_pos = self.model.medkit_pos
        if self.model.clear_medkit():
            self._discard_stale_search()
            if old_pos is not None:
                self._redraw_cell(old_pos[0], old_pos[1])
            self._position_endpoint_badges()
            self._update_status_labels()
            self.on_check_ai_advice()

    # What it does : Removes all Victim markers from the grid and refreshes the UI.
    # Inputs       : None.
    # Returns      : Nothing.
    # Steps        : 1) Remember existing victim coordinates. 2) Clear them in model.
    #                3) Redraw old cells, update badges/legend and refresh AI advice.
    def on_clear_victims(self) -> None:
        old_victims = list(self.model.victim_positions)
        if self.model.clear_victims():
            self._discard_stale_search()
            for vr, vc in old_victims:
                self._redraw_cell(vr, vc)
            self._position_endpoint_badges()
            self._update_status_labels()
            self.on_check_ai_advice()

    # What it does : Removes the search drawing but keeps walls, terrain, endpoints and Medkit.
    # Inputs       : None.
    # Returns      : Nothing.
    # Steps        : 1) Cancel any animation. 2) Clear marks, reset metrics
    #                and refresh AI advice. 3) Redraw all cells.
    def on_clear_search(self) -> None:
        self._clear_search_display()
        self._redraw_all_cells()
        self.on_check_ai_advice()

    # What it does : Generates a maze, replacing walls and terrain.
    # Inputs       : None.
    # Returns      : Nothing.
    # Steps        : 1) Cancel any animation and clear search marks.
    #                2) Ask the maze generator to carve a maze. 3) Refresh UI and advice.
    def on_generate_maze(self) -> None:
        self._clear_search_display()
        self.maze_generator.generate_recursive_backtracking(self.model)
        self._refresh_all()
        self.on_check_ai_advice()

    # What it does : Scatters rubble / flood terrain (and a flood barrier) for quick tests.
    # Inputs       : None.
    # Returns      : Nothing.
    # Steps        : 1) Cancel any animation and clear search marks.
    #                2) Ask the scenario generator to paint terrain. 3) Refresh UI and advice.
    def on_generate_weighted_scenario(self) -> None:
        self._clear_search_display()
        self.scenario_generator.generate(self.model)
        self._refresh_all()
        self.on_check_ai_advice()

    # What it does : Removes all walls but keeps terrain, Start, Goal and Medkit.
    # Inputs       : None.
    # Returns      : Nothing.
    # Steps        : 1) Cancel any animation and clear search marks.
    #                2) Clear walls in the model. 3) Refresh UI and advice.
    def on_clear_walls(self) -> None:
        self._clear_search_display()
        self.model.clear_walls()
        self._refresh_all()
        self.on_check_ai_advice()

    # What it does : Resets everything: walls, terrain, Medkit, search and endpoints.
    # Inputs       : None.
    # Returns      : Nothing.
    # Steps        : 1) Cancel any animation and clear search marks.
    #                2) Fully reset the model. 3) Return to wall mode, refresh
    #                the grid and update AI advice.
    def on_full_reset(self) -> None:
        self._clear_search_display()
        self.model.full_reset()
        self.set_mode(MODE_WALL)
        self._refresh_all()
        self.on_check_ai_advice()

    # What it does : Stops the window safely, cancelling any pending animation tick.
    # Inputs       : None.
    # Returns      : Nothing.
    # Steps        : 1) Cancel the animation. 2) Destroy the window.
    def _on_close(self) -> None:
        self._cancel_animation()
        self.root.destroy()

    # What it does : Stops any scheduled animation or dynamic re-route timers.
    # Inputs       : None.
    # Returns      : Nothing.
    # Steps        : 1) Cancel animation_job and reroute_job if scheduled.
    #                2) Forget active animation result and hide moving agent marker.
    def _cancel_animation(self) -> None:
        if self._animation_job is not None:
            self.canvas.after_cancel(self._animation_job)
            self._animation_job = None
        if self._reroute_job is not None:
            self.canvas.after_cancel(self._reroute_job)
            self._reroute_job = None
        self._animation_result = None
        self._active_agent_pos = None
        self._position_agent_badge()

    # What it does : Cancels animation, wipes search marks from the model and
    #                resets the metrics panel (it does not redraw the canvas).
    # Inputs       : None.
    # Returns      : Nothing.
    # Steps        : 1) Cancel the animation. 2) Reset mission progress fields.
    #                3) Reset search state on all cells and reset metrics.
    def _clear_search_display(self) -> None:
        self._cancel_animation()
        self._last_csp_result = None
        self._traversed_prefix = []
        self._traversed_cost = 0.0
        self._mission_medkit_done = False
        self._mission_victims_done = set()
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

    # What it does : Drops a live fire obstacle during active animation and triggers
    #                real-time re-routing if the remaining path is blocked.
    # Inputs       : row and col clicked during animation.
    # Returns      : Nothing.
    # Steps        : 1) Ignore clicks on the agent's current cell or protected markers.
    #                2) Place a wall/fire cell at (row, col) and redraw it.
    #                3) If (row, col) sits on the remaining path, pause animation,
    #                log the dynamic alert in AI Advisor, and schedule re-routing.
    def _handle_live_fire_click(self, row: int, col: int) -> None:
        result = self._animation_result
        if result is None:
            return
        if (row, col) == self._active_agent_pos:
            return
        if not self.model.set_wall(row, col, True):
            return

        self._redraw_cell(row, col)
        self._update_status_labels()

        remaining_path = result.path[self._animation_path_index :]
        if (row, col) not in remaining_path:
            return

        current_pos = (
            self._active_agent_pos
            if self._active_agent_pos is not None
            else self.model.start_pos
        )
        if self._animation_job is not None:
            self.canvas.after_cancel(self._animation_job)
            self._animation_job = None
        if self._reroute_job is not None:
            self.canvas.after_cancel(self._reroute_job)
            self._reroute_job = None
        self._animation_result = None

        self._set_status_text("Re-routing...", MidnightTheme.STATUS_WARN)
        self.var_status_message.set(
            f"Dynamic obstacle detected — re-routing from {current_pos}"
        )
        self._set_advisor_text(
            f"[ALERT] Dynamic obstacle detected — re-routing from {current_pos}...\n"
            f"Blocked cell: ({row}, {col}). Computing alternate rescue route..."
        )
        self._reroute_job = self.canvas.after(
            220, partial(self._execute_dynamic_reroute, current_pos)
        )

    # What it does : Computes an alternate route from current_pos after live fire drops.
    # Inputs       : current_pos - (row, col) where the rescue agent paused.
    # Returns      : Nothing.
    # Steps        : 1) Clear old visited/frontier marks while keeping the already-driven
    #                prefix highlighted. 2) Build remaining Medkit and Victim targets.
    #                3) Call csp_validator.reroute_from_position(...). 4) Refresh AI
    #                Advisor log and animate the alternate route (or report blockage).
    def _execute_dynamic_reroute(self, current_pos: Tuple[int, int]) -> None:
        self._reroute_job = None
        self.model.reset_search_state()
        for pr, pc in self._traversed_prefix:
            self.model.grid[pr][pc].is_path = True
        self._redraw_all_cells()

        remaining_medkit = (
            None if self._mission_medkit_done else self.model.medkit_pos
        )
        remaining_victims: List[Tuple[int, int]] = []
        for victim_pos in self.model.victim_positions:
            if victim_pos not in self._mission_victims_done:
                remaining_victims.append(victim_pos)

        rerouted = self.csp_validator.reroute_from_position(
            current_pos=current_pos,
            already_spent_cost=self._traversed_cost,
            remaining_medkit=remaining_medkit,
            remaining_victims=remaining_victims,
            algorithm=self.var_algorithm.get(),
            heuristic_name=self.var_heuristic.get(),
            allow_diagonal=self.var_allow_diagonal.get(),
            max_depth=DEFAULT_IDS_MAX_DEPTH,
            battery_budget=self._get_effective_battery_budget(),
            safe_buffer=self.var_safe_buffer.get(),
            optimizer_name=self.var_optimizer.get(),
        )
        self._last_csp_result = rerouted
        self.on_check_ai_advice()
        self._start_animation(rerouted.search_result, reset_mission_progress=False)

    # What it does : Starts animating a search result on the canvas.
    # Inputs       : result - the SearchResult to display; reset_mission_progress -
    #                True on fresh runs, False when continuing after dynamic re-route.
    # Returns      : Nothing.
    # Steps        : 1) Reset traversed prefix/targets if reset_mission_progress is True.
    #                2) Remember result and reset animation counters.
    #                3) Draw immediately if Instant speed, else schedule canvas.after.
    def _start_animation(
        self, result: SearchResult, reset_mission_progress: bool = True
    ) -> None:
        if reset_mission_progress:
            self._traversed_prefix = []
            self._traversed_cost = 0.0
            self._mission_medkit_done = False
            self._mission_victims_done = set()
            self._active_agent_pos = None

        self._animation_result = result
        self._animation_visited_index = 0
        self._animation_path_index = 0

        delay_ms, _cells_per_tick = SPEED_SETTINGS[self.var_speed.get()]
        if delay_ms == 0:
            self._draw_result_instantly(result)
            return
        self._animation_job = self.canvas.after(delay_ms, self._animation_tick)

    # What it does : One animation step: reveals explored cells, then advances agent along path.
    # Inputs       : None (reads the animation counters and the speed slider).
    # Returns      : Nothing.
    # Steps        : 1) Read speed delay and batch size. 2) Reveal explored cells
    #                while visited_order remains. 3) Advance one path step at a
    #                time, updating traversed prefix, cost, Medkit/Victim progress
    #                and the moving agent marker. 4) Finish when complete.
    def _animation_tick(self) -> None:
        self._animation_job = None
        result = self._animation_result
        if result is None:
            return

        delay_ms, cells_per_tick = SPEED_SETTINGS[self.var_speed.get()]
        if delay_ms == 0:
            self._draw_result_instantly(result)
            return

        next_delay_ms = delay_ms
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
            self._record_agent_step((path_row, path_col))
            self.model.grid[path_row][path_col].is_path = True
            self._redraw_cell(path_row, path_col)
            self._active_agent_pos = (path_row, path_col)
            self._position_agent_badge()
            self._animation_path_index += 1
            next_delay_ms = max(delay_ms, min(140, delay_ms * 3))
        else:
            self._finish_animation(result)
            return

        self._animation_job = self.canvas.after(next_delay_ms, self._animation_tick)

    # What it does : Records one cell stepped onto by the animating agent for live re-routing.
    # Inputs       : pos - (row, col) just entered by the rescue agent.
    # Returns      : Nothing.
    # Steps        : 1) Append pos to _traversed_prefix if not a duplicate repeat,
    #                and add the step's terrain (and diagonal) cost to _traversed_cost.
    #                2) Mark Medkit or any Victim reached at pos as completed.
    def _record_agent_step(self, pos: Tuple[int, int]) -> None:
        if not self._traversed_prefix:
            self._traversed_prefix.append(pos)
        elif self._traversed_prefix[-1] != pos:
            prev_row, prev_col = self._traversed_prefix[-1]
            curr_row, curr_col = pos
            step_cost = float(self.model.grid[curr_row][curr_col].cost)
            if prev_row != curr_row and prev_col != curr_col:
                step_cost = step_cost * DIAGONAL_COST_FACTOR
            self._traversed_cost += step_cost
            self._traversed_prefix.append(pos)

        if self.model.medkit_pos == pos:
            self._mission_medkit_done = True
        if pos in self.model.victim_positions:
            self._mission_victims_done.add(pos)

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
            self._record_agent_step((path_row, path_col))
            self.model.grid[path_row][path_col].is_path = True

        self._redraw_all_cells()
        self._finish_animation(result)

    # What it does : Ends the animation, hides the agent marker, shows metrics and refreshes advice.
    # Inputs       : result - the finished SearchResult.
    # Returns      : Nothing.
    # Steps        : 1) Forget animation state and hide the moving agent marker.
    #                2) Fill the metrics panel including CSP Status and Remaining Battery.
    #                3) Automatically run the Expert System to update the AI Advisor log.
    def _finish_animation(self, result: SearchResult) -> None:
        self._animation_job = None
        self._animation_result = None
        self._active_agent_pos = None
        self._position_agent_badge()
        self._show_final_metrics(result, self._last_csp_result)
        self.on_check_ai_advice()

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

    # What it does : Sets the CSP Status text and color in the metrics panel.
    # Inputs       : csp_text ("PASS", "FAIL", or "Idle") and color.
    # Returns      : Nothing.
    # Steps        : 1) Set var_metric_csp. 2) Recolor metric_csp_label.
    def _set_csp_text(self, csp_text: str, color: str) -> None:
        self.var_metric_csp.set(csp_text)
        if self.metric_csp_label is not None:
            self.metric_csp_label.configure(fg=color)

    # What it does : Puts the metrics panel into its empty "Idle" state.
    # Inputs       : None.
    # Returns      : Nothing.
    # Steps        : 1) Set metrics to "--", Status and CSP Status to Idle.
    #                2) Set Remaining Battery to current budget or Unlimited.
    #                3) Set the short status message.
    def _reset_metrics_panel(self) -> None:
        self.var_metric_algorithm.set("--")
        self._set_status_text("Idle", MidnightTheme.TEXT_MUTED)
        self._set_csp_text("Idle", MidnightTheme.TEXT_MUTED)
        budget = self._get_effective_battery_budget()
        if budget is None:
            self.var_metric_battery.set("Unlimited")
        else:
            self.var_metric_battery.set(self._format_cost(budget))
        self.var_metric_nodes.set("--")
        self.var_metric_cost.set("--")
        self.var_metric_length.set("--")
        self.var_metric_time.set("--")
        self.var_metric_frontier.set("--")
        self.var_status_message.set("Pick an algorithm and press Run Search.")

    # What it does : Shows a "Searching..." state while the animation runs.
    # Inputs       : algorithm, heuristic_name and allow_diagonal.
    # Returns      : Nothing.
    # Steps        : 1) Show the active algorithm name. 2) Show Searching status
    #                and Checking CSP status. 3) Start Nodes Explored at 0.
    def _show_running_metrics(
        self, algorithm: str, heuristic_name: str, allow_diagonal: bool
    ) -> None:
        self.var_metric_algorithm.set(
            self._describe_algorithm(algorithm, heuristic_name, allow_diagonal)
        )
        self._set_status_text("Searching...", MidnightTheme.ACCENT_CYAN)
        self._set_csp_text("Checking...", MidnightTheme.ACCENT_CYAN)
        self.var_metric_battery.set("--")
        self.var_metric_nodes.set("0")
        self.var_metric_cost.set("--")
        self.var_metric_length.set("--")
        self.var_metric_time.set("--")
        self.var_metric_frontier.set("--")
        self.var_status_message.set("Animating the search...")

    # What it does : Fills the metrics panel with the final search and CSP numbers.
    # Inputs       : result - finished SearchResult; csp_result - optional CSPResult.
    # Returns      : Nothing.
    # Steps        : 1) Color and set Search Status. 2) Show nodes explored, time
    #                and peak frontier. 3) Show cost and length when path found.
    #                4) Show CSP Status (PASS / FAIL) and Remaining Battery.
    def _show_final_metrics(
        self, result: SearchResult, csp_result: Optional[CSPResult] = None
    ) -> None:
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
            if csp_result is not None:
                self.var_metric_cost.set(self._format_cost(csp_result.required_cost))
            else:
                self.var_metric_cost.set(self._format_cost(result.total_cost))
            if len(self._traversed_prefix) > 1 and (
                csp_result is not None and csp_result.dynamic_hazard_active
            ):
                total_steps = max(0, len(self._traversed_prefix) - 1)
            else:
                total_steps = result.path_length
            self.var_metric_length.set(str(total_steps))
        else:
            self.var_metric_cost.set("--")
            self.var_metric_length.set("--")

        if csp_result is not None:
            if csp_result.is_valid:
                self._set_csp_text(CSP_STATUS_PASS, MidnightTheme.STATUS_GOOD)
            else:
                self._set_csp_text(CSP_STATUS_FAIL, MidnightTheme.STATUS_BAD)

            if csp_result.battery_unlimited:
                self.var_metric_battery.set("Unlimited")
            elif result.found:
                rem = csp_result.remaining_battery
                if rem < -1e-9:
                    shortage = -rem
                    self.var_metric_battery.set(
                        f"-{self._format_cost(shortage)} (Short)"
                    )
                else:
                    self.var_metric_battery.set(
                        f"{self._format_cost(rem)} / {self._format_cost(csp_result.battery_budget)}"
                    )
            else:
                self.var_metric_battery.set(self._format_cost(csp_result.battery_budget))

            self.var_status_message.set(csp_result.summary)
        else:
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
            MODE_MEDKIT: MidnightTheme.CELL_MEDKIT,
            MODE_VICTIM: MidnightTheme.CELL_VICTIM,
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
    # Steps        : 1) Read Start, Goal, Medkit and Victim counts. 2) Count walls
    #                and each terrain. 3) Store them in the legend variables.
    def _update_status_labels(self) -> None:
        sr, sc = self.model.start_pos
        gr, gc = self.model.goal_pos
        walls = self.model.count_walls()
        total = self.model.rows * self.model.cols
        density_pct = (walls / total) * 100.0

        self.var_start_pos.set(f"({sr}, {sc})")
        self.var_goal_pos.set(f"({gr}, {gc})")
        if self.model.medkit_pos is not None:
            mr, mc = self.model.medkit_pos
            self.var_medkit_pos.set(f"({mr}, {mc})")
        else:
            self.var_medkit_pos.set("None")
        self.var_victim_stats.set(f"{len(self.model.victim_positions)} / {MAX_VICTIMS}")
        self.var_wall_stats.set(f"{walls} ({density_pct:.1f}%)")
        self.var_road_stats.set(f"{self.model.count_terrain(TERRAIN_ROAD)} cells")
        self.var_rubble_stats.set(f"{self.model.count_terrain(TERRAIN_RUBBLE)} cells")
        self.var_flood_stats.set(f"{self.model.count_terrain(TERRAIN_FLOOD)} cells")

    # What it does : Updates the footer with the cell under the mouse.
    # Inputs       : coords - (row, col) or None when the mouse is outside the grid.
    # Returns      : Nothing.
    # Steps        : 1) If no cell, show "Outside Grid". 2) Otherwise describe the
    #                cell (Start, Goal, Medkit, Victim, Wall, or terrain with cost).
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
        elif cell.is_medkit:
            cell_desc = f"Medkit Depot (Pickup, {TERRAIN_LABELS[cell.terrain]} Cost: {cell.cost})"
        elif cell.is_victim:
            victim_num = self.model.victim_positions.index((r, c)) + 1
            cell_desc = f"Victim V{victim_num} ({TERRAIN_LABELS[cell.terrain]} Cost: {cell.cost})"
        elif cell.is_wall:
            cell_desc = "Fire / Collapsed Wall (Blocked)"
        else:
            cell_desc = f"{TERRAIN_LABELS[cell.terrain]} (Cost: {cell.cost})"

        self.var_footer_cursor.set(f"Cursor: Row {r:02d}, Col {c:02d}  |  Cell: {cell_desc}")


# ==============================================================================
# 10. ENTRY POINT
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


# What it does : Starts the AegisRoute AI Phase 4 application.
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
