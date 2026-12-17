"""
================================================================================
Project Title : AegisRoute AI — Intelligent Disaster Rescue & Autonomous
                Emergency Navigation System
Course        : CSC262 Artificial Intelligence Lab (COMSATS Lahore)
Group Leader  : [Leader Name] | SP25-BCS-009
Member 2      : [Member 2 Name | Reg No]
Member 3      : [Member 3 Name | Reg No]
Phase         : Phase 1 — Core Grid Model, Recursive Backtracking Maze
                Generator, and Dark "Midnight" Tkinter GUI
================================================================================
"""

from __future__ import annotations

import ctypes
import math
import random
import tkinter as tk
from typing import Dict, List, Optional, Tuple


# ==============================================================================
# 1. CONSTANTS & MIDNIGHT THEME PALETTE (Inspired by legacy-java UIConstants)
# ==============================================================================

DEFAULT_ROWS: int = 25
DEFAULT_COLS: int = 35
DEFAULT_CELL_SIZE: int = 22

TERRAIN_ROAD: str = "road"
TERRAIN_COSTS: Dict[str, int] = {
    TERRAIN_ROAD: 1,
}

MODE_WALL: str = "WALL"
MODE_START: str = "START"
MODE_GOAL: str = "GOAL"

MODE_LABELS: Dict[str, str] = {
    MODE_WALL: "Draw / Erase Walls",
    MODE_START: "Move Start (Rescue)",
    MODE_GOAL: "Move Goal (Hospital)",
}


class MidnightTheme:
    """Dark 'Midnight' color palette ported from legacy-java main.css & UIConstants."""

    BG_PRIMARY = "#0f172a"       # Slate 900 - Main container & grid gap
    BG_SURFACE = "#1e293b"       # Slate 800 - Toolbar, sidebar, footer
    BG_CARD = "#273549"          # Elevated slate card inside sidebar
    BG_CARD_INNER = "#334155"    # Slate 700 - Interactive chips / swatches

    BORDER_SUBTLE = "#334155"    # Slate 700
    BORDER_STRONG = "#475569"    # Slate 600

    CELL_ROAD = "#334155"        # Slate 700 - Clear Road (cost=1)
    CELL_ROAD_OUTLINE = "#1e293b"
    CELL_WALL = "#020617"        # Slate 950 - Wall / Fire
    CELL_WALL_OUTLINE = "#1e293b"
    CELL_START = "#22c55e"       # Green 500 - Start (Ambulance / Rescue)
    CELL_GOAL = "#ef4444"        # Red 500   - Goal (Hospital)
    CELL_VISITED = "#38bdf8"     # Sky 400   - Reserved for Phase 2 search
    CELL_PATH = "#f59e0b"        # Amber 500 - Reserved for Phase 2 path
    CELL_WEIGHT = "#6366f1"      # Indigo 500 - Reserved for Phase 2 weights
    CELL_HOVER = "#475569"       # Slate 600 - Subtle hover feedback on road

    ACCENT_PRIMARY = "#3b82f6"   # Blue 500
    ACCENT_PRIMARY_HOVER = "#2563eb"
    ACCENT_CYAN = "#38bdf8"      # Sky 400
    ACCENT_AMBER = "#f59e0b"     # Amber 500

    BTN_SECONDARY = "#334155"
    BTN_SECONDARY_HOVER = "#475569"
    BTN_DANGER = "#3f222a"
    BTN_DANGER_HOVER = "#7f1d1d"

    TEXT_PRIMARY = "#f8fafc"
    TEXT_SECONDARY = "#cbd5e1"
    TEXT_MUTED = "#94a3b8"
    TEXT_HINT = "#64748b"


# ==============================================================================
# 2. CORE DATA MODEL (Cell / Node & GridModel)
# ==============================================================================


class Cell:
    """Represents a single cell/node in the disaster rescue grid."""

    def __init__(self, row: int, col: int, terrain: str = TERRAIN_ROAD) -> None:
        self.row: int = row
        self.col: int = col

        # Terrain & traversal cost (extensible in Phase 2 for Rubble/Flood)
        self.terrain: str = terrain
        self.cost: int = TERRAIN_COSTS.get(terrain, 1)

        # Grid state flags
        self.is_wall: bool = False
        self.is_start: bool = False
        self.is_goal: bool = False
        self.is_visited: bool = False
        self.is_path: bool = False
        self.is_frontier: bool = False

        # Search algorithm scores & parent pointer
        self.g_score: float = math.inf
        self.h_score: float = 0.0
        self.parent: Optional[Cell] = None

    @property
    def f_score(self) -> float:
        """Total estimated cost f(n) = g(n) + h(n) for informed search."""
        return self.g_score + self.h_score

    @property
    def coords(self) -> Tuple[int, int]:
        """Return (row, col) coordinates."""
        return (self.row, self.col)

    @property
    def is_passable(self) -> bool:
        """Return True if the cell is not blocked by a wall/fire."""
        return not self.is_wall

    def set_terrain(self, terrain: str) -> None:
        """Update cell terrain and synchronize its traversal cost."""
        if terrain not in TERRAIN_COSTS:
            raise ValueError(f"Unsupported terrain type: {terrain!r}")
        self.terrain = terrain
        self.cost = TERRAIN_COSTS[terrain]

    def reset(self) -> None:
        """Reset transient search state while preserving walls, start, goal, and terrain."""
        self.is_visited = False
        self.is_path = False
        self.is_frontier = False
        self.g_score = math.inf
        self.h_score = 0.0
        self.parent = None

    def full_reset(self) -> None:
        """Restore the cell to a clean default Clear Road state."""
        self.reset()
        self.is_wall = False
        self.is_start = False
        self.is_goal = False
        self.terrain = TERRAIN_ROAD
        self.cost = TERRAIN_COSTS[TERRAIN_ROAD]

    def __eq__(self, other: object) -> bool:
        if self is other:
            return True
        if not isinstance(other, Cell):
            return False
        return self.row == other.row and self.col == other.col

    def __hash__(self) -> int:
        return hash((self.row, self.col))

    def __lt__(self, other: Cell) -> bool:
        return (self.row, self.col) < (other.row, other.col)

    def __repr__(self) -> str:
        return (
            f"Cell(row={self.row}, col={self.col}, terrain={self.terrain!r}, "
            f"wall={self.is_wall}, start={self.is_start}, goal={self.is_goal})"
        )


# Preserve legacy Java naming familiarity as an alias
Node = Cell


class GridModel:
    """Pure 2D grid model managing cells, endpoints, walls, and neighbor queries."""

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

    @property
    def start_cell(self) -> Cell:
        """Return the current Start (Ambulance/Rescue) cell."""
        r, c = self.start_pos
        return self.grid[r][c]

    @property
    def goal_cell(self) -> Cell:
        """Return the current Goal (Hospital) cell."""
        r, c = self.goal_pos
        return self.grid[r][c]

    def in_bounds(self, row: int, col: int) -> bool:
        """Check whether (row, col) lies within grid boundaries."""
        return 0 <= row < self.rows and 0 <= col < self.cols

    def get_cell(self, row: int, col: int) -> Optional[Cell]:
        """Return the Cell at (row, col), or None if out of bounds."""
        if not self.in_bounds(row, col):
            return None
        return self.grid[row][col]

    def _apply_endpoints(
        self, start_pos: Tuple[int, int], goal_pos: Tuple[int, int]
    ) -> None:
        """Set Start and Goal cell flags at the specified coordinates."""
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

    def set_start(self, row: int, col: int) -> bool:
        """Move Start to (row, col) if valid and not occupied by Goal."""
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

    def set_goal(self, row: int, col: int) -> bool:
        """Move Goal to (row, col) if valid and not occupied by Start."""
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

    def set_wall(self, row: int, col: int, is_wall: bool) -> bool:
        """Draw or erase a wall at (row, col), protecting Start and Goal cells."""
        cell = self.get_cell(row, col)
        if cell is None or cell.is_start or cell.is_goal:
            return False
        if cell.is_wall == is_wall:
            return False
        cell.is_wall = is_wall
        return True

    def get_neighbors(self, cell: Cell, allow_diagonal: bool = False) -> List[Cell]:
        """Return passable neighbor cells (4-way cardinal, or 8-way with diagonals)."""
        neighbors: List[Cell] = []
        cardinal_dirs = ((-1, 0), (1, 0), (0, -1), (0, 1))
        for dr, dc in cardinal_dirs:
            nr, nc = cell.row + dr, cell.col + dc
            if self.in_bounds(nr, nc) and not self.grid[nr][nc].is_wall:
                neighbors.append(self.grid[nr][nc])

        if allow_diagonal:
            diag_dirs = ((-1, -1), (-1, 1), (1, -1), (1, 1))
            for dr, dc in diag_dirs:
                nr, nc = cell.row + dr, cell.col + dc
                if self.in_bounds(nr, nc) and not self.grid[nr][nc].is_wall:
                    neighbors.append(self.grid[nr][nc])

        return neighbors

    def reset_search_state(self) -> None:
        """Reset transient search metadata across all cells."""
        for row in self.grid:
            for cell in row:
                cell.reset()

    def clear_walls(self) -> None:
        """Remove all walls and transient search marks while keeping Start and Goal."""
        for row in self.grid:
            for cell in row:
                cell.reset()
                cell.is_wall = False

    def full_reset(self) -> None:
        """Reset every cell completely and restore default Start and Goal positions."""
        for row in self.grid:
            for cell in row:
                cell.full_reset()
        self._apply_endpoints(self._default_start, self._default_goal)

    def count_walls(self) -> int:
        """Return total number of wall/fire cells on the grid."""
        return sum(1 for row in self.grid for cell in row if cell.is_wall)

    def count_passable(self) -> int:
        """Return total number of passable cells on the grid."""
        return self.rows * self.cols - self.count_walls()

    def obstacle_density(self) -> float:
        """Return fraction of cells blocked by walls (0.0 to 1.0)."""
        total = self.rows * self.cols
        return self.count_walls() / total if total > 0 else 0.0


# ==============================================================================
# 3. MAZE GENERATOR (Recursive Backtracking ported from legacy-java)
# ==============================================================================


class MazeGenerator:
    """Generates solvable mazes using Recursive Backtracking (randomized DFS)."""

    def __init__(self, rng: Optional[random.Random] = None) -> None:
        self._rng: random.Random = rng if rng is not None else random.Random()

    def generate_recursive_backtracking(self, grid_model: GridModel) -> None:
        """
        Port of legacy-java MazeGenerator.generateRecursiveBacktracking:
        1. Fill the grid with walls while preserving Start/Goal endpoints.
        2. Carve passages starting from (1, 1) using step-2 cardinal jumps.
        3. Ensure Start and Goal are passable and connected to the carved maze.
        """
        grid_model.reset_search_state()
        for row in grid_model.grid:
            for cell in row:
                cell.set_terrain(TERRAIN_ROAD)
                cell.is_wall = True

        self._carve_from(grid_model, 1, 1)

        # Preserve Start and Goal and guarantee neither sits in an isolated pocket
        start_cell = grid_model.start_cell
        goal_cell = grid_model.goal_cell
        start_cell.is_wall = False
        goal_cell.is_wall = False

        self._ensure_connected_to_maze(grid_model, start_cell)
        self._ensure_connected_to_maze(grid_model, goal_cell)

    def _carve_from(self, grid_model: GridModel, start_r: int, start_c: int) -> None:
        """Carve maze corridors from (start_r, start_c) using an explicit DFS stack."""
        grid = grid_model.grid
        grid[start_r][start_c].is_wall = False

        # Explicit stack reproduces recursive backtracking without recursion depth limits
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

    @staticmethod
    def _is_valid_carve_target(grid_model: GridModel, r: int, c: int) -> bool:
        """Keep outer border intact (0 < r < rows - 1 and 0 < c < cols - 1)."""
        return 0 < r < grid_model.rows - 1 and 0 < c < grid_model.cols - 1

    def _ensure_connected_to_maze(self, grid_model: GridModel, endpoint: Cell) -> None:
        """
        If an endpoint rests on an even-parity cell or border wall, open a short
        orthogonal passage into the carved spanning tree so the maze stays solvable.
        """
        if grid_model.get_neighbors(endpoint, allow_diagonal=False):
            # Already orthogonally adjacent to at least one open cell; check if that
            # component reaches (1, 1), which is guaranteed to be inside the main maze.
            if self._is_reachable(grid_model, endpoint, grid_model.grid[1][1]):
                return

        # Carve step-by-step orthogonally inward toward (1, 1) until reaching the maze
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

    @staticmethod
    def _is_reachable(grid_model: GridModel, source: Cell, target: Cell) -> bool:
        """Lightweight BFS connectivity check used only to validate maze endpoints."""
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


# ==============================================================================
# 4. TKINTER GUI APPLICATION (AegisRouteApp)
# ==============================================================================


class AegisRouteApp:
    """Midnight-themed Tkinter GUI for AegisRoute AI (Phase 1)."""

    def __init__(self, root: tk.Tk) -> None:
        self.root: tk.Tk = root
        self.model: GridModel = GridModel(DEFAULT_ROWS, DEFAULT_COLS)
        self.maze_generator: MazeGenerator = MazeGenerator()

        self.active_mode: str = MODE_WALL
        self._hover_coords: Optional[Tuple[int, int]] = None

        # Canvas rendering state (cached item IDs for flicker-free incremental updates)
        self._cell_rects: List[List[int]] = []
        self._start_badge_id: Optional[int] = None
        self._goal_badge_id: Optional[int] = None
        self._cell_size: float = float(DEFAULT_CELL_SIZE)
        self._offset_x: float = 0.0
        self._offset_y: float = 0.0

        # Dynamic Tkinter string variables for Sidebar Status & Footer
        self.var_start_pos = tk.StringVar()
        self.var_goal_pos = tk.StringVar()
        self.var_wall_stats = tk.StringVar()
        self.var_road_stats = tk.StringVar()
        self.var_footer_cursor = tk.StringVar(
            value="Cursor: Row --, Col --  |  Move pointer over grid"
        )
        self.var_footer_mode = tk.StringVar(
            value=f"Active Mode: {MODE_LABELS[MODE_WALL]}"
        )

        self._mode_buttons: Dict[str, tk.Button] = {}

        self._dpi_scale: float = self._detect_dpi_scale()
        self._configure_window()
        self._build_layout()
        self._init_canvas_items()
        self._bind_events()
        self._fit_window_to_content()
        self._refresh_all()

    # ------------------------------------------------------------------
    # Window & Layout Construction
    # ------------------------------------------------------------------

    def _detect_dpi_scale(self) -> float:
        """Compute scale factor relative to standard 96 DPI (Tk scaling 1.333)."""
        try:
            tk_scaling = float(self.root.tk.call("tk", "scaling"))
            return max(1.0, tk_scaling / (96.0 / 72.0))
        except Exception:
            return 1.0

    def _s(self, px: int) -> int:
        """Scale a baseline 96-DPI pixel measurement to the active display DPI."""
        return max(1, int(round(px * self._dpi_scale)))

    def _configure_window(self) -> None:
        self.root.title("AegisRoute AI — Disaster Rescue Grid & Maze Studio")
        self.root.configure(bg=MidnightTheme.BG_PRIMARY)

        screen_w = self.root.winfo_screenwidth()
        screen_h = self.root.winfo_screenheight()
        win_w = min(self._s(1180), int(screen_w * 0.92))
        win_h = min(self._s(700), int(screen_h * 0.88))
        pos_x = max(0, (screen_w - win_w) // 2)
        pos_y = max(0, (screen_h - win_h) // 2)

        self.root.geometry(f"{win_w}x{win_h}+{pos_x}+{pos_y}")
        self.root.minsize(min(self._s(920), int(screen_w * 0.85)), min(self._s(580), int(screen_h * 0.80)))

    def _fit_window_to_content(self) -> None:
        """Ensure initial window height never clips the sidebar or footer at any DPI."""
        self.root.update_idletasks()
        screen_w = self.root.winfo_screenwidth()
        screen_h = self.root.winfo_screenheight()
        req_w = max(self.root.winfo_width(), self.root.winfo_reqwidth())
        req_h = max(self.root.winfo_height(), self.root.winfo_reqheight())

        target_w = min(max(req_w, self._s(1160)), int(screen_w * 0.94))
        target_h = min(max(req_h, self._s(680)), int(screen_h * 0.90))
        pos_x = max(0, (screen_w - target_w) // 2)
        pos_y = max(0, (screen_h - target_h) // 2)
        self.root.geometry(f"{target_w}x{target_h}+{pos_x}+{pos_y}")

    def _build_layout(self) -> None:
        # Row 0: Header, Row 1: Divider, Row 2: Workspace, Row 3: Divider, Row 4: Footer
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

    def _build_workspace(self) -> None:
        # Left / Center Canvas Container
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

        # Right Sidebar
        sidebar_wrapper = tk.Frame(
            self.root,
            bg=MidnightTheme.BG_SURFACE,
            width=self._s(290),
        )
        sidebar_wrapper.grid(row=2, column=1, sticky="ns")
        sidebar_wrapper.pack_propagate(False)

        # Left border between canvas and sidebar
        tk.Frame(
            sidebar_wrapper,
            bg=MidnightTheme.BORDER_SUBTLE,
            width=1,
        ).pack(side="left", fill="y")

        sidebar = tk.Frame(
            sidebar_wrapper,
            bg=MidnightTheme.BG_SURFACE,
            padx=self._s(12),
            pady=self._s(10),
        )
        sidebar.pack(side="left", fill="both", expand=True)

        self._build_mode_card(sidebar)
        self._build_controls_card(sidebar)
        self._build_status_legend_card(sidebar)
        self._build_hints_footer(sidebar)

    def _create_sidebar_card(self, parent: tk.Frame, title: str) -> tk.Frame:
        """Create a styled Midnight card matching main.css .stats-card / .legend-card."""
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

    def _build_mode_card(self, parent: tk.Frame) -> None:
        card = self._create_sidebar_card(parent, "INTERACTION MODE")

        mode_specs = [
            (MODE_WALL, "Draw / Erase Walls", "[1]"),
            (MODE_START, "Move Start (Rescue)", "[2]"),
            (MODE_GOAL, "Move Goal (Hospital)", "[3]"),
        ]

        for idx, (mode_key, label_text, shortcut) in enumerate(mode_specs):
            btn = tk.Button(
                card,
                text=f"{label_text}   {shortcut}",
                font=("Segoe UI", 8, "bold"),
                anchor="w",
                padx=self._s(8),
                pady=self._s(3),
                bd=0,
                relief="flat",
                cursor="hand2",
                command=lambda m=mode_key: self.set_mode(m),
            )
            pad_bottom = 0 if idx == len(mode_specs) - 1 else self._s(3)
            btn.pack(fill="x", pady=(0, pad_bottom))
            self._mode_buttons[mode_key] = btn

    def _build_controls_card(self, parent: tk.Frame) -> None:
        card = self._create_sidebar_card(parent, "GRID CONTROLS")

        btn_maze = tk.Button(
            card,
            text="Generate Maze",
            font=("Segoe UI", 9, "bold"),
            fg=MidnightTheme.TEXT_PRIMARY,
            bg=MidnightTheme.ACCENT_PRIMARY,
            activebackground=MidnightTheme.ACCENT_PRIMARY_HOVER,
            activeforeground=MidnightTheme.TEXT_PRIMARY,
            bd=0,
            relief="flat",
            pady=self._s(5),
            cursor="hand2",
            command=self.on_generate_maze,
        )
        btn_maze.pack(fill="x", pady=(0, self._s(5)))
        self._bind_hover(
            btn_maze, MidnightTheme.ACCENT_PRIMARY, MidnightTheme.ACCENT_PRIMARY_HOVER
        )

        btn_row = tk.Frame(card, bg=MidnightTheme.BG_CARD)
        btn_row.pack(fill="x")
        btn_row.grid_columnconfigure(0, weight=1)
        btn_row.grid_columnconfigure(1, weight=1)

        btn_clear = tk.Button(
            btn_row,
            text="Clear Walls",
            font=("Segoe UI", 8, "bold"),
            fg=MidnightTheme.TEXT_SECONDARY,
            bg=MidnightTheme.BTN_SECONDARY,
            activebackground=MidnightTheme.BTN_SECONDARY_HOVER,
            activeforeground=MidnightTheme.TEXT_PRIMARY,
            bd=0,
            relief="flat",
            pady=self._s(4),
            cursor="hand2",
            command=self.on_clear_walls,
        )
        btn_clear.grid(row=0, column=0, sticky="ew", padx=(0, self._s(4)))
        self._bind_hover(
            btn_clear, MidnightTheme.BTN_SECONDARY, MidnightTheme.BTN_SECONDARY_HOVER
        )

        btn_reset = tk.Button(
            btn_row,
            text="Full Reset",
            font=("Segoe UI", 8, "bold"),
            fg=MidnightTheme.TEXT_SECONDARY,
            bg=MidnightTheme.BTN_DANGER,
            activebackground=MidnightTheme.BTN_DANGER_HOVER,
            activeforeground=MidnightTheme.TEXT_PRIMARY,
            bd=0,
            relief="flat",
            pady=self._s(4),
            cursor="hand2",
            command=self.on_full_reset,
        )
        btn_reset.grid(row=0, column=1, sticky="ew", padx=(self._s(4), 0))
        self._bind_hover(
            btn_reset, MidnightTheme.BTN_DANGER, MidnightTheme.BTN_DANGER_HOVER
        )

    def _build_status_legend_card(self, parent: tk.Frame) -> None:
        card = self._create_sidebar_card(parent, "STATUS & LEGEND")

        rows = [
            (
                MidnightTheme.CELL_START,
                MidnightTheme.CELL_START,
                "S",
                "Start (Ambulance / Rescue)",
                self.var_start_pos,
                MidnightTheme.CELL_START,
            ),
            (
                MidnightTheme.CELL_GOAL,
                MidnightTheme.CELL_GOAL,
                "G",
                "Goal (Hospital)",
                self.var_goal_pos,
                MidnightTheme.CELL_GOAL,
            ),
            (
                MidnightTheme.CELL_WALL,
                MidnightTheme.BORDER_STRONG,
                "",
                "Wall / Fire (Blocked)",
                self.var_wall_stats,
                MidnightTheme.TEXT_PRIMARY,
            ),
            (
                MidnightTheme.CELL_ROAD,
                MidnightTheme.BORDER_STRONG,
                "",
                "Clear Road (Cost: 1)",
                self.var_road_stats,
                MidnightTheme.TEXT_SECONDARY,
            ),
        ]

        for idx, (fill_hex, border_hex, badge_char, desc, var, val_color) in enumerate(rows):
            row = tk.Frame(card, bg=MidnightTheme.BG_CARD)
            pad_bottom = 0 if idx == len(rows) - 1 else self._s(4)
            row.pack(fill="x", pady=(0, pad_bottom))

            swatch = tk.Label(
                row,
                text=badge_char,
                font=("Segoe UI", 8, "bold"),
                fg=MidnightTheme.TEXT_PRIMARY,
                bg=fill_hex,
                width=2,
                height=1,
                highlightbackground=border_hex,
                highlightthickness=1,
            )
            swatch.pack(side="left", padx=(0, self._s(8)))

            tk.Label(
                row,
                text=desc,
                font=("Segoe UI", 8),
                fg=MidnightTheme.TEXT_SECONDARY,
                bg=MidnightTheme.BG_CARD,
            ).pack(side="left", anchor="w")

            tk.Label(
                row,
                textvariable=var,
                font=("Consolas", 8, "bold"),
                fg=val_color,
                bg=MidnightTheme.BG_CARD,
            ).pack(side="right", anchor="e")

    def _build_hints_footer(self, parent: tk.Frame) -> None:
        hints = tk.Frame(parent, bg=MidnightTheme.BG_SURFACE)
        hints.pack(side="bottom", fill="x", pady=(2, 0))

        hint_lines = [
            "Left Drag: Apply Mode  |  Right Drag: Erase Wall",
            "Keys: [1] Walls  [2] Start  [3] Goal  [M] Maze",
        ]
        for line in hint_lines:
            tk.Label(
                hints,
                text=line,
                font=("Segoe UI", 7),
                fg=MidnightTheme.TEXT_HINT,
                bg=MidnightTheme.BG_SURFACE,
            ).pack(anchor="center")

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

    @staticmethod
    def _bind_hover(widget: tk.Button, normal_bg: str, hover_bg: str) -> None:
        widget.bind("<Enter>", lambda _e: widget.configure(bg=hover_bg))
        widget.bind("<Leave>", lambda _e: widget.configure(bg=normal_bg))

    # ------------------------------------------------------------------
    # Canvas Initialization & Rendering
    # ------------------------------------------------------------------

    def _init_canvas_items(self) -> None:
        """Pre-create all grid rectangles and endpoint badges for smooth rendering."""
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

    def _layout_canvas_geometry(self) -> None:
        """Compute centered square cell sizes fitting the current canvas dimensions."""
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

    def _position_endpoint_badges(self) -> None:
        """Center 'S' and 'G' badges over the current Start and Goal cells."""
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

    def _cell_colors(self, cell: Cell) -> Tuple[str, str]:
        """Determine (fill, outline) colors for a cell based on its state."""
        if cell.is_start:
            return (MidnightTheme.CELL_START, MidnightTheme.CELL_START)
        if cell.is_goal:
            return (MidnightTheme.CELL_GOAL, MidnightTheme.CELL_GOAL)
        if cell.is_path:
            return (MidnightTheme.CELL_PATH, MidnightTheme.CELL_PATH)
        if cell.is_visited:
            return (MidnightTheme.CELL_VISITED, MidnightTheme.CELL_ROAD_OUTLINE)
        if cell.is_wall:
            return (MidnightTheme.CELL_WALL, MidnightTheme.CELL_WALL_OUTLINE)
        if cell.cost > 1:
            return (MidnightTheme.CELL_WEIGHT, MidnightTheme.CELL_ROAD_OUTLINE)

        if self._hover_coords == (cell.row, cell.col):
            return (MidnightTheme.CELL_HOVER, MidnightTheme.BORDER_STRONG)
        return (MidnightTheme.CELL_ROAD, MidnightTheme.CELL_ROAD_OUTLINE)

    def _redraw_cell(self, row: int, col: int) -> None:
        """Update visual styling of a single cell rectangle."""
        cell = self.model.get_cell(row, col)
        if cell is None:
            return
        fill, outline = self._cell_colors(cell)
        self.canvas.itemconfigure(
            self._cell_rects[row][col], fill=fill, outline=outline
        )

    def _redraw_all_cells(self) -> None:
        """Synchronize all canvas cell colors and endpoint badges with GridModel."""
        for r in range(self.model.rows):
            for c in range(self.model.cols):
                self._redraw_cell(r, c)
        self._position_endpoint_badges()

    def _refresh_all(self) -> None:
        """Refresh grid drawing, sidebar stats, mode buttons, and footer."""
        self._redraw_all_cells()
        self._update_status_labels()
        self._update_mode_buttons()
        self._update_footer_cursor(self._hover_coords)

    # ------------------------------------------------------------------
    # Event Binding & Interaction Handlers
    # ------------------------------------------------------------------

    def _bind_events(self) -> None:
        self.canvas.bind("<Configure>", lambda _e: self._layout_canvas_geometry())
        self.canvas.bind("<Button-1>", self._on_left_press)
        self.canvas.bind("<B1-Motion>", self._on_left_press)
        self.canvas.bind("<Button-3>", self._on_right_press)
        self.canvas.bind("<B3-Motion>", self._on_right_press)
        self.canvas.bind("<Motion>", self._on_mouse_move)
        self.canvas.bind("<Leave>", self._on_mouse_leave)

        # Keyboard shortcuts for fast interaction
        self.root.bind("1", lambda _e: self.set_mode(MODE_WALL))
        self.root.bind("2", lambda _e: self.set_mode(MODE_START))
        self.root.bind("3", lambda _e: self.set_mode(MODE_GOAL))
        self.root.bind("m", lambda _e: self.on_generate_maze())
        self.root.bind("M", lambda _e: self.on_generate_maze())

    def _pixel_to_cell(self, x: float, y: float) -> Optional[Tuple[int, int]]:
        """Convert canvas pixel coordinates to (row, col), or None if outside grid."""
        if self._cell_size <= 0:
            return None
        col = int(math.floor((x - self._offset_x) / self._cell_size))
        row = int(math.floor((y - self._offset_y) / self._cell_size))
        if self.model.in_bounds(row, col):
            return (row, col)
        return None

    def _on_left_press(self, event: tk.Event) -> None:
        coords = self._pixel_to_cell(event.x, event.y)
        if coords is None:
            return
        r, c = coords
        self._set_hover(coords)

        if self.active_mode == MODE_WALL:
            if self.model.set_wall(r, c, True):
                self._redraw_cell(r, c)
                self._update_status_labels()
        elif self.active_mode == MODE_START:
            old_r, old_c = self.model.start_pos
            if self.model.set_start(r, c):
                self._redraw_cell(old_r, old_c)
                self._redraw_cell(r, c)
                self._position_endpoint_badges()
                self._update_status_labels()
        elif self.active_mode == MODE_GOAL:
            old_r, old_c = self.model.goal_pos
            if self.model.set_goal(r, c):
                self._redraw_cell(old_r, old_c)
                self._redraw_cell(r, c)
                self._position_endpoint_badges()
                self._update_status_labels()

        self._update_footer_cursor(coords)

    def _on_right_press(self, event: tk.Event) -> None:
        coords = self._pixel_to_cell(event.x, event.y)
        if coords is None:
            return
        r, c = coords
        self._set_hover(coords)

        if self.model.set_wall(r, c, False):
            self._redraw_cell(r, c)
            self._update_status_labels()
        self._update_footer_cursor(coords)

    def _on_mouse_move(self, event: tk.Event) -> None:
        coords = self._pixel_to_cell(event.x, event.y)
        self._set_hover(coords)
        self._update_footer_cursor(coords)

    def _on_mouse_leave(self, _event: tk.Event) -> None:
        self._set_hover(None)
        self._update_footer_cursor(None)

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
    # Sidebar Actions & UI Synchronization
    # ------------------------------------------------------------------

    def set_mode(self, mode: str) -> None:
        """Switch active canvas interaction mode."""
        if mode not in MODE_LABELS:
            return
        self.active_mode = mode
        self._update_mode_buttons()
        self.var_footer_mode.set(f"Active Mode: {MODE_LABELS[mode]}")

    def on_generate_maze(self) -> None:
        """Generate a Recursive Backtracking maze while keeping Start & Goal valid."""
        self.maze_generator.generate_recursive_backtracking(self.model)
        self._refresh_all()

    def on_clear_walls(self) -> None:
        """Clear all walls from the grid while preserving Start & Goal."""
        self.model.clear_walls()
        self._refresh_all()

    def on_full_reset(self) -> None:
        """Reset all cells, restore default endpoints, and return to wall drawing mode."""
        self.model.full_reset()
        self.set_mode(MODE_WALL)
        self._refresh_all()

    def _update_mode_buttons(self) -> None:
        active_colors = {
            MODE_WALL: MidnightTheme.ACCENT_PRIMARY,
            MODE_START: MidnightTheme.CELL_START,
            MODE_GOAL: MidnightTheme.CELL_GOAL,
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

    def _update_status_labels(self) -> None:
        sr, sc = self.model.start_pos
        gr, gc = self.model.goal_pos
        walls = self.model.count_walls()
        total = self.model.rows * self.model.cols
        roads = total - walls
        density_pct = (walls / total) * 100.0

        self.var_start_pos.set(f"({sr}, {sc})")
        self.var_goal_pos.set(f"({gr}, {gc})")
        self.var_wall_stats.set(f"{walls} ({density_pct:.1f}%)")
        self.var_road_stats.set(f"{roads} cells")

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
            cell_desc = "Wall / Fire (Blocked)"
        else:
            cell_desc = f"Clear Road (Cost: {cell.cost})"

        self.var_footer_cursor.set(f"Cursor: Row {r:02d}, Col {c:02d}  |  Cell: {cell_desc}")


# ==============================================================================
# 5. ENTRY POINT
# ==============================================================================


def _enable_windows_dpi_awareness() -> None:
    """Improve font and canvas crispness on high-DPI Windows displays."""
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except Exception:
        pass


def main() -> None:
    """Launch the AegisRoute AI Phase 1 application."""
    _enable_windows_dpi_awareness()
    root = tk.Tk()
    AegisRouteApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
