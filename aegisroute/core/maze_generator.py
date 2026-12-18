"""Recursive Backtracking (randomized DFS) solvable maze generator."""

from __future__ import annotations

import random
from typing import List, Optional, Tuple

from aegisroute.core.models import TERRAIN_ROAD, Cell, GridModel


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
