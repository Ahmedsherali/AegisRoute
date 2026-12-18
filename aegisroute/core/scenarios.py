"""Built-in deterministic CSC262 test cases and weighted terrain scenario generator."""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Optional, Tuple

from aegisroute.core.models import (
    ALGORITHM_ASTAR,
    DEFAULT_BATTERY_BUDGET,
    HEURISTIC_MANHATTAN,
    OPTIMIZER_GA,
    TERRAIN_FLOOD,
    TERRAIN_ROAD,
    TERRAIN_RUBBLE,
    TEST_CASE_BLOCKED,
    TEST_CASE_EASY,
    TEST_CASE_FLOOD_TRAP,
    TEST_CASE_LOW_BATTERY,
    TEST_CASE_MULTI_VICTIM,
    TEST_CASE_NAMES,
    GridModel,
)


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
