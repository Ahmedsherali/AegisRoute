"""Knowledge base: live grid fact extraction and 12 IF-THEN rule definitions."""

from __future__ import annotations

import math
from typing import Callable, Dict, List, Optional, Tuple

from aegisroute.core.models import (
    ALGORITHM_ASTAR,
    ALGORITHM_BFS,
    ALGORITHM_DFS,
    ALGORITHM_IDS,
    OPTIMIZER_GA,
    TERRAIN_FLOOD,
    TERRAIN_RUBBLE,
    GridModel,
)
from aegisroute.csp.validator import CSPResult

RuleFunction = Callable[[Dict[str, object], set], Tuple[Optional[str], str]]


# What it does : Collects live facts from the grid, settings and optional CSPResult.
# Inputs       : grid_model, selected_algorithm, heuristic_name, allow_diagonal,
#                safe_buffer, battery_budget, optional csp_result and optimizer_name.
# Returns      : A dictionary of named facts for the rule engine.
# Steps        : 1) Count rubble, flood, victims and wall density on the grid.
#                2) Record active settings (medkit, safe buffer, diagonals,
#                battery budget, optimizer). 3) Copy search, optimization and
#                dynamic re-routing outcomes if a CSPResult is provided.
def extract_grid_facts(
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

    battery_limited = (battery_budget is not None) and (
        not math.isinf(battery_budget)
    )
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
            facts["optimization_summary"] = (
                csp_result.optimization_result.comparison_summary
            )
        if battery_limited and search_res.found:
            facts["battery_shortage"] = csp_result.remaining_battery < -1e-9
            if not facts["battery_shortage"] and budget_value > 0:
                facts["battery_tight"] = csp_result.remaining_battery <= (
                    0.20 * budget_value
                )

    return facts


# What it does : Rule R1 — Weighted terrain makes cost-aware search necessary.
# Inputs       : facts dict and set of already-fired rule IDs.
# Returns      : ("R1", message) if triggered, else (None, "").
# Steps        : 1) Check if rubble or flood cells exist. 2) Assert derived facts
#                needs_cost_aware_search=True and recommended_algorithm="A*".
#                3) Return an explanation recommending A* or UCS.
def rule_r1_weighted_terrain(
    facts: Dict[str, object], fired_set: set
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
def rule_r2_unweighted_open(
    facts: Dict[str, object], fired_set: set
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
def rule_r3_dense_obstacles(
    facts: Dict[str, object], fired_set: set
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
def rule_r4_uninformed_on_weights(
    facts: Dict[str, object], fired_set: set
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
def rule_r5_diagonal_admissibility(
    facts: Dict[str, object], fired_set: set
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
def rule_r6_medkit_two_leg(
    facts: Dict[str, object], fired_set: set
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
def rule_r7_safe_buffer_impact(
    facts: Dict[str, object], fired_set: set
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
def rule_r8_unreachable_explanation(
    facts: Dict[str, object], fired_set: set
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
def rule_r9_battery_diagnosis(
    facts: Dict[str, object], fired_set: set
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
def rule_r10_mission_pass(
    facts: Dict[str, object], fired_set: set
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
def rule_r11_multi_victim_optimization(
    facts: Dict[str, object], fired_set: set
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
def rule_r12_dynamic_rerouting(
    facts: Dict[str, object], fired_set: set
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


# What it does : Returns all 12 IF-THEN rule functions in evaluation order.
# Inputs       : None.
# Returns      : Ordered list of 12 rule callables (R1 through R12).
# Steps        : 1) Construct and return the ordered list of rule functions.
def get_all_rules() -> List[RuleFunction]:
    return [
        rule_r1_weighted_terrain,
        rule_r2_unweighted_open,
        rule_r3_dense_obstacles,
        rule_r4_uninformed_on_weights,
        rule_r5_diagonal_admissibility,
        rule_r6_medkit_two_leg,
        rule_r7_safe_buffer_impact,
        rule_r8_unreachable_explanation,
        rule_r9_battery_diagnosis,
        rule_r10_mission_pass,
        rule_r11_multi_victim_optimization,
        rule_r12_dynamic_rerouting,
    ]
