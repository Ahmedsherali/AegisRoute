"""CSP Constraint Validator enforcing Hazard Exclusion, Medkit, Victims, and Battery."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

from aegisroute.core.models import (
    ALGORITHM_ASTAR,
    HEURISTIC_MANHATTAN,
    OPTIMIZER_GA,
    OPTIMIZER_HC,
    STATUS_FOUND,
    GridModel,
)
from aegisroute.optimization.genetic_algorithm import GeneticRouteOptimizer
from aegisroute.optimization.hill_climbing import HillClimbingOptimizer
from aegisroute.optimization.result import (
    OptimizationResult,
    build_pairwise_astar_costs,
)
from aegisroute.search.engine import SearchEngine
from aegisroute.search.result import SearchResult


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

        medkit_visited = (
            medkit_used
            and combined_result.found
            and (medkit_pos in combined_result.path)
        )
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
