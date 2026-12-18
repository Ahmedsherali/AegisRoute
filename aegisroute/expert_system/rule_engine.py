"""Forward-chaining RuleEngine / ExpertSystem producing algorithm & CSP advice."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from aegisroute.core.models import ALGORITHM_ASTAR, OPTIMIZER_GA, GridModel
from aegisroute.csp.validator import CSPResult
from aegisroute.expert_system.knowledge_base import (
    extract_grid_facts,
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
)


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
    # Steps        : 1) Delegate to extract_grid_facts in knowledge_base.py.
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
        return extract_grid_facts(
            grid_model,
            selected_algorithm,
            heuristic_name,
            allow_diagonal,
            safe_buffer,
            battery_budget,
            csp_result,
            optimizer_name=optimizer_name,
        )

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
        formatted_report = self._format_report(
            facts, recommended, fired_rules, advice_lines
        )
        return ExpertAdvice(
            facts=facts,
            recommended_algorithm=recommended,
            fired_rules=fired_rules,
            advice_lines=advice_lines,
            formatted_report=formatted_report,
        )

    # What it does : Evaluates Rule R1 (weighted terrain detection).
    # Inputs       : facts dict and fired_set.
    # Returns      : ("R1", message) if triggered, else (None, "").
    # Steps        : 1) Delegate to rule_r1_weighted_terrain in knowledge_base.
    def _rule_r1_weighted_terrain(
        self, facts: Dict[str, object], fired_set: set
    ) -> Tuple[Optional[str], str]:
        return rule_r1_weighted_terrain(facts, fired_set)

    # What it does : Evaluates Rule R2 (open unweighted grid advice).
    # Inputs       : facts dict and fired_set.
    # Returns      : ("R2", message) if triggered, else (None, "").
    # Steps        : 1) Delegate to rule_r2_unweighted_open in knowledge_base.
    def _rule_r2_unweighted_open(
        self, facts: Dict[str, object], fired_set: set
    ) -> Tuple[Optional[str], str]:
        return rule_r2_unweighted_open(facts, fired_set)

    # What it does : Evaluates Rule R3 (dense obstacle guidance).
    # Inputs       : facts dict and fired_set.
    # Returns      : ("R3", message) if triggered, else (None, "").
    # Steps        : 1) Delegate to rule_r3_dense_obstacles in knowledge_base.
    def _rule_r3_dense_obstacles(
        self, facts: Dict[str, object], fired_set: set
    ) -> Tuple[Optional[str], str]:
        return rule_r3_dense_obstacles(facts, fired_set)

    # What it does : Evaluates Rule R4 (unweighted search warning on weighted terrain).
    # Inputs       : facts dict and fired_set.
    # Returns      : ("R4", message) if triggered, else (None, "").
    # Steps        : 1) Delegate to rule_r4_uninformed_on_weights in knowledge_base.
    def _rule_r4_uninformed_on_weights(
        self, facts: Dict[str, object], fired_set: set
    ) -> Tuple[Optional[str], str]:
        return rule_r4_uninformed_on_weights(facts, fired_set)

    # What it does : Evaluates Rule R5 (8-way diagonal admissibility explanation).
    # Inputs       : facts dict and fired_set.
    # Returns      : ("R5", message) if triggered, else (None, "").
    # Steps        : 1) Delegate to rule_r5_diagonal_admissibility in knowledge_base.
    def _rule_r5_diagonal_admissibility(
        self, facts: Dict[str, object], fired_set: set
    ) -> Tuple[Optional[str], str]:
        return rule_r5_diagonal_admissibility(facts, fired_set)

    # What it does : Evaluates Rule R6 (mandatory Medkit two-leg detour).
    # Inputs       : facts dict and fired_set.
    # Returns      : ("R6", message) if triggered, else (None, "").
    # Steps        : 1) Delegate to rule_r6_medkit_two_leg in knowledge_base.
    def _rule_r6_medkit_two_leg(
        self, facts: Dict[str, object], fired_set: set
    ) -> Tuple[Optional[str], str]:
        return rule_r6_medkit_two_leg(facts, fired_set)

    # What it does : Evaluates Rule R7 (Safe Buffer Around Fire impact).
    # Inputs       : facts dict and fired_set.
    # Returns      : ("R7", message) if triggered, else (None, "").
    # Steps        : 1) Delegate to rule_r7_safe_buffer_impact in knowledge_base.
    def _rule_r7_safe_buffer_impact(
        self, facts: Dict[str, object], fired_set: set
    ) -> Tuple[Optional[str], str]:
        return rule_r7_safe_buffer_impact(facts, fired_set)

    # What it does : Evaluates Rule R8 (unreachable target or IDS depth cutoff).
    # Inputs       : facts dict and fired_set.
    # Returns      : ("R8", message) if triggered, else (None, "").
    # Steps        : 1) Delegate to rule_r8_unreachable_explanation in knowledge_base.
    def _rule_r8_unreachable_explanation(
        self, facts: Dict[str, object], fired_set: set
    ) -> Tuple[Optional[str], str]:
        return rule_r8_unreachable_explanation(facts, fired_set)

    # What it does : Evaluates Rule R9 (battery shortage or tight margin diagnosis).
    # Inputs       : facts dict and fired_set.
    # Returns      : ("R9", message) if triggered, else (None, "").
    # Steps        : 1) Delegate to rule_r9_battery_diagnosis in knowledge_base.
    def _rule_r9_battery_diagnosis(
        self, facts: Dict[str, object], fired_set: set
    ) -> Tuple[Optional[str], str]:
        return rule_r9_battery_diagnosis(facts, fired_set)

    # What it does : Evaluates Rule R10 (mission CSP pass confirmation).
    # Inputs       : facts dict and fired_set.
    # Returns      : ("R10", message) if triggered, else (None, "").
    # Steps        : 1) Delegate to rule_r10_mission_pass in knowledge_base.
    def _rule_r10_mission_pass(
        self, facts: Dict[str, object], fired_set: set
    ) -> Tuple[Optional[str], str]:
        return rule_r10_mission_pass(facts, fired_set)

    # What it does : Evaluates Rule R11 (multi-victim optimization explanation).
    # Inputs       : facts dict and fired_set.
    # Returns      : ("R11", message) if triggered, else (None, "").
    # Steps        : 1) Delegate to rule_r11_multi_victim_optimization in knowledge_base.
    def _rule_r11_multi_victim_optimization(
        self, facts: Dict[str, object], fired_set: set
    ) -> Tuple[Optional[str], str]:
        return rule_r11_multi_victim_optimization(facts, fired_set)

    # What it does : Evaluates Rule R12 (dynamic obstacle live re-routing alert).
    # Inputs       : facts dict and fired_set.
    # Returns      : ("R12", message) if triggered, else (None, "").
    # Steps        : 1) Delegate to rule_r12_dynamic_rerouting in knowledge_base.
    def _rule_r12_dynamic_rerouting(
        self, facts: Dict[str, object], fired_set: set
    ) -> Tuple[Optional[str], str]:
        return rule_r12_dynamic_rerouting(facts, fired_set)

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
