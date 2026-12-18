"""Genetic Algorithm route optimizer for multi-victim rescue stop ordering."""

from __future__ import annotations

import math
import random
import time
from typing import Dict, List, Optional, Tuple

from aegisroute.core.models import HEURISTIC_MANHATTAN, OPTIMIZER_GA
from aegisroute.optimization.result import (
    OptimizationResult,
    build_pairwise_astar_costs,
    compute_route_fitness,
    evaluate_victim_route,
)
from aegisroute.search.engine import SearchEngine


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
        initial_cost = evaluate_victim_route(
            initial_order, anchor_start, goal_pos, pair_costs
        )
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
                cost = evaluate_victim_route(
                    chromosome, anchor_start, goal_pos, pair_costs
                )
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
    def _sort_key_cost(
        scored_item: Tuple[float, float, List[Tuple[int, int]]]
    ) -> float:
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
    def _swap_mutate(
        chromosome: List[Tuple[int, int]], rng: random.Random
    ) -> None:
        if len(chromosome) < 2:
            return
        i, j = rng.sample(range(len(chromosome)), 2)
        chromosome[i], chromosome[j] = chromosome[j], chromosome[i]
