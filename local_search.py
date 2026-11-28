"""Local Search & Optimization (Module 3.4 Hill Climbing, 3.5 Genetic Algorithms)."""

from __future__ import annotations

from dataclasses import dataclass, field
import random
from typing import Callable, Dict, List, Optional, Tuple

Coord = Tuple[int, int]


@dataclass
class OptimizationResult:
    algorithm: str
    best_order: List[Coord]
    best_cost: float
    history: List[float] = field(default_factory=list)
    avg_history: List[float] = field(default_factory=list)
    iterations: int = 0

    def to_dict(self) -> dict:
        return {
            "algorithm": self.algorithm,
            "best_order": [list(p) for p in self.best_order],
            "best_cost": round(self.best_cost, 3),
            "history": [round(x, 3) for x in self.history],
            "avg_history": [round(x, 3) for x in self.avg_history],
            "iterations": self.iterations,
        }


def _tour_cost(
    order: List[Coord],
    start: Coord,
    dist_fn: Callable[[Coord, Coord], float],
) -> float:
    if not order:
        return 0.0
    total = dist_fn(start, order[0])
    for i in range(len(order) - 1):
        total += dist_fn(order[i], order[i + 1])
    total += dist_fn(order[-1], start)
    return total


def hill_climbing_rescue(
    start: Coord,
    miners: List[Coord],
    dist_fn: Callable[[Coord, Coord], float],
    restarts: int = 5,
    max_iters: int = 100,
    seed: int = 42,
) -> OptimizationResult:
    """Steepest-descent Hill Climbing with random restarts for rescue tour ordering (Module 3.4)."""
    if len(miners) <= 1:
        cost = _tour_cost(miners, start, dist_fn)
        return OptimizationResult("Hill-Climbing", list(miners), cost, [cost], [], 0)

    rng = random.Random(seed)
    global_best_order = list(miners)
    global_best_cost = _tour_cost(global_best_order, start, dist_fn)
    history: List[float] = [global_best_cost]
    total_iters = 0

    for r in range(max(1, restarts)):
        current = list(miners)
        if r > 0:
            rng.shuffle(current)
        current_cost = _tour_cost(current, start, dist_fn)

        for _ in range(max_iters):
            total_iters += 1
            best_nbr: Optional[List[Coord]] = None
            best_nbr_cost = current_cost

            # 2-swap neighborhood
            n = len(current)
            for i in range(n):
                for j in range(i + 1, n):
                    cand = list(current)
                    cand[i], cand[j] = cand[j], cand[i]
                    c_cost = _tour_cost(cand, start, dist_fn)
                    if c_cost < best_nbr_cost:
                        best_nbr_cost = c_cost
                        best_nbr = cand

            if best_nbr is None:
                break
            current = best_nbr
            current_cost = best_nbr_cost
            if current_cost < global_best_cost:
                global_best_cost = current_cost
                global_best_order = list(current)
            history.append(global_best_cost)

    return OptimizationResult("Hill-Climbing", global_best_order, global_best_cost, history, [], total_iters)


def _order_crossover(p1: List[Coord], p2: List[Coord], rng: random.Random) -> List[Coord]:
    n = len(p1)
    if n < 2:
        return list(p1)
    a, b = sorted(rng.sample(range(n), 2))
    child: List[Optional[Coord]] = [None] * n
    child[a : b + 1] = p1[a : b + 1]
    used = set(p1[a : b + 1])
    fill = [x for x in p2 if x not in used]
    idx = 0
    for i in range(n):
        if child[i] is None:
            child[i] = fill[idx]
            idx += 1
    return [c for c in child if c is not None]


def genetic_algorithm_rescue(
    start: Coord,
    miners: List[Coord],
    dist_fn: Callable[[Coord, Coord], float],
    pop_size: int = 30,
    generations: int = 60,
    mutation_rate: float = 0.2,
    seed: int = 42,
) -> OptimizationResult:
    """Genetic Algorithm using Order Crossover & Swap Mutation for rescue ordering (Module 3.5)."""
    if len(miners) <= 1:
        cost = _tour_cost(miners, start, dist_fn)
        return OptimizationResult("Genetic-Algorithm", list(miners), cost, [cost], [cost], 0)

    rng = random.Random(seed)
    population: List[List[Coord]] = []
    for _ in range(pop_size):
        ind = list(miners)
        rng.shuffle(ind)
        population.append(ind)

    best_order = list(population[0])
    best_cost = _tour_cost(best_order, start, dist_fn)
    best_history: List[float] = []
    avg_history: List[float] = []

    for _ in range(generations):
        scored = [( _tour_cost(ind, start, dist_fn), ind ) for ind in population]
        scored.sort(key=lambda x: x[0])

        if scored[0][0] < best_cost:
            best_cost = scored[0][0]
            best_order = list(scored[0][1])

        best_history.append(best_cost)
        avg_history.append(sum(c for c, _ in scored) / len(scored))

        # Elitism: keep top 2
        next_pop: List[List[Coord]] = [list(scored[0][1]), list(scored[1][1])]
        while len(next_pop) < pop_size:
            t1 = min(rng.sample(scored, k=min(3, len(scored))), key=lambda x: x[0])[1]
            t2 = min(rng.sample(scored, k=min(3, len(scored))), key=lambda x: x[0])[1]
            child = _order_crossover(t1, t2, rng)
            if rng.random() < mutation_rate and len(child) >= 2:
                i, j = rng.sample(range(len(child)), 2)
                child[i], child[j] = child[j], child[i]
            next_pop.append(child)
        population = next_pop

    return OptimizationResult("Genetic-Algorithm", best_order, best_cost, best_history, avg_history, generations)
