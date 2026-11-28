"""Bayesian Uncertainty & Full Joint Distribution Inference (Module 5.1-5.6)."""

from __future__ import annotations

from typing import Callable, Dict, List, Set, Tuple

Coord = Tuple[int, int]


def compute_hazard_posteriors(
    frontier: List[Coord],
    visited_percepts: Dict[Coord, bool],
    neighbors_fn: Callable[[Coord], List[Coord]],
    known_safe: Set[Coord],
    known_hazards: Set[Coord],
    prior: float = 0.15,
    stochastic: bool = False,
    noise: float = 0.08,
) -> Dict[Coord, float]:
    """Compute P(Hazard_c | Percepts) via Full Joint enumeration & Bayes' Rule (Module 5.3-5.6).

    Uses conditional independence of sensor readings given hazard states (Module 5.4).
    Splits disconnected frontier components when needed so exact enumeration stays fast.
    """
    if not frontier:
        return {}

    # Relevant visited cells that constrain at least one frontier cell
    frontier_set = set(frontier)
    relevant_visited = [
        v for v in visited_percepts
        if any(n in frontier_set for n in neighbors_fn(v))
    ]

    # Partition frontier into connected components via shared visited constraints
    adj: Dict[Coord, Set[Coord]] = {c: set() for c in frontier}
    for v in relevant_visited:
        f_nbrs = [n for n in neighbors_fn(v) if n in frontier_set]
        for i in range(len(f_nbrs)):
            for j in range(i + 1, len(f_nbrs)):
                adj[f_nbrs[i]].add(f_nbrs[j])
                adj[f_nbrs[j]].add(f_nbrs[i])

    seen: Set[Coord] = set()
    components: List[List[Coord]] = []
    for c in frontier:
        if c not in seen:
            comp: List[Coord] = []
            stack = [c]
            seen.add(c)
            while stack:
                cur = stack.pop()
                comp.append(cur)
                for nxt in adj[cur]:
                    if nxt not in seen:
                        seen.add(nxt)
                        stack.append(nxt)
            components.append(comp)

    posteriors: Dict[Coord, float] = {}
    for comp in components:
        if len(comp) > 14:
            # Fallback to local noisy-OR approximation if a single component is huge
            for c in comp:
                posteriors[c] = _local_bayes_approx(
                    c, visited_percepts, neighbors_fn, known_safe, known_hazards, prior
                )
            continue

        comp_set = set(comp)
        comp_visited = [
            v for v in relevant_visited
            if any(n in comp_set for n in neighbors_fn(v))
        ]
        # Precompute fixed hazard status outside this component for each visited cell
        fixed_has_hazard: Dict[Coord, bool] = {}
        for v in comp_visited:
            fixed_has_hazard[v] = any(
                (n in known_hazards) for n in neighbors_fn(v) if n not in comp_set
            )

        k = len(comp)
        weighted_counts = [0.0] * k
        total_weight = 0.0

        for mask in range(1 << k):
            active = {comp[i] for i in range(k) if (mask >> i) & 1}
            # Prior P(H)
            p_h = 1.0
            for c in comp:
                p_h *= prior if c in active else (1.0 - prior)

            # Likelihood P(E | H) assuming conditional independence (Module 5.4)
            p_e = 1.0
            for v in comp_visited:
                observed = visited_percepts[v]
                actual = fixed_has_hazard[v] or any(
                    n in active for n in neighbors_fn(v) if n in comp_set
                )
                if not stochastic:
                    if observed != actual:
                        p_e = 0.0
                        break
                else:
                    p_e *= (1.0 - noise) if (observed == actual) else noise

            joint = p_h * p_e
            if joint > 0.0:
                total_weight += joint
                for i in range(k):
                    if (mask >> i) & 1:
                        weighted_counts[i] += joint

        if total_weight == 0.0:
            # Contradictory noisy observations -> fall back to prior
            for c in comp:
                posteriors[c] = prior
        else:
            for i, c in enumerate(comp):
                posteriors[c] = weighted_counts[i] / total_weight

    return posteriors


def _local_bayes_approx(
    cell: Coord,
    visited_percepts: Dict[Coord, bool],
    neighbors_fn: Callable[[Coord], List[Coord]],
    known_safe: Set[Coord],
    known_hazards: Set[Coord],
    prior: float,
) -> float:
    p = prior
    for v in neighbors_fn(cell):
        if v in visited_percepts:
            if not visited_percepts[v]:
                return 0.0
            unknown_nbrs = [
                n for n in neighbors_fn(v)
                if n not in known_safe and n not in known_hazards
            ]
            if unknown_nbrs:
                p = max(p, 1.0 / len(unknown_nbrs))
    return min(1.0, p)


def combined_hazard_risk(p_collapse: float, p_gas: float) -> float:
    """P(Collapse v Gas) assuming independence of collapse and gas events (Module 5.4)."""
    return 1.0 - (1.0 - p_collapse) * (1.0 - p_gas)
