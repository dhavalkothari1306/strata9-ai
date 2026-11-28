"""Intelligent Agent Architectures (Module 1.7) integrating Search, Logic & Uncertainty."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple

from env import CavernEnv, Coord, Percept
from logic import Atom, Const, FOLRule, PropKB, Var, fol_bc_ask, fol_fc_ask
from search import SearchResult, run_search
from uncertainty import combined_hazard_risk, compute_hazard_posteriors


@dataclass
class AgentStepLog:
    step: int
    pos: Coord
    action: str
    percept: dict
    reasoning: str


class StrataAgent:
    """Configurable AI Drone supporting Reflex, Model-Based, Goal-Based, and Utility-Based modes."""

    def __init__(
        self,
        env: CavernEnv,
        agent_type: str = "utility_based",
        search_alg: str = "astar",
        heuristic: str = "manhattan",
        risk_threshold: float = 0.45,
    ) -> None:
        self.env = env
        self.agent_type = agent_type
        self.search_alg = search_alg
        self.heuristic = heuristic
        self.risk_threshold = risk_threshold

        self.pos: Coord = env.start
        self.visited: Set[Coord] = {env.start}
        self.safe_cells: Set[Coord] = {env.start}
        self.known_collapses: Set[Coord] = set()
        self.known_gas: Set[Coord] = set()
        self.tremor_obs: Dict[Coord, bool] = {}
        self.gas_obs: Dict[Coord, bool] = {}
        self.thermal_obs: Dict[Coord, bool] = {}

        self.kb = PropKB()
        self.p_collapse: Dict[Coord, float] = {}
        self.p_gas: Dict[Coord, float] = {}
        self.p_risk: Dict[Coord, float] = {}

        self.total_cost: float = 0.0
        self.steps: int = 0
        self.alive: bool = True
        self.done: bool = False
        self.planned_path: List[Coord] = []
        self.last_search: Optional[SearchResult] = None
        self.logs: List[AgentStepLog] = []

        self._perceive_and_update(self.pos)

    def _perceive_and_update(self, pos: Coord) -> Percept:
        p = self.env.percepts_at(pos)
        self.tremor_obs[pos] = p.tremor
        self.gas_obs[pos] = p.gas_odor
        self.thermal_obs[pos] = p.thermal_ping

        if p.on_miner:
            self.env.rescue_at(pos)

        nbrs = self.env.neighbors(pos)
        if not self.env.stochastic_sensors:
            self.kb.tell_percept(pos, nbrs, p.tremor, p.gas_odor)
        else:
            # Under noisy sensors, mark visited cell safe and rely on Bayesian posteriors
            self.kb.tell_percept(pos, [], False, False)

        # Update logic classifications on frontier
        for n in nbrs:
            if n in self.visited:
                continue
            if not self.env.stochastic_sensors:
                status = self.kb.cell_status(n)
                if status == "safe":
                    self.safe_cells.add(n)
                elif status == "collapse":
                    self.known_collapses.add(n)
                elif status == "gas":
                    self.known_gas.add(n)
            else:
                if not p.tremor and not p.gas_odor:
                    self.safe_cells.add(n)

        # Update Module 5 Bayesian posteriors over frontier
        frontier = self.frontier_cells()
        self.p_collapse = compute_hazard_posteriors(
            frontier,
            self.tremor_obs,
            self.env.neighbors,
            self.safe_cells,
            self.known_collapses,
            prior=0.15,
            stochastic=self.env.stochastic_sensors,
            noise=self.env.sensor_noise,
        )
        self.p_gas = compute_hazard_posteriors(
            frontier,
            self.gas_obs,
            self.env.neighbors,
            self.safe_cells,
            self.known_gas,
            prior=0.10,
            stochastic=self.env.stochastic_sensors,
            noise=self.env.sensor_noise,
        )
        self.p_risk = {
            c: combined_hazard_risk(self.p_collapse.get(c, 0.0), self.p_gas.get(c, 0.0))
            for c in frontier
        }
        return p

    def frontier_cells(self) -> List[Coord]:
        out: Set[Coord] = set()
        for v in self.visited:
            for n in self.env.neighbors(v):
                if n not in self.visited and n not in self.safe_cells and n not in self.known_collapses and n not in self.known_gas:
                    out.add(n)
        return sorted(out)

    def _passable_neighbors(self, allow_risky: Optional[Coord] = None) -> callable:
        passable = set(self.safe_cells) | set(self.visited)
        if allow_risky is not None:
            passable.add(allow_risky)

        def _nbrs(c: Coord) -> List[Coord]:
            return [n for n in self.env.neighbors(c) if n in passable]

        return _nbrs

    def step(self) -> AgentStepLog:
        """Execute one perception-reasoning-action cycle."""
        if not self.alive or self.done:
            return self.logs[-1] if self.logs else AgentStepLog(0, self.pos, "idle", {}, "Mission ended.")

        self.steps += 1
        cur_percept = self.env.percepts_at(self.pos)
        all_rescued = len(self.env.rescued_miners) == len(self.env.miners)

        if all_rescued and self.pos == self.env.start:
            self.done = True
            log = AgentStepLog(self.steps, self.pos, "mission_complete", cur_percept.to_dict(), "All trapped miners extracted to surface shaft!")
            self.logs.append(log)
            return log

        next_pos, reasoning = self._decide_next_move(all_rescued, cur_percept)
        if next_pos is None:
            self.done = True
            log = AgentStepLog(self.steps, self.pos, "halt", cur_percept.to_dict(), reasoning)
            self.logs.append(log)
            return log

        self.pos = next_pos
        self.visited.add(next_pos)
        self.total_cost += self.env.step_cost(next_pos)

        if self.env.is_hazardous(next_pos):
            self.alive = False
            self.done = True
            hazard_type = "Roof Collapse" if next_pos in self.env.collapses else "Methane Gas Leak"
            log = AgentStepLog(
                self.steps,
                next_pos,
                "destroyed",
                self.env.percepts_at(next_pos).to_dict(),
                f"{reasoning} -> Drone lost to {hazard_type} at {next_pos}!",
            )
            self.logs.append(log)
            return log

        self.safe_cells.add(next_pos)
        new_p = self._perceive_and_update(next_pos)
        action_name = "rescue_miner" if new_p.on_miner else "move"
        log = AgentStepLog(self.steps, next_pos, action_name, new_p.to_dict(), reasoning)
        self.logs.append(log)
        return log

    def _decide_next_move(self, all_rescued: bool, cur_percept: Percept) -> Tuple[Optional[Coord], str]:
        nbrs = self.env.neighbors(self.pos)

        if self.agent_type == "simple_reflex":
            if not cur_percept.tremor and not cur_percept.gas_odor:
                return nbrs[0], "Simple Reflex: no hazard percepts -> move to first neighbor."
            return nbrs[-1], "Simple Reflex: hazard percept -> reactive fallback move."

        if self.agent_type == "model_based":
            unvisited_safe = [n for n in nbrs if n in self.safe_cells and n not in self.visited]
            if unvisited_safe:
                return unvisited_safe[0], f"Model-Based: moving to unvisited safe neighbor {unvisited_safe[0]}."
            known_safe_nbrs = [n for n in nbrs if n in self.safe_cells]
            if known_safe_nbrs:
                return known_safe_nbrs[0], f"Model-Based: backtracking to known safe cell {known_safe_nbrs[0]}."
            return None, "Model-Based: no safe neighbors available."

        # Goal-Based or Utility-Based: use Search (Module 2/3) + Logic (Module 4) + Bayes (Module 5)
        if all_rescued and self.pos != self.env.start:
            res = run_search(self.search_alg, self._passable_neighbors(), self.env.step_cost, self.pos, self.env.start, self.heuristic)
            self.last_search = res
            if res.found and len(res.path) > 1:
                self.planned_path = res.path
                return res.path[1], f"All miners rescued! Returning to shaft via {res.algorithm} (cost={res.cost})."

        unvisited_safe_all = sorted(c for c in self.safe_cells if c not in self.visited)
        if unvisited_safe_all:
            # Prefer cells adjacent to a thermal ping (likely miner!)
            best_res: Optional[SearchResult] = None
            best_score = float("inf")
            for target in unvisited_safe_all:
                res = run_search(self.search_alg, self._passable_neighbors(), self.env.step_cost, self.pos, target, self.heuristic)
                if res.found and len(res.path) > 1:
                    thermal_bonus = -3.0 if any(self.thermal_obs.get(v, False) for v in self.env.neighbors(target)) else 0.0
                    score = res.cost + thermal_bonus
                    if score < best_score:
                        best_score = score
                        best_res = res
            if best_res is not None:
                self.last_search = best_res
                self.planned_path = best_res.path
                return best_res.path[1], f"KB proved {best_res.path[-1]} safe; {best_res.algorithm} path cost={best_res.cost}, expanded={best_res.nodes_expanded}."

        # No provably safe unvisited cells remain
        if self.agent_type == "utility_based" and self.p_risk:
            candidates = sorted(self.p_risk.items(), key=lambda kv: kv[1])
            best_cell, min_risk = candidates[0]
            if min_risk <= self.risk_threshold:
                res = run_search(self.search_alg, self._passable_neighbors(allow_risky=best_cell), self.env.step_cost, self.pos, best_cell, self.heuristic)
                if res.found and len(res.path) > 1:
                    self.last_search = res
                    self.planned_path = res.path
                    return res.path[1], (
                        f"Logic inconclusive -> Bayes Utility choice {best_cell} "
                        f"with lowest P(Hazard)={min_risk:.2%} <= threshold {self.risk_threshold:.0%}."
                    )

        # Safely return to start if stuck
        if self.pos != self.env.start:
            res = run_search(self.search_alg, self._passable_neighbors(), self.env.step_cost, self.pos, self.env.start, self.heuristic)
            if res.found and len(res.path) > 1:
                self.last_search = res
                self.planned_path = res.path
                return res.path[1], "No low-risk frontier cells left; retreating to surface shaft."

        return None, "Mission halted safely at surface shaft (remaining frontier exceeds risk threshold)."

    def fol_snapshot(self, query_str: Optional[str] = None) -> dict:
        """Build live First-Order Logic facts & rules from current state and run FC + BC (Module 4.5-4.9)."""
        facts: Set[Atom] = set()
        for r in range(self.env.size):
            for c in range(self.env.size):
                cell = Const(f"C_{r}_{c}")
                for nr, nc in self.env.neighbors((r, c)):
                    facts.add(Atom("Adjacent", (cell, Const(f"C_{nr}_{nc}"))))

        for v in self.visited:
            cv = Const(f"C_{v[0]}_{v[1]}")
            facts.add(Atom("Visited", (cv,)))
            if not self.tremor_obs.get(v, False) and not self.gas_obs.get(v, False):
                facts.add(Atom("ClearPercept", (cv,)))
            if self.thermal_obs.get(v, False):
                facts.add(Atom("ThermalPing", (cv,)))

        for s in self.safe_cells:
            facts.add(Atom("Safe", (Const(f"C_{s[0]}_{s[1]}"),)))

        rules = [
            FOLRule(
                (Atom("Visited", (Var("x"),)), Atom("ClearPercept", (Var("x"),)), Atom("Adjacent", (Var("x"), Var("y")))),
                Atom("Safe", (Var("y"),)),
            ),
            FOLRule(
                (Atom("Visited", (Var("x"),)), Atom("ThermalPing", (Var("x"),)), Atom("Adjacent", (Var("x"), Var("y"))), Atom("Safe", (Var("y"),))),
                Atom("PriorityTarget", (Var("y"),)),
            ),
        ]

        q = Atom("PriorityTarget", (Var("t"),))
        fc_matches, fc_trace = fol_fc_ask(rules, facts, q)
        bc_matches, bc_trace = fol_bc_ask(rules, facts, q, max_depth=4)
        return {
            "rules": [str(r) for r in rules],
            "num_facts": len(facts),
            "query": str(q),
            "fc_matches": [{k: str(v) for k, v in m.items()} for m in fc_matches],
            "fc_trace": fc_trace[:20],
            "bc_matches": [{k: str(v) for k, v in m.items()} for m in bc_matches],
            "bc_trace": bc_trace[:25],
        }

    def state_dict(self) -> dict:
        return {
            "agent_type": self.agent_type,
            "search_alg": self.search_alg,
            "heuristic": self.heuristic,
            "pos": list(self.pos),
            "visited": [list(p) for p in sorted(self.visited)],
            "safe_cells": [list(p) for p in sorted(self.safe_cells)],
            "known_collapses": [list(p) for p in sorted(self.known_collapses)],
            "known_gas": [list(p) for p in sorted(self.known_gas)],
            "p_collapse": {f"{r},{c}": round(v, 4) for (r, c), v in self.p_collapse.items()},
            "p_gas": {f"{r},{c}": round(v, 4) for (r, c), v in self.p_gas.items()},
            "p_risk": {f"{r},{c}": round(v, 4) for (r, c), v in self.p_risk.items()},
            "planned_path": [list(p) for p in self.planned_path],
            "last_search": self.last_search.to_dict() if self.last_search else None,
            "total_cost": round(self.total_cost, 2),
            "steps": self.steps,
            "alive": self.alive,
            "done": self.done,
            "env": self.env.to_dict(),
            "kb_clauses": self.kb.summary(20),
            "logs": [
                {
                    "step": l.step,
                    "pos": list(l.pos),
                    "action": l.action,
                    "percept": l.percept,
                    "reasoning": l.reasoning,
                }
                for l in self.logs[-15:]
            ],
        }
