"""Comprehensive tests covering Modules 1-5 of the STRATA-9 AI project."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agents import StrataAgent
from env import CavernEnv
from local_search import genetic_algorithm_rescue, hill_climbing_rescue
from logic import Atom, Const, FOLRule, PropKB, Var, fol_bc_ask, fol_fc_ask, parse_atom, unify
from search import manhattan, run_search
from uncertainty import compute_hazard_posteriors


def test_module2_and_3_search_strategies() -> None:
    env = CavernEnv.preset("classic_rescue")
    goal = (2, 3)

    def open_nbrs(c):
        return [n for n in env.neighbors(c) if not env.is_hazardous(n)]

    res_bfs = run_search("bfs", open_nbrs, env.step_cost, env.start, goal)
    res_dfs = run_search("dfs", open_nbrs, env.step_cost, env.start, goal)
    res_ucs = run_search("ucs", open_nbrs, env.step_cost, env.start, goal)
    res_dls = run_search("dls", open_nbrs, env.step_cost, env.start, goal, depth_limit=10)
    res_iddfs = run_search("iddfs", open_nbrs, env.step_cost, env.start, goal)
    res_greedy = run_search("greedy_bfs", open_nbrs, env.step_cost, env.start, goal)
    res_astar = run_search("astar", open_nbrs, env.step_cost, env.start, goal)

    for r in (res_bfs, res_dfs, res_ucs, res_dls, res_iddfs, res_greedy, res_astar):
        assert r.found, f"{r.algorithm} failed to find path"
        assert r.path[0] == env.start and r.path[-1] == goal

    # UCS and A* must achieve optimal terrain cost <= BFS cost
    assert res_ucs.cost == res_astar.cost
    assert res_ucs.cost <= res_bfs.cost


def test_module3_hill_climbing_and_ga() -> None:
    start = (0, 0)
    miners = [(0, 4), (2, 5), (4, 1), (5, 5), (6, 3)]
    hc = hill_climbing_rescue(start, miners, manhattan, restarts=5, seed=1)
    ga = genetic_algorithm_rescue(start, miners, manhattan, pop_size=25, generations=40, seed=1)

    assert set(hc.best_order) == set(miners)
    assert set(ga.best_order) == set(miners)
    assert ga.best_cost <= ga.history[0]


def test_module4_propositional_resolution() -> None:
    kb = PropKB()
    # At (0,0), no tremor and no gas -> neighbors (0,1) and (1,0) are provably safe
    kb.tell_percept((0, 0), [(0, 1), (1, 0)], tremor=False, gas_odor=False)
    assert kb.cell_status((0, 1)) == "safe"
    assert kb.cell_status((1, 0)) == "safe"

    # At (0,1), tremor is felt; (0,0) and (1,1) are safe -> (0,2) must have Collapse!
    kb.tell_percept((0, 1), [(0, 0), (0, 2), (1, 1)], tremor=True, gas_odor=False)
    kb.tell_percept((1, 0), [(0, 0), (2, 0), (1, 1)], tremor=False, gas_odor=False)
    assert kb.cell_status((1, 1)) == "safe"
    assert kb.cell_status((0, 2)) == "collapse"


def test_module4_fol_unification_fc_bc() -> None:
    a1 = parse_atom("Rescue(?x, C_2_3)")
    a2 = parse_atom("Rescue(Drone1, ?y)")
    theta = unify(a1, a2)
    assert theta is not None
    assert str(theta["x"]) == "Drone1"
    assert str(theta["y"]) == "C_2_3"

    facts = {
        Atom("Visited", (Const("C_0_0"),)),
        Atom("ClearPercept", (Const("C_0_0"),)),
        Atom("Adjacent", (Const("C_0_0"), Const("C_0_1"))),
    }
    rules = [
        FOLRule(
            (Atom("Visited", (Var("x"),)), Atom("ClearPercept", (Var("x"),)), Atom("Adjacent", (Var("x"), Var("y")))),
            Atom("Safe", (Var("y"),)),
        )
    ]
    query = Atom("Safe", (Var("z"),))
    fc_res, _ = fol_fc_ask(rules, facts, query)
    bc_res, _ = fol_bc_ask(rules, facts, query)
    assert any(str(m["z"]) == "C_0_1" for m in fc_res)
    assert any(str(m["z"]) == "C_0_1" for m in bc_res)


def test_module5_bayesian_posteriors_and_agent_loop() -> None:
    env = CavernEnv.preset("classic_rescue")
    # Suppose (0,0) is safe and (0,1) has tremor with frontier {(0,2), (1,1)}
    post = compute_hazard_posteriors(
        frontier=[(0, 2), (1, 1)],
        visited_percepts={(0, 0): False, (0, 1): True},
        neighbors_fn=env.neighbors,
        known_safe={(0, 0), (0, 1)},
        known_hazards=set(),
        prior=0.15,
    )
    assert abs(post[(0, 2)] - post[(1, 1)]) < 1e-6
    assert post[(0, 2)] > 0.5  # At least one of the two must have the collapse

    agent = StrataAgent(env, agent_type="utility_based", search_alg="astar")
    for _ in range(35):
        if agent.done:
            break
        agent.step()
    assert agent.alive
    assert len(env.rescued_miners) >= 1
