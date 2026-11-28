# STRATA-9: Autonomous Subterranean Mine-Rescue & Hazard-Inference Drone

An interactive, zero-dependency Python + Web AI simulator built around an **Autonomous Underground Mine-Rescue Drone**. Designed specifically to cover **Modules 1–5** of the *Artificial Intelligence (AIMA)* syllabus in one cohesive, non-generic domain.

## Syllabus Coverage Map

| Syllabus Module | Topic | Implementation in STRATA-9 |
| :--- | :--- | :--- |
| **Module 1 (1.4–1.7)** | Intelligent Agents, PEAS, Environments, Agent Structures | `env.py` (`CavernEnv` with Fog-of-War & Stochastic Sensor toggles) + `agents.py` (`Simple Reflex`, `Model-Based`, `Goal-Based`, `Utility-Based`) |
| **Module 2 (2.1–2.6)** | BFS, DFS, UCS, Depth-Limited Search (DLS), IDDFS | `search.py` (`bfs`, `dfs`, `ucs`, `dls`, `iddfs` over terrain-weighted cavern graphs) |
| **Module 3 (3.1–3.3)** | Heuristic Functions, Greedy Best-First, A* Search | `search.py` (`manhattan`, `euclidean`, `greedy_bfs`, `astar`) |
| **Module 3 (3.4–3.5)** | Hill Climbing & Genetic Algorithms | `local_search.py` (`hill_climbing_rescue` with restarts, `genetic_algorithm_rescue` with Order Crossover & mutation) |
| **Module 4 (4.1–4.4)** | Knowledge-Based Agents, Wumpus-style Logic, Propositional Resolution | `logic.py` (`PropKB` with CNF encoding, unit propagation, and `pl_resolution`) |
| **Module 4 (4.5–4.9)** | First-Order Logic, Unification, Forward & Backward Chaining | `logic.py` (`Var`, `Const`, `Fn`, `Atom`, `unify` with occurs check, `fol_fc_ask`, `fol_bc_ask`) |
| **Module 5 (5.1–5.6)** | Acting Under Uncertainty, Full Joint Distributions, Independence, Bayes' Rule | `uncertainty.py` (`compute_hazard_posteriors` exact enumeration + conditional independence + noisy sensor likelihoods) |

## Quick Start

Requires **Python 3.10+** (standard library only — no `pip install` needed).

```bash
cd D:\Projects\strata9-ai
python server.py
```

Then open **http://127.0.0.1:8765** in your browser.

## Running Tests

```bash
cd D:\Projects\strata9-ai
pytest -v
```
