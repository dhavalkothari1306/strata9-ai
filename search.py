"""Uninformed (Module 2) and Heuristic (Module 3.1-3.3) search strategies."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import heapq
import math
from typing import Callable, Dict, List, Optional, Set, Tuple

Coord = Tuple[int, int]
NeighborFn = Callable[[Coord], List[Coord]]
CostFn = Callable[[Coord], int]
HeuristicFn = Callable[[Coord, Coord], float]


@dataclass
class SearchResult:
    algorithm: str
    found: bool
    path: List[Coord] = field(default_factory=list)
    cost: float = 0.0
    nodes_expanded: int = 0
    max_frontier: int = 0
    explored_order: List[Coord] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "algorithm": self.algorithm,
            "found": self.found,
            "path": [list(p) for p in self.path],
            "cost": round(self.cost, 3),
            "nodes_expanded": self.nodes_expanded,
            "max_frontier": self.max_frontier,
            "explored_order": [list(p) for p in self.explored_order],
        }


def manhattan(a: Coord, b: Coord) -> float:
    return float(abs(a[0] - b[0]) + abs(a[1] - b[1]))


def euclidean(a: Coord, b: Coord) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


HEURISTICS: Dict[str, HeuristicFn] = {
    "manhattan": manhattan,
    "euclidean": euclidean,
}


def _reconstruct(parent: Dict[Coord, Optional[Coord]], goal: Coord) -> List[Coord]:
    path: List[Coord] = []
    cur: Optional[Coord] = goal
    while cur is not None:
        path.append(cur)
        cur = parent[cur]
    path.reverse()
    return path


def _path_cost(path: List[Coord], cost_fn: CostFn) -> float:
    if len(path) <= 1:
        return 0.0
    return float(sum(cost_fn(p) for p in path[1:]))


def bfs(neighbors_fn: NeighborFn, cost_fn: CostFn, start: Coord, goal: Coord) -> SearchResult:
    """Breadth-First Search (Module 2.4)."""
    if start == goal:
        return SearchResult("BFS", True, [start], 0.0, 0, 1, [start])
    frontier = deque([start])
    parent: Dict[Coord, Optional[Coord]] = {start: None}
    explored_order: List[Coord] = []
    max_frontier = 1

    while frontier:
        max_frontier = max(max_frontier, len(frontier))
        node = frontier.popleft()
        explored_order.append(node)
        if node == goal:
            path = _reconstruct(parent, goal)
            return SearchResult("BFS", True, path, _path_cost(path, cost_fn), len(explored_order), max_frontier, explored_order)
        for nxt in neighbors_fn(node):
            if nxt not in parent:
                parent[nxt] = node
                frontier.append(nxt)

    return SearchResult("BFS", False, [], 0.0, len(explored_order), max_frontier, explored_order)


def dfs(neighbors_fn: NeighborFn, cost_fn: CostFn, start: Coord, goal: Coord) -> SearchResult:
    """Depth-First Search (Module 2.4)."""
    frontier = [start]
    parent: Dict[Coord, Optional[Coord]] = {start: None}
    visited: Set[Coord] = set()
    explored_order: List[Coord] = []
    max_frontier = 1

    while frontier:
        max_frontier = max(max_frontier, len(frontier))
        node = frontier.pop()
        if node in visited:
            continue
        visited.add(node)
        explored_order.append(node)
        if node == goal:
            path = _reconstruct(parent, goal)
            return SearchResult("DFS", True, path, _path_cost(path, cost_fn), len(explored_order), max_frontier, explored_order)
        for nxt in reversed(neighbors_fn(node)):
            if nxt not in visited:
                if nxt not in parent:
                    parent[nxt] = node
                frontier.append(nxt)

    return SearchResult("DFS", False, [], 0.0, len(explored_order), max_frontier, explored_order)


def ucs(neighbors_fn: NeighborFn, cost_fn: CostFn, start: Coord, goal: Coord) -> SearchResult:
    """Uniform Cost Search (Module 2.3)."""
    counter = 0
    frontier: List[Tuple[float, int, Coord]] = [(0.0, counter, start)]
    parent: Dict[Coord, Optional[Coord]] = {start: None}
    best_g: Dict[Coord, float] = {start: 0.0}
    explored: Set[Coord] = set()
    explored_order: List[Coord] = []
    max_frontier = 1

    while frontier:
        max_frontier = max(max_frontier, len(frontier))
        g, _, node = heapq.heappop(frontier)
        if node in explored:
            continue
        explored.add(node)
        explored_order.append(node)
        if node == goal:
            path = _reconstruct(parent, goal)
            return SearchResult("UCS", True, path, g, len(explored_order), max_frontier, explored_order)
        for nxt in neighbors_fn(node):
            new_g = g + cost_fn(nxt)
            if nxt not in best_g or new_g < best_g[nxt]:
                best_g[nxt] = new_g
                parent[nxt] = node
                counter += 1
                heapq.heappush(frontier, (new_g, counter, nxt))

    return SearchResult("UCS", False, [], 0.0, len(explored_order), max_frontier, explored_order)


def dls(
    neighbors_fn: NeighborFn,
    cost_fn: CostFn,
    start: Coord,
    goal: Coord,
    limit: int = 10,
) -> SearchResult:
    """Depth-Limited Search (Module 2.5)."""
    explored_order: List[Coord] = []
    max_frontier = 1

    def _rec(node: Coord, depth: int, path: List[Coord], on_path: Set[Coord]) -> Optional[List[Coord]]:
        nonlocal max_frontier
        explored_order.append(node)
        max_frontier = max(max_frontier, len(path))
        if node == goal:
            return list(path)
        if depth >= limit:
            return None
        for nxt in neighbors_fn(node):
            if nxt not in on_path:
                on_path.add(nxt)
                path.append(nxt)
                res = _rec(nxt, depth + 1, path, on_path)
                if res is not None:
                    return res
                path.pop()
                on_path.remove(nxt)
        return None

    found_path = _rec(start, 0, [start], {start})
    if found_path is not None:
        return SearchResult(f"DLS(L={limit})", True, found_path, _path_cost(found_path, cost_fn), len(explored_order), max_frontier, explored_order)
    return SearchResult(f"DLS(L={limit})", False, [], 0.0, len(explored_order), max_frontier, explored_order)


def iddfs(
    neighbors_fn: NeighborFn,
    cost_fn: CostFn,
    start: Coord,
    goal: Coord,
    max_depth: int = 20,
) -> SearchResult:
    """Iterative Deepening Depth-First Search (Module 2.6)."""
    total_expanded = 0
    max_frontier = 1
    all_explored: List[Coord] = []

    for depth in range(max_depth + 1):
        res = dls(neighbors_fn, cost_fn, start, goal, limit=depth)
        total_expanded += res.nodes_expanded
        max_frontier = max(max_frontier, res.max_frontier)
        all_explored.extend(res.explored_order)
        if res.found:
            return SearchResult("IDDFS", True, res.path, res.cost, total_expanded, max_frontier, all_explored)

    return SearchResult("IDDFS", False, [], 0.0, total_expanded, max_frontier, all_explored)


def greedy_bfs(
    neighbors_fn: NeighborFn,
    cost_fn: CostFn,
    heuristic_fn: HeuristicFn,
    start: Coord,
    goal: Coord,
) -> SearchResult:
    """Greedy Best-First Search (Module 3.2)."""
    counter = 0
    frontier: List[Tuple[float, int, Coord]] = [(heuristic_fn(start, goal), counter, start)]
    parent: Dict[Coord, Optional[Coord]] = {start: None}
    visited: Set[Coord] = set()
    explored_order: List[Coord] = []
    max_frontier = 1

    while frontier:
        max_frontier = max(max_frontier, len(frontier))
        _, _, node = heapq.heappop(frontier)
        if node in visited:
            continue
        visited.add(node)
        explored_order.append(node)
        if node == goal:
            path = _reconstruct(parent, goal)
            return SearchResult("Greedy-BFS", True, path, _path_cost(path, cost_fn), len(explored_order), max_frontier, explored_order)
        for nxt in neighbors_fn(node):
            if nxt not in visited:
                if nxt not in parent:
                    parent[nxt] = node
                counter += 1
                heapq.heappush(frontier, (heuristic_fn(nxt, goal), counter, nxt))

    return SearchResult("Greedy-BFS", False, [], 0.0, len(explored_order), max_frontier, explored_order)


def astar(
    neighbors_fn: NeighborFn,
    cost_fn: CostFn,
    heuristic_fn: HeuristicFn,
    start: Coord,
    goal: Coord,
) -> SearchResult:
    """A* Search (Module 3.3)."""
    counter = 0
    frontier: List[Tuple[float, int, Coord]] = [(heuristic_fn(start, goal), counter, start)]
    parent: Dict[Coord, Optional[Coord]] = {start: None}
    best_g: Dict[Coord, float] = {start: 0.0}
    explored: Set[Coord] = set()
    explored_order: List[Coord] = []
    max_frontier = 1

    while frontier:
        max_frontier = max(max_frontier, len(frontier))
        _, _, node = heapq.heappop(frontier)
        if node in explored:
            continue
        explored.add(node)
        explored_order.append(node)
        if node == goal:
            path = _reconstruct(parent, goal)
            return SearchResult("A*", True, path, best_g[goal], len(explored_order), max_frontier, explored_order)
        for nxt in neighbors_fn(node):
            new_g = best_g[node] + cost_fn(nxt)
            if nxt not in best_g or new_g < best_g[nxt]:
                best_g[nxt] = new_g
                parent[nxt] = node
                f = new_g + heuristic_fn(nxt, goal)
                counter += 1
                heapq.heappush(frontier, (f, counter, nxt))

    return SearchResult("A*", False, [], 0.0, len(explored_order), max_frontier, explored_order)


def run_search(
    algorithm: str,
    neighbors_fn: NeighborFn,
    cost_fn: CostFn,
    start: Coord,
    goal: Coord,
    heuristic_name: str = "manhattan",
    depth_limit: int = 12,
) -> SearchResult:
    """Unified dispatcher for all Module 2 & 3 search strategies."""
    alg = algorithm.lower()
    h_fn = HEURISTICS.get(heuristic_name.lower(), manhattan)
    if alg == "bfs":
        return bfs(neighbors_fn, cost_fn, start, goal)
    if alg == "dfs":
        return dfs(neighbors_fn, cost_fn, start, goal)
    if alg == "ucs":
        return ucs(neighbors_fn, cost_fn, start, goal)
    if alg == "dls":
        return dls(neighbors_fn, cost_fn, start, goal, limit=depth_limit)
    if alg == "iddfs":
        return iddfs(neighbors_fn, cost_fn, start, goal, max_depth=max(depth_limit, 20))
    if alg in ("greedy", "greedy_bfs", "greedy-bfs"):
        return greedy_bfs(neighbors_fn, cost_fn, h_fn, start, goal)
    if alg in ("astar", "a*"):
        return astar(neighbors_fn, cost_fn, h_fn, start, goal)
    raise ValueError(f"Unknown search algorithm: {algorithm}")
