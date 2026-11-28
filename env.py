"""Subterranean Mine-Rescue (STRATA-9) environment modeling (Module 1.4-1.6)."""

from __future__ import annotations

from dataclasses import dataclass, field
import random
from typing import Dict, List, Set, Tuple

Coord = Tuple[int, int]

TERRAIN_COSTS: Dict[str, int] = {
    "clear": 1,
    "rubble": 3,
    "flooded": 5,
}


@dataclass
class Percept:
    """Sensor readings at a cavern cell."""

    tremor: bool = False       # Adjacent to roof collapse
    gas_odor: bool = False     # Adjacent to methane leak
    thermal_ping: bool = False # Adjacent to or on a trapped miner
    on_miner: bool = False     # Miner located in current cell
    at_exit: bool = False      # Surface shaft (0, 0)
    terrain: str = "clear"
    terrain_cost: int = 1

    def to_dict(self) -> dict:
        return {
            "tremor": self.tremor,
            "gas_odor": self.gas_odor,
            "thermal_ping": self.thermal_ping,
            "on_miner": self.on_miner,
            "at_exit": self.at_exit,
            "terrain": self.terrain,
            "terrain_cost": self.terrain_cost,
        }


@dataclass
class CavernEnv:
    """N x N subterranean cavern environment with hazards, terrain costs, and miners."""

    size: int = 6
    start: Coord = (0, 0)
    collapses: Set[Coord] = field(default_factory=set)
    gas_leaks: Set[Coord] = field(default_factory=set)
    miners: Set[Coord] = field(default_factory=set)
    rescued_miners: Set[Coord] = field(default_factory=set)
    terrain: Dict[Coord, str] = field(default_factory=dict)
    stochastic_sensors: bool = False
    sensor_noise: float = 0.08
    seed: int = 42

    def __post_init__(self) -> None:
        self._rng = random.Random(self.seed)
        if not self.terrain:
            self.terrain = {(r, c): "clear" for r in range(self.size) for c in range(self.size)}

    def in_bounds(self, pos: Coord) -> bool:
        r, c = pos
        return 0 <= r < self.size and 0 <= c < self.size

    def neighbors(self, pos: Coord) -> List[Coord]:
        r, c = pos
        candidates = [(r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1)]
        return [p for p in candidates if self.in_bounds(p)]

    def step_cost(self, pos: Coord) -> int:
        t = self.terrain.get(pos, "clear")
        return TERRAIN_COSTS.get(t, 1)

    def is_hazardous(self, pos: Coord) -> bool:
        return pos in self.collapses or pos in self.gas_leaks

    def percepts_at(self, pos: Coord) -> Percept:
        """Compute sensor percepts at `pos`, optionally with stochastic noise."""
        nbrs = self.neighbors(pos)
        tremor = any(n in self.collapses for n in nbrs)
        gas_odor = any(n in self.gas_leaks for n in nbrs)
        thermal_ping = pos in self.miners or any(n in self.miners for n in nbrs)

        if self.stochastic_sensors:
            if self._rng.random() < self.sensor_noise:
                tremor = not tremor
            if self._rng.random() < self.sensor_noise:
                gas_odor = not gas_odor

        t_name = self.terrain.get(pos, "clear")
        return Percept(
            tremor=tremor,
            gas_odor=gas_odor,
            thermal_ping=thermal_ping,
            on_miner=pos in self.miners and pos not in self.rescued_miners,
            at_exit=pos == self.start,
            terrain=t_name,
            terrain_cost=TERRAIN_COSTS.get(t_name, 1),
        )

    def rescue_at(self, pos: Coord) -> bool:
        if pos in self.miners and pos not in self.rescued_miners:
            self.rescued_miners.add(pos)
            return True
        return False

    def to_dict(self) -> dict:
        return {
            "size": self.size,
            "start": list(self.start),
            "collapses": [list(p) for p in sorted(self.collapses)],
            "gas_leaks": [list(p) for p in sorted(self.gas_leaks)],
            "miners": [list(p) for p in sorted(self.miners)],
            "rescued_miners": [list(p) for p in sorted(self.rescued_miners)],
            "terrain": {f"{r},{c}": v for (r, c), v in self.terrain.items()},
            "stochastic_sensors": self.stochastic_sensors,
        }

    @classmethod
    def preset(cls, name: str = "classic_rescue", stochastic: bool = False) -> "CavernEnv":
        """Create curated scenarios showcasing logic, search, and uncertainty."""
        if name == "ambiguous_junction":
            terrain = {(r, c): "clear" for r in range(6) for c in range(6)}
            for cell in [(1, 1), (2, 1), (3, 2)]:
                terrain[cell] = "rubble"
            for cell in [(0, 3), (4, 1)]:
                terrain[cell] = "flooded"
            return cls(
                size=6,
                collapses={(2, 2), (4, 3)},
                gas_leaks={(1, 4), (3, 0)},
                miners={(3, 4), (5, 2), (1, 5)},
                terrain=terrain,
                stochastic_sensors=stochastic,
                seed=7,
            )

        if name == "multi_miner_ga":
            terrain = {(r, c): "clear" for r in range(7) for c in range(7)}
            for cell in [(1, 2), (2, 4), (4, 2), (5, 4), (3, 1)]:
                terrain[cell] = "rubble"
            for cell in [(2, 2), (4, 5)]:
                terrain[cell] = "flooded"
            return cls(
                size=7,
                collapses={(1, 3), (3, 4), (5, 1)},
                gas_leaks={(2, 0), (4, 3), (0, 5)},
                miners={(0, 4), (2, 5), (4, 1), (5, 5), (6, 3)},
                terrain=terrain,
                stochastic_sensors=stochastic,
                seed=21,
            )

        # Default: classic_rescue (6x6)
        terrain = {(r, c): "clear" for r in range(6) for c in range(6)}
        for cell in [(0, 2), (2, 1), (3, 3)]:
            terrain[cell] = "rubble"
        for cell in [(1, 3), (4, 2)]:
            terrain[cell] = "flooded"
        return cls(
            size=6,
            collapses={(2, 0), (3, 4), (4, 1)},
            gas_leaks={(1, 4), (4, 4)},
            miners={(2, 3), (5, 2), (0, 5)},
            terrain=terrain,
            stochastic_sensors=stochastic,
            seed=42,
        )

    @classmethod
    def random_cavern(cls, size: int = 6, seed: int = 42, stochastic: bool = False) -> "CavernEnv":
        rng = random.Random(seed)
        protected = {(0, 0), (0, 1), (1, 0)}
        cells = [(r, c) for r in range(size) for c in range(size) if (r, c) not in protected]
        rng.shuffle(cells)

        n_collapse = max(2, size // 2)
        n_gas = max(1, size // 3)
        n_miners = max(2, size // 2)

        collapses = set(cells[:n_collapse])
        gas_leaks = set(cells[n_collapse : n_collapse + n_gas])
        miners = set(cells[n_collapse + n_gas : n_collapse + n_gas + n_miners])

        terrain: Dict[Coord, str] = {}
        for r in range(size):
            for c in range(size):
                p = rng.random()
                if (r, c) in protected:
                    terrain[(r, c)] = "clear"
                elif p < 0.15:
                    terrain[(r, c)] = "flooded"
                elif p < 0.35:
                    terrain[(r, c)] = "rubble"
                else:
                    terrain[(r, c)] = "clear"

        return cls(
            size=size,
            collapses=collapses,
            gas_leaks=gas_leaks,
            miners=miners,
            terrain=terrain,
            stochastic_sensors=stochastic,
            seed=seed,
        )
