"""Zero-dependency HTTP server & JSON API for STRATA-9 AI Mine-Rescue Simulator."""

from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
from typing import Any, Dict, List
from urllib.parse import urlparse

from agents import StrataAgent
from env import CavernEnv
from local_search import genetic_algorithm_rescue, hill_climbing_rescue
from logic import parse_atom, unify
from search import manhattan, run_search

STATIC_DIR = Path(__file__).resolve().parent / "static"


class SimState:
    def __init__(self) -> None:
        self.env = CavernEnv.preset("classic_rescue")
        self.agent = StrataAgent(self.env, agent_type="utility_based", search_alg="astar")

    def reset(self, cfg: Dict[str, Any]) -> dict:
        scenario = cfg.get("scenario", "classic_rescue")
        stochastic = bool(cfg.get("stochastic", False))
        seed = int(cfg.get("seed", 42))
        size = int(cfg.get("size", 6))
        if scenario == "random":
            self.env = CavernEnv.random_cavern(size=max(4, min(size, 10)), seed=seed, stochastic=stochastic)
        else:
            self.env = CavernEnv.preset(scenario, stochastic=stochastic)
        self.agent = StrataAgent(
            self.env,
            agent_type=cfg.get("agent_type", "utility_based"),
            search_alg=cfg.get("search_alg", "astar"),
            heuristic=cfg.get("heuristic", "manhattan"),
            risk_threshold=float(cfg.get("risk_threshold", 0.45)),
        )
        return self.agent.state_dict()


SIM = SimState()


class StrataHandler(BaseHTTPRequestHandler):
    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        pass

    def _send_json(self, data: Any, status: int = 200) -> None:
        body = json.dumps(data).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _read_json(self) -> Dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0"))
        if length == 0:
            return {}
        return json.loads(self.rfile.read(length).decode("utf-8"))

    def do_GET(self) -> None:  # noqa: N802
        path = urlparse(self.path).path
        if path == "/api/state":
            self._send_json(SIM.agent.state_dict())
            return
        if path == "/api/fol":
            self._send_json(SIM.agent.fol_snapshot())
            return

        if path == "/" or path == "":
            path = "/index.html"
        target = (STATIC_DIR / path.lstrip("/")).resolve()
        if not str(target).startswith(str(STATIC_DIR)) or not target.is_file():
            self.send_error(404, "Not found")
            return
        ctype = "text/html; charset=utf-8"
        if target.suffix == ".js":
            ctype = "application/javascript; charset=utf-8"
        elif target.suffix == ".css":
            ctype = "text/css; charset=utf-8"
        data = target.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_POST(self) -> None:  # noqa: N802
        path = urlparse(self.path).path
        body = self._read_json()

        if path == "/api/reset":
            self._send_json(SIM.reset(body))
            return

        if path == "/api/step":
            if "agent_type" in body:
                SIM.agent.agent_type = body["agent_type"]
            if "search_alg" in body:
                SIM.agent.search_alg = body["search_alg"]
            if "heuristic" in body:
                SIM.agent.heuristic = body["heuristic"]
            SIM.agent.step()
            self._send_json(SIM.agent.state_dict())
            return

        if path == "/api/benchmark_search":
            env = SIM.env
            goal = sorted(env.miners)[0] if env.miners else (env.size - 1, env.size - 1)
            heur = body.get("heuristic", "manhattan")

            def open_nbrs(c: tuple[int, int]) -> List[tuple[int, int]]:
                return [n for n in env.neighbors(c) if not env.is_hazardous(n)]

            algs = ["bfs", "dfs", "ucs", "dls", "iddfs", "greedy_bfs", "astar"]
            results = [
                run_search(a, open_nbrs, env.step_cost, env.start, goal, heuristic_name=heur, depth_limit=env.size * 2).to_dict()
                for a in algs
            ]
            self._send_json({"start": list(env.start), "goal": list(goal), "results": results})
            return

        if path == "/api/optimize_tour":
            env = SIM.env
            miners = sorted(env.miners)

            def astar_dist(a: tuple[int, int], b: tuple[int, int]) -> float:
                res = run_search(
                    "astar",
                    lambda c: [n for n in env.neighbors(c) if not env.is_hazardous(n)],
                    env.step_cost,
                    a,
                    b,
                )
                return res.cost if res.found else manhattan(a, b) * 5.0

            hc = hill_climbing_rescue(env.start, miners, astar_dist, restarts=6)
            ga = genetic_algorithm_rescue(env.start, miners, astar_dist, pop_size=30, generations=50)
            self._send_json({"hill_climbing": hc.to_dict(), "genetic_algorithm": ga.to_dict()})
            return

        if path == "/api/unify":
            try:
                a1 = parse_atom(body.get("expr1", "Rescue(?x, C_2_3)"))
                a2 = parse_atom(body.get("expr2", "Rescue(Drone1, ?y)"))
                theta = unify(a1, a2)
                if theta is None:
                    self._send_json({"unified": False, "substitution": None})
                else:
                    self._send_json({"unified": True, "substitution": {k: str(v) for k, v in theta.items()}})
            except Exception as exc:  # noqa: BLE001
                self._send_json({"error": str(exc)}, status=400)
            return

        self.send_error(404, "Unknown endpoint")


def main(host: str = "127.0.0.1", port: int = 8765) -> None:
    server = ThreadingHTTPServer((host, port), StrataHandler)
    print(f"STRATA-9 AI Simulator running at http://{host}:{port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down STRATA-9 server.")
        server.server_close()


if __name__ == "__main__":
    main()
