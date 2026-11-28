let state = null;
let autoTimer = null;

const canvas = document.getElementById("cavern-canvas");
const ctx = canvas.getContext("2d");

async function api(url, method = "GET", body = null) {
  const opts = { method, headers: { "Content-Type": "application/json" } };
  if (body) opts.body = JSON.stringify(body);
  const res = await fetch(url, opts);
  return res.json();
}

function key(r, c) { return `${r},${c}`; }

function renderGrid() {
  if (!state) return;
  const env = state.env;
  const n = env.size;
  const pad = 16;
  const cell = Math.floor((canvas.width - pad * 2) / n);
  ctx.clearRect(0, 0, canvas.width, canvas.height);

  const fog = document.getElementById("chk-fog").checked;
  const visitedSet = new Set(state.visited.map(([r, c]) => key(r, c)));
  const safeSet = new Set(state.safe_cells.map(([r, c]) => key(r, c)));
  const collapseSet = new Set(env.collapses.map(([r, c]) => key(r, c)));
  const gasSet = new Set(env.gas_leaks.map(([r, c]) => key(r, c)));
  const minerSet = new Set(env.miners.map(([r, c]) => key(r, c)));
  const rescuedSet = new Set(env.rescued_miners.map(([r, c]) => key(r, c)));
  const knownCollapse = new Set(state.known_collapses.map(([r, c]) => key(r, c)));
  const knownGas = new Set(state.known_gas.map(([r, c]) => key(r, c)));
  const pathSet = new Set(state.planned_path.map(([r, c]) => key(r, c)));

  for (let r = 0; r < n; r++) {
    for (let c = 0; c < n; c++) {
      const k = key(r, c);
      const x = pad + c * cell;
      const y = pad + r * cell;
      const t = env.terrain[k] || "clear";
      const visible = !fog || visitedSet.has(k) || safeSet.has(k) || knownCollapse.has(k) || knownGas.has(k);

      let bg = "#111827";
      if (visible) {
        if (t === "rubble") bg = "#451a03";
        else if (t === "flooded") bg = "#172554";
        else bg = "#1e293b";
        if (safeSet.has(k) && !visitedSet.has(k)) bg = "#14532d";
        if (visitedSet.has(k)) bg = "#0f3d2e";
      } else if (state.p_risk[k] !== undefined) {
        const risk = state.p_risk[k];
        const red = Math.round(40 + risk * 190);
        bg = `rgb(${red}, 28, 38)`;
      }

      ctx.fillStyle = bg;
      ctx.fillRect(x + 1, y + 1, cell - 2, cell - 2);

      if (pathSet.has(k)) {
        ctx.strokeStyle = "#38bdf8";
        ctx.lineWidth = 2;
        ctx.strokeRect(x + 4, y + 4, cell - 8, cell - 8);
      }

      ctx.fillStyle = "#94a3b8";
      ctx.font = "11px monospace";
      ctx.fillText(`${r},${c}`, x + 4, y + 13);

      if (!visitedSet.has(k) && !safeSet.has(k) && state.p_risk[k] !== undefined) {
        ctx.fillStyle = "#fca5a5";
        ctx.font = "bold 12px monospace";
        ctx.fillText(`P=${Math.round(state.p_risk[k] * 100)}%`, x + 6, y + cell - 8);
      }

      if (visible || !fog) {
        if (collapseSet.has(k)) {
          ctx.fillStyle = "#ef4444";
          ctx.font = "bold 12px sans-serif";
          ctx.fillText("COLLAPSE", x + 6, y + cell / 2 + 4);
        } else if (gasSet.has(k)) {
          ctx.fillStyle = "#c084fc";
          ctx.font = "bold 12px sans-serif";
          ctx.fillText("GAS", x + 12, y + cell / 2 + 4);
        } else if (minerSet.has(k)) {
          ctx.fillStyle = rescuedSet.has(k) ? "#86efac" : "#facc15";
          ctx.font = "bold 13px sans-serif";
          ctx.fillText(rescuedSet.has(k) ? "SAVED" : "MINER", x + 10, y + cell / 2 + 4);
        }
      }
    }
  }

  const [dr, dc] = state.pos;
  const dx = pad + dc * cell + cell / 2;
  const dy = pad + dr * cell + cell / 2;
  ctx.beginPath();
  ctx.arc(dx, dy, Math.max(10, cell * 0.24), 0, Math.PI * 2);
  ctx.fillStyle = state.alive ? "#38bdf8" : "#ef4444";
  ctx.fill();
  ctx.strokeStyle = "#ffffff";
  ctx.lineWidth = 2;
  ctx.stroke();
}

function renderPanels() {
  if (!state) return;
  const env = state.env;
  const pill = document.getElementById("pill-status");
  pill.textContent = !state.alive ? "DRONE LOST" : state.done ? "COMPLETE" : "ACTIVE";
  pill.style.color = !state.alive ? "#f87171" : state.done ? "#4ade80" : "#38bdf8";

  document.getElementById("pill-rescued").textContent =
    `Miners: ${env.rescued_miners.length}/${env.miners.length}`;
  document.getElementById("pill-cost").textContent =
    `Cost: ${state.total_cost} (Steps: ${state.steps})`;

  const entries = Object.entries(state.p_risk);
  if (entries.length === 0) {
    document.getElementById("bayes-table").innerHTML = "<p class='hint'>No uncertain frontier cells.</p>";
  } else {
    let html = "<table><tr><th>Cell</th><th>P(Collapse|E)</th><th>P(Gas|E)</th><th>P(Hazard|E)</th></tr>";
    for (const [k, r] of entries) {
      html += `<tr><td>(${k})</td><td>${((state.p_collapse[k] || 0) * 100).toFixed(1)}%</td><td>${((state.p_gas[k] || 0) * 100).toFixed(1)}%</td><td><b>${(r * 100).toFixed(1)}%</b></td></tr>`;
    }
    html += "</table>";
    document.getElementById("bayes-table").innerHTML = html;
  }

  const logBox = document.getElementById("agent-log");
  logBox.textContent = state.logs
    .slice()
    .reverse()
    .map((l) => `#${l.step} (${l.pos[0]},${l.pos[1]}) [${l.action}] ${l.reasoning}`)
    .join("\n");

  document.getElementById("kb-out").textContent = state.kb_clauses.join("\n") || "(empty)";
}

async function refreshState() {
  state = await api("/api/state");
  renderGrid();
  renderPanels();
}

async function stepOnce() {
  state = await api("/api/step", "POST", {
    agent_type: document.getElementById("sel-agent").value,
    search_alg: document.getElementById("sel-search").value,
    heuristic: document.getElementById("sel-heuristic").value,
  });
  renderGrid();
  renderPanels();
  if (state.done && autoTimer) {
    clearInterval(autoTimer);
    autoTimer = null;
    document.getElementById("btn-run").textContent = "Auto Run";
  }
}

document.getElementById("btn-step").onclick = stepOnce;
document.getElementById("btn-reset").onclick = async () => {
  if (autoTimer) { clearInterval(autoTimer); autoTimer = null; document.getElementById("btn-run").textContent = "Auto Run"; }
  state = await api("/api/reset", "POST", {
    scenario: document.getElementById("sel-scenario").value,
    agent_type: document.getElementById("sel-agent").value,
    search_alg: document.getElementById("sel-search").value,
    heuristic: document.getElementById("sel-heuristic").value,
    stochastic: document.getElementById("chk-stochastic").checked,
    seed: Math.floor(Math.random() * 10000),
  });
  renderGrid();
  renderPanels();
};

document.getElementById("btn-run").onclick = () => {
  if (autoTimer) {
    clearInterval(autoTimer);
    autoTimer = null;
    document.getElementById("btn-run").textContent = "Auto Run";
    return;
  }
  document.getElementById("btn-run").textContent = "Pause";
  autoTimer = setInterval(stepOnce, 320);
};

document.getElementById("chk-fog").onchange = renderGrid;

document.querySelectorAll(".tab").forEach((btn) => {
  btn.onclick = () => {
    document.querySelectorAll(".tab").forEach((b) => b.classList.remove("active"));
    document.querySelectorAll(".tab-body").forEach((b) => b.classList.remove("active"));
    btn.classList.add("active");
    document.getElementById(btn.dataset.tab).classList.add("active");
  };
});

document.getElementById("btn-bench").onclick = async () => {
  const data = await api("/api/benchmark_search", "POST", {
    heuristic: document.getElementById("sel-heuristic").value,
  });
  let html = `<table><tr><th>Algorithm</th><th>Found</th><th>Cost</th><th>Expanded</th><th>Max Frontier</th></tr>`;
  for (const r of data.results) {
    html += `<tr><td>${r.algorithm}</td><td>${r.found ? "Yes" : "No"}</td><td>${r.cost}</td><td>${r.nodes_expanded}</td><td>${r.max_frontier}</td></tr>`;
  }
  html += "</table>";
  document.getElementById("bench-results").innerHTML = html;
};

document.getElementById("btn-opt").onclick = async () => {
  const data = await api("/api/optimize_tour", "POST", {});
  const hc = data.hill_climbing;
  const ga = data.genetic_algorithm;
  document.getElementById("opt-summary").innerHTML = `
    <table>
      <tr><th>Algorithm</th><th>Best Cost</th><th>Best Visit Order</th></tr>
      <tr><td>Hill Climbing (6 restarts)</td><td>${hc.best_cost}</td><td>${hc.best_order.map((p) => `(${p[0]},${p[1]})`).join(" -> ")}</td></tr>
      <tr><td>Genetic Algorithm (50 gen)</td><td>${ga.best_cost}</td><td>${ga.best_order.map((p) => `(${p[0]},${p[1]})`).join(" -> ")}</td></tr>
    </table>`;

  const gc = document.getElementById("ga-chart");
  const gctx = gc.getContext("2d");
  gctx.clearRect(0, 0, gc.width, gc.height);
  const vals = ga.history;
  const avg = ga.avg_history;
  if (!vals.length) return;
  const maxV = Math.max(...avg, ...vals);
  const minV = Math.min(...vals) * 0.9;
  const plotLine = (arr, color) => {
    gctx.beginPath();
    arr.forEach((v, i) => {
      const x = 25 + (i / Math.max(1, arr.length - 1)) * (gc.width - 40);
      const y = gc.height - 20 - ((v - minV) / Math.max(1e-6, maxV - minV)) * (gc.height - 40);
      if (i === 0) gctx.moveTo(x, y);
      else gctx.lineTo(x, y);
    });
    gctx.strokeStyle = color;
    gctx.lineWidth = 2;
    gctx.stroke();
  };
  plotLine(avg, "#f59e0b");
  plotLine(vals, "#22c55e");
  gctx.fillStyle = "#94a3b8";
  gctx.font = "11px sans-serif";
  gctx.fillText("GA Convergence (Green = Best, Amber = Avg)", 28, 15);
};

document.getElementById("btn-unify").onclick = async () => {
  const res = await api("/api/unify", "POST", {
    expr1: document.getElementById("inp-u1").value,
    expr2: document.getElementById("inp-u2").value,
  });
  document.getElementById("unify-out").textContent = JSON.stringify(res, null, 2);
};

document.getElementById("btn-fol").onclick = async () => {
  const res = await api("/api/fol");
  document.getElementById("fol-out").textContent =
    `Facts: ${res.num_facts} | Query: ${res.query}\n` +
    `FC Matches: ${JSON.stringify(res.fc_matches)}\n` +
    `BC Matches: ${JSON.stringify(res.bc_matches)}\n\n` +
    `-- Forward Chaining Trace --\n${res.fc_trace.join("\n")}\n\n` +
    `-- Backward Chaining Trace --\n${res.bc_trace.join("\n")}`;
};

refreshState();
