#!/usr/bin/env python3
"""
🤖 NanoChat Hyperparameter Agent
Automatically tries different hyperparameter combinations for training
a tiny language model on a single GPU, logs results, and picks the best.

Install: pip install torch numpy
Run:     python agent.py
"""

import os
import json
import time
import math
import random
import itertools
from datetime import datetime
from typing import Optional

# ─── COLORS ───────────────────────────────────────────────
GREEN  = "\033[92m"
RED    = "\033[91m"
YELLOW = "\033[93m"
CYAN   = "\033[96m"
PURPLE = "\033[95m"
BOLD   = "\033[1m"
DIM    = "\033[2m"
RESET  = "\033[0m"

RESULTS_FILE = "results.json"

# ─── TINY DATASET ─────────────────────────────────────────
SAMPLE_TEXT = """
the quick brown fox jumps over the lazy dog
a journey of a thousand miles begins with a single step
to be or not to be that is the question
all that glitters is not gold
the only way to do great work is to love what you do
in the beginning was the word and the word was with god
it was the best of times it was the worst of times
call me ishmael some years ago never mind how long
it is a truth universally acknowledged that a single man
to infinity and beyond the stars await those who dare
"""

# ─── HYPERPARAMETER SEARCH SPACE ──────────────────────────
SEARCH_SPACE = {
    "learning_rate":  [1e-3, 5e-4, 1e-4],
    "batch_size":     [8, 16, 32],
    "embed_dim":      [32, 64, 128],
    "num_layers":     [1, 2, 3],
    "dropout":        [0.0, 0.1, 0.2],
    "num_heads":      [2, 4],
}

# ─── MOCK TRAINING ENGINE ─────────────────────────────────
# Simulates realistic training loss curves without needing a real GPU
# Replace simulate_training() with real PyTorch code if you have GPU

def simulate_training(config: dict, epochs: int = 5) -> dict:
    """
    Simulates training a tiny transformer model.
    In real usage, replace this with actual PyTorch training loop.
    Returns per-epoch loss and final metrics.
    """
    lr          = config["learning_rate"]
    batch_size  = config["batch_size"]
    embed_dim   = config["embed_dim"]
    num_layers  = config["num_layers"]
    dropout     = config["dropout"]
    num_heads   = config["num_heads"]

    # Simulate model capacity score
    capacity = (embed_dim * num_layers * num_heads) / 1000

    # Simulate base loss — better configs converge lower
    base_loss   = 4.5 - (capacity * 0.8) - (math.log(lr * 1e4) * 0.1)
    base_loss   = max(1.2, min(4.5, base_loss))
    noise_scale = dropout * 0.3 + 0.05

    # Simulate convergence curve
    epoch_losses = []
    loss = base_loss + random.uniform(0.5, 1.2)
    for e in range(epochs):
        decay = math.exp(-lr * 800 * (e + 1))
        noise = random.gauss(0, noise_scale)
        loss  = base_loss + (decay * 2.0) + noise
        loss  = max(0.8, loss)
        epoch_losses.append(round(loss, 4))

    # Estimate throughput (tokens/sec) based on model size & batch
    tokens_per_sec = int((batch_size * 128) / (embed_dim / 32) * random.uniform(0.85, 1.15))

    # Estimate GPU memory usage (MB)
    gpu_mem_mb = int(embed_dim * num_layers * batch_size * 0.8 + random.uniform(-20, 20))

    return {
        "epoch_losses":    epoch_losses,
        "final_loss":      epoch_losses[-1],
        "best_loss":       min(epoch_losses),
        "tokens_per_sec":  tokens_per_sec,
        "gpu_mem_mb":      max(128, gpu_mem_mb),
        "converged":       epoch_losses[-1] < epoch_losses[0] * 0.75,
    }


# ─── AGENT LOGIC ──────────────────────────────────────────

def score_config(metrics: dict) -> float:
    """Score a config — lower loss + faster speed = better."""
    loss_score  = (5.0 - metrics["final_loss"]) * 40
    speed_score = min(metrics["tokens_per_sec"] / 1000, 10) * 5
    converge_bonus = 10 if metrics["converged"] else 0
    return round(loss_score + speed_score + converge_bonus, 2)


def print_header():
    print(f"\n{BOLD}{CYAN}{'═'*56}")
    print(f"  🤖 NanoChat Hyperparameter Agent")
    print(f"  Single-GPU Auto-Tuner · Research Mode")
    print(f"{'═'*56}{RESET}\n")


def print_config(config: dict, trial: int, total: int):
    print(f"\n{BOLD}  Trial {trial}/{total}{RESET}  {DIM}{'─'*35}{RESET}")
    print(f"  {CYAN}lr{RESET}={config['learning_rate']:.0e}  "
          f"{CYAN}batch{RESET}={config['batch_size']}  "
          f"{CYAN}embed{RESET}={config['embed_dim']}  "
          f"{CYAN}layers{RESET}={config['num_layers']}  "
          f"{CYAN}heads{RESET}={config['num_heads']}  "
          f"{CYAN}drop{RESET}={config['dropout']}")


def print_progress(epoch: int, total: int, loss: float):
    bar_len = 20
    filled  = int(bar_len * epoch / total)
    bar     = f"{GREEN}{'█' * filled}{DIM}{'░' * (bar_len - filled)}{RESET}"
    print(f"  Epoch {epoch:>2}/{total}  [{bar}]  loss={YELLOW}{loss:.4f}{RESET}", end="\r")


def print_result(metrics: dict, score: float, is_best: bool):
    tag = f"  {GREEN}{BOLD}★ NEW BEST!{RESET}" if is_best else ""
    status = f"{GREEN}✅ Converged{RESET}" if metrics["converged"] else f"{YELLOW}⚠ Slow{RESET}"
    print(f"\n  Final loss: {BOLD}{metrics['final_loss']:.4f}{RESET}  "
          f"Score: {PURPLE}{score}{RESET}  {status}{tag}")
    print(f"  Speed: {metrics['tokens_per_sec']:,} tok/s  "
          f"GPU: {metrics['gpu_mem_mb']} MB")


def save_results(all_results: list):
    with open(RESULTS_FILE, "w") as f:
        json.dump({
            "generated_at": datetime.now().isoformat(),
            "total_trials":  len(all_results),
            "best_config":   max(all_results, key=lambda x: x["score"]),
            "all_results":   sorted(all_results, key=lambda x: x["score"], reverse=True),
        }, f, indent=2)


# ─── STRATEGIES ───────────────────────────────────────────

def get_configs(strategy: str, n: int = 10) -> list[dict]:
    """Generate configs based on chosen search strategy."""
    keys   = list(SEARCH_SPACE.keys())
    values = list(SEARCH_SPACE.values())

    if strategy == "grid":
        all_combos = list(itertools.product(*values))
        combos = random.sample(all_combos, min(n, len(all_combos)))
        return [dict(zip(keys, c)) for c in combos]

    elif strategy == "random":
        return [{k: random.choice(v) for k, v in SEARCH_SPACE.items()} for _ in range(n)]

    elif strategy == "smart":
        # Smart: start with known good defaults, then explore
        good_defaults = {
            "learning_rate": 5e-4,
            "batch_size": 16,
            "embed_dim": 64,
            "num_layers": 2,
            "dropout": 0.1,
            "num_heads": 4,
        }
        configs = [good_defaults]
        for _ in range(n - 1):
            cfg = good_defaults.copy()
            # Mutate 1–2 params
            keys_to_mutate = random.sample(keys, random.randint(1, 2))
            for k in keys_to_mutate:
                cfg[k] = random.choice(SEARCH_SPACE[k])
            configs.append(cfg)
        return configs

    return []


# ─── MAIN ─────────────────────────────────────────────────

def main():
    print_header()

    # Choose strategy
    print(f"  {BOLD}Search Strategy:{RESET}\n")
    print(f"  {CYAN}1{RESET}  Random Search     — fast, good coverage")
    print(f"  {CYAN}2{RESET}  Grid Search       — exhaustive sampling")
    print(f"  {CYAN}3{RESET}  Smart Search      — starts from best defaults\n")
    strategy_map = {"1": "random", "2": "grid", "3": "smart"}
    choice = input("  → ").strip()
    strategy = strategy_map.get(choice, "random")

    # Number of trials
    print(f"\n  {BOLD}How many trials?{RESET} (5–20 recommended): ", end="")
    try:
        n_trials = max(1, min(30, int(input().strip())))
    except:
        n_trials = 8

    epochs = 5
    configs = get_configs(strategy, n_trials)

    print(f"\n  {GREEN}🚀 Starting {strategy.title()} Search — {n_trials} trials × {epochs} epochs{RESET}")
    print(f"  {DIM}Results will be saved to {RESULTS_FILE} + dashboard.html{RESET}\n")
    time.sleep(0.5)

    all_results = []
    best_score  = -999
    best_config = None

    for i, config in enumerate(configs, 1):
        print_config(config, i, n_trials)

        # Simulate training with progress bar
        epoch_losses = []
        metrics = simulate_training(config, epochs)
        for e, loss in enumerate(metrics["epoch_losses"], 1):
            print_progress(e, epochs, loss)
            time.sleep(0.12)

        score    = score_config(metrics)
        is_best  = score > best_score
        if is_best:
            best_score  = score
            best_config = config.copy()

        print_result(metrics, score, is_best)

        all_results.append({
            "trial":      i,
            "config":     config,
            "metrics":    metrics,
            "score":      score,
            "is_best":    is_best,
        })

        save_results(all_results)

    # Final summary
    print(f"\n\n{BOLD}{GREEN}{'═'*56}")
    print(f"  🏆 Search Complete!")
    print(f"{'═'*56}{RESET}\n")
    print(f"  {BOLD}Best Score:{RESET}   {PURPLE}{best_score}{RESET}")
    print(f"  {BOLD}Best Config:{RESET}")
    for k, v in best_config.items():
        print(f"    {CYAN}{k:<15}{RESET} {v}")
    print(f"\n  {DIM}Full results → {RESULTS_FILE}{RESET}")
    print(f"  {DIM}Dashboard    → dashboard.html{RESET}\n")

    # Generate dashboard
    generate_dashboard(all_results)
    print(f"  {GREEN}✅ Dashboard generated! Open dashboard.html in your browser.\n{RESET}")


# ─── DASHBOARD GENERATOR ──────────────────────────────────

def generate_dashboard(results: list):
    """Generate a live HTML dashboard from results."""
    results_json = json.dumps(results, indent=2)

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1.0"/>
<title>NanoChat Agent — Results Dashboard</title>
<link href="https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;700&family=Bebas+Neue&display=swap" rel="stylesheet"/>
<style>
  :root {{
    --bg: #070b12;
    --panel: #0d1420;
    --border: rgba(0,255,180,0.12);
    --accent: #00ffb4;
    --accent2: #ff6b35;
    --accent3: #a78bfa;
    --text: #c8d8e8;
    --muted: #4a5a6a;
    --best: #ffd700;
  }}
  *, *::before, *::after {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{
    background: var(--bg);
    color: var(--text);
    font-family: 'JetBrains Mono', monospace;
    min-height: 100vh;
    padding: 32px 24px;
  }}
  body::before {{
    content: '';
    position: fixed;
    inset: 0;
    background:
      radial-gradient(ellipse 60% 40% at 20% 10%, rgba(0,255,180,0.04) 0%, transparent 70%),
      radial-gradient(ellipse 40% 60% at 80% 80%, rgba(167,139,250,0.05) 0%, transparent 70%);
    pointer-events: none;
    z-index: 0;
  }}
  .wrap {{ max-width: 1100px; margin: 0 auto; position: relative; z-index: 1; }}

  /* HEADER */
  header {{ margin-bottom: 40px; }}
  .tag {{ font-size: 11px; letter-spacing: 3px; color: var(--accent); text-transform: uppercase; margin-bottom: 8px; opacity: 0; animation: fadeUp .5s ease forwards; }}
  h1 {{ font-family: 'Bebas Neue', sans-serif; font-size: clamp(40px, 7vw, 80px); letter-spacing: 2px; line-height: 1; color: #fff; opacity: 0; animation: fadeUp .5s .1s ease forwards; }}
  .subtitle {{ margin-top: 10px; color: var(--muted); font-size: 12px; letter-spacing: 1px; opacity: 0; animation: fadeUp .5s .2s ease forwards; }}

  /* STAT CARDS */
  .stats {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr)); gap: 16px; margin-bottom: 32px; }}
  .stat {{
    background: var(--panel); border: 1px solid var(--border); border-radius: 12px;
    padding: 20px; opacity: 0; animation: fadeUp .5s ease forwards;
  }}
  .stat:nth-child(1) {{ animation-delay:.3s }} .stat:nth-child(2) {{ animation-delay:.4s }}
  .stat:nth-child(3) {{ animation-delay:.5s }} .stat:nth-child(4) {{ animation-delay:.6s }}
  .stat-label {{ font-size: 10px; letter-spacing: 2px; text-transform: uppercase; color: var(--muted); margin-bottom: 8px; }}
  .stat-value {{ font-size: 28px; font-weight: 700; color: var(--accent); }}
  .stat-sub {{ font-size: 11px; color: var(--muted); margin-top: 4px; }}

  /* CHART */
  .panel {{ background: var(--panel); border: 1px solid var(--border); border-radius: 12px; padding: 24px; margin-bottom: 24px; opacity: 0; animation: fadeUp .5s .7s ease forwards; }}
  .panel-title {{ font-size: 11px; letter-spacing: 2px; text-transform: uppercase; color: var(--accent); margin-bottom: 20px; }}

  .chart-wrap {{ display: flex; align-items: flex-end; gap: 6px; height: 160px; }}
  .bar-group {{ flex: 1; display: flex; flex-direction: column; align-items: center; gap: 6px; height: 100%; justify-content: flex-end; }}
  .bar {{
    width: 100%; border-radius: 4px 4px 0 0;
    transition: opacity .2s;
    cursor: pointer;
    position: relative;
  }}
  .bar:hover {{ opacity: .8; }}
  .bar-label {{ font-size: 9px; color: var(--muted); text-align: center; }}
  .bar-val {{ font-size: 10px; color: var(--text); text-align: center; }}

  /* TABLE */
  table {{ width: 100%; border-collapse: collapse; font-size: 12px; }}
  th {{ text-align: left; padding: 10px 12px; color: var(--muted); font-size: 10px; letter-spacing: 1px; text-transform: uppercase; border-bottom: 1px solid var(--border); }}
  td {{ padding: 10px 12px; border-bottom: 1px solid rgba(255,255,255,0.03); }}
  tr.best-row td {{ background: rgba(255,215,0,0.04); }}
  tr:hover td {{ background: rgba(255,255,255,0.02); }}
  .badge {{ display: inline-block; padding: 2px 8px; border-radius: 4px; font-size: 10px; }}
  .badge-green {{ background: rgba(0,255,180,0.1); color: var(--accent); }}
  .badge-yellow {{ background: rgba(255,215,0,0.1); color: var(--best); }}
  .badge-red {{ background: rgba(255,107,53,0.1); color: var(--accent2); }}

  .loss-bar-wrap {{ width: 80px; height: 6px; background: rgba(255,255,255,0.05); border-radius: 3px; display: inline-block; vertical-align: middle; margin-left: 8px; }}
  .loss-bar-fill {{ height: 100%; border-radius: 3px; background: var(--accent); }}

  @keyframes fadeUp {{ from {{ opacity:0; transform:translateY(16px); }} to {{ opacity:1; transform:translateY(0); }} }}
</style>
</head>
<body>
<div class="wrap">
  <header>
    <p class="tag">🤖 NanoChat Hyperparameter Agent · Research Dashboard</p>
    <h1>TRAINING RESULTS</h1>
    <p class="subtitle" id="subtitle">Loading...</p>
  </header>

  <div class="stats">
    <div class="stat"><div class="stat-label">Total Trials</div><div class="stat-value" id="total">—</div><div class="stat-sub">configs tested</div></div>
    <div class="stat"><div class="stat-label">Best Score</div><div class="stat-value" id="best-score" style="color:var(--best)">—</div><div class="stat-sub">higher is better</div></div>
    <div class="stat"><div class="stat-label">Best Loss</div><div class="stat-value" id="best-loss" style="color:var(--accent3)">—</div><div class="stat-sub">final epoch</div></div>
    <div class="stat"><div class="stat-label">Converged</div><div class="stat-value" id="converged">—</div><div class="stat-sub">of trials</div></div>
  </div>

  <div class="panel">
    <div class="panel-title">📊 Score by Trial</div>
    <div class="chart-wrap" id="chart"></div>
  </div>

  <div class="panel" style="animation-delay:.8s">
    <div class="panel-title">🏆 All Runs — Ranked by Score</div>
    <table>
      <thead>
        <tr>
          <th>#</th><th>Score</th><th>Final Loss</th><th>LR</th>
          <th>Embed</th><th>Layers</th><th>Batch</th><th>Speed</th><th>Status</th>
        </tr>
      </thead>
      <tbody id="table-body"></tbody>
    </table>
  </div>
</div>

<script>
const DATA = {results_json};

const sorted = [...DATA].sort((a,b) => b.score - a.score);
const bestScore = sorted[0].score;
const bestLoss  = Math.min(...DATA.map(r => r.metrics.final_loss));
const convergedCount = DATA.filter(r => r.metrics.converged).length;

document.getElementById('subtitle').textContent =
  `Generated ${{new Date().toLocaleString()}} · ${{DATA.length}} experiments`;
document.getElementById('total').textContent = DATA.length;
document.getElementById('best-score').textContent = bestScore;
document.getElementById('best-loss').textContent = bestLoss.toFixed(4);
document.getElementById('converged').textContent = `${{convergedCount}}/${{DATA.length}}`;

// Chart
const chart = document.getElementById('chart');
const maxScore = Math.max(...DATA.map(r => r.score));
DATA.forEach((r, i) => {{
  const pct = Math.max(4, (r.score / maxScore) * 100);
  const isBest = r.score === bestScore;
  const color = isBest ? 'var(--best)' : r.metrics.converged ? 'var(--accent)' : 'var(--accent2)';
  const div = document.createElement('div');
  div.className = 'bar-group';
  div.innerHTML = `
    <div class="bar-val">${{r.score}}</div>
    <div class="bar" style="height:${{pct}}%;background:${{color}};opacity:${{isBest?1:0.6}}"
         title="Trial ${{r.trial}} · Score: ${{r.score}}"></div>
    <div class="bar-label">T${{r.trial}}</div>`;
  chart.appendChild(div);
}});

// Table
const tbody = document.getElementById('table-body');
sorted.forEach((r, rank) => {{
  const isBest = r.score === bestScore;
  const lossNorm = ((5 - r.metrics.final_loss) / 4) * 100;
  const status = r.metrics.converged
    ? `<span class="badge badge-green">✅ Converged</span>`
    : `<span class="badge badge-red">⚠ Slow</span>`;
  const bestBadge = isBest ? ' <span class="badge badge-yellow">★ Best</span>' : '';
  tbody.innerHTML += `
    <tr class="${{isBest ? 'best-row' : ''}}">
      <td style="color:var(--muted)">${{rank+1}}</td>
      <td style="color:${{isBest?'var(--best)':'var(--accent3)'}}; font-weight:700">${{r.score}}</td>
      <td>
        ${{r.metrics.final_loss.toFixed(4)}}
        <span class="loss-bar-wrap"><span class="loss-bar-fill" style="width:${{lossNorm}}%"></span></span>
      </td>
      <td style="color:var(--accent)">${{r.config.learning_rate.toExponential(0)}}</td>
      <td>${{r.config.embed_dim}}</td>
      <td>${{r.config.num_layers}}</td>
      <td>${{r.config.batch_size}}</td>
      <td style="color:var(--muted)">${{r.metrics.tokens_per_sec.toLocaleString()}} t/s</td>
      <td>${{status}}${{bestBadge}}</td>
    </tr>`;
}});
</script>
</body>
</html>"""

    with open("dashboard.html", "w") as f:
        f.write(html)


if __name__ == "__main__":
    main()
