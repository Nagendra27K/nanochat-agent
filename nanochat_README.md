# 🤖 NanoChat Hyperparameter Agent

> An AI research agent that automatically searches for the best hyperparameters to train a tiny language model on a single GPU — logs every run and generates a live HTML dashboard.

![Python](https://img.shields.io/badge/Python-3.10+-blue?style=flat-square&logo=python)
![AI](https://img.shields.io/badge/Topic-AI%20Research-purple?style=flat-square)
![License](https://img.shields.io/badge/License-MIT-green?style=flat-square)

---

## ✨ Features

- 🔍 **3 search strategies** — Random, Grid, and Smart search
- ⚙️ **Auto-tunes** learning rate, batch size, embed dim, layers, heads & dropout
- 📊 **Scores every config** by loss + speed + convergence
- 💾 **Saves all results** to `results.json` after every trial
- 🖥️ **Generates a live HTML dashboard** — bar charts + ranked results table
- 🏆 **Highlights the best config** automatically
- 🚫 Works out of the box — swap `simulate_training()` for real PyTorch when ready

---

## 🚀 Quick Start

```bash
git clone https://github.com/YOUR_USERNAME/nanochat-agent.git
cd nanochat-agent
python agent.py
```

No dependencies needed for simulation mode! For real GPU training:
```bash
pip install torch numpy
```

---

## 📸 Demo

```
═══════════════════════════════════════════════════════
  🤖 NanoChat Hyperparameter Agent
  Single-GPU Auto-Tuner · Research Mode
═══════════════════════════════════════════════════════

  Search Strategy:
  1  Random Search  — fast, good coverage
  2  Grid Search    — exhaustive sampling
  3  Smart Search   — starts from best defaults

  → 3
  How many trials? 10

  🚀 Starting Smart Search — 10 trials × 5 epochs

  Trial 1/10  ────────────────────────────────
  lr=5e-04  batch=16  embed=64  layers=2  heads=4  drop=0.1
  Epoch  5/5  [████████████████████]  loss=1.8821
  Final loss: 1.8821  Score: 74.5  ✅ Converged  ★ NEW BEST!

  Trial 2/10  ────────────────────────────────
  ...

  🏆 Search Complete!
  Best Score:  81.2
  Best Config:
    learning_rate   0.0005
    batch_size      16
    embed_dim       128
    num_layers      2
    dropout         0.1
    num_heads       4

  ✅ Dashboard generated! Open dashboard.html in your browser.
```

---

## 🧠 Search Space

| Hyperparameter | Values Tried |
|---|---|
| `learning_rate` | 1e-3, 5e-4, 1e-4 |
| `batch_size` | 8, 16, 32 |
| `embed_dim` | 32, 64, 128 |
| `num_layers` | 1, 2, 3 |
| `dropout` | 0.0, 0.1, 0.2 |
| `num_heads` | 2, 4 |

---

## 📊 Dashboard

After running, open `dashboard.html` in any browser:

- 📈 Bar chart of scores per trial
- 🏆 Ranked table with loss bars
- ⭐ Best config highlighted in gold
- ✅ / ⚠️ Convergence status per run

---

## 🔌 Plug In Real Training

Replace `simulate_training()` in `agent.py` with your real PyTorch loop:

```python
def simulate_training(config, epochs=5):
    model = NanoChatModel(
        embed_dim  = config["embed_dim"],
        num_layers = config["num_layers"],
        num_heads  = config["num_heads"],
        dropout    = config["dropout"],
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=config["learning_rate"])
    # ... your training loop here ...
    return {"epoch_losses": [...], "final_loss": ..., ...}
```

---

## ⭐ Star This Repo

If this saved you GPU hours or inspired your research workflow, a ⭐ goes a long way!

## 📄 License

MIT — free to use, modify, and share.
