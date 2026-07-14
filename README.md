# Collective Robotics — Locust Swarm Modelling & Foraging Controller

Two canonical models from swarm intelligence and collective robotics,
implemented from scratch in Python:

1. **Locust swarm directional switching** — stochastic Markov chain model
   of density-dependent collective motion (Buhl et al. 2006 / Yates et al. 2009)
2. **Stigmergic foraging robot swarm** — multi-robot foraging with
   pheromone-based indirect coordination in a 2D arena

Both were originally studied in my HBRS *Collective Robotics* coursework
(Prof. Ghofrani). This repo is a clean, self-contained Python reimplementation
with result figures generated automatically.

---

## Model 1 — Locust Swarm Directional Switching

Desert locusts (*Schistocerca gregaria*) display a striking collective
behaviour: at low density individuals move randomly; above a threshold
they spontaneously synchronise into a coherent marching band. At
intermediate densities the swarm oscillates between left and right
directions — a collective bistability driven purely by local interactions.

**Model:** Gillespie exact stochastic simulation of N individuals, each
switching direction at a rate proportional to the *fraction of the
opposite-direction group*:

```
rate = β × (n_opposite / N)^α
```

- `α = 1.9` (non-linearity — amplifies majority following)
- `β = 0.0028 s⁻¹` (base rate, calibrated to biological data)

**What this shows:**
- At small N: rapid switching, disordered
- At large N: locked into one direction (ordered phase)
- Phase transition visible in the density sweep plot

![Locust swarm model](results/locust_swarm_model.png)

---

## Model 2 — Stigmergic Foraging Robot Swarm

A group of differential-drive robots forages in a 2D arena containing
multiple food clusters and a central nest. Each robot runs a minimal
4-state controller:

```
EXPLORE → FOUND_FOOD → RETURN_HOME → DEPOSIT → EXPLORE ...
```

Coordination is **purely stigmergic** — robots lay a pheromone trail while
carrying food home; searching robots follow the pheromone gradient. No
direct communication. The collective foraging efficiency scales
superlinearly with swarm size up to a saturation point, as the pheromone
field progressively directs traffic to known food sources.

![Foraging swarm](results/foraging_swarm.png)

---

## Run it

```bash
pip install -r requirements.txt
cd src
python run_all.py        # runs both models, saves figures to results/
# or individually:
python locust_markov_model.py
python foraging_swarm.py
```

---

## Key concepts demonstrated

| Concept | Where |
|---|---|
| Density-dependent phase transition | Locust model — density sweep |
| Collective bistability / symmetry breaking | Locust model — time series |
| Stigmergy (environment-mediated coordination) | Foraging swarm — pheromone grid |
| Emergent efficiency from simple rules | Foraging swarm — size sweep |
| Gillespie exact stochastic simulation | `locust_markov_model.py` |
| Correlated random walk + chemotaxis | `foraging_swarm.py` |

---

## Background

M.Sc. Autonomous Systems, Hochschule Bonn-Rhein-Sieg.
Collective Robotics coursework (Prof. Ghofrani) — covered swarm behaviour,
Poisson processes, firefly synchronisation, Buffon's needle, and
density-dependent collective motion models.
