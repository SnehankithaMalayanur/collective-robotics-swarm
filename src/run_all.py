"""Runs both models and saves all figures for the README."""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

from locust_markov_model import simulate as locust_sim, density_sweep, ALPHA, BETA
from foraging_swarm import (
    simulate as swarm_sim, swarm_size_sweep,
    NEST_POS, ARENA_SIZE, FOOD_RADIUS, STATES
)

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")
os.makedirs(RESULTS_DIR, exist_ok=True)


# ── 1. Locust swarm plots ─────────────────────────────────────────────────────

def plot_locust(sim, sweep):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))

    # Time series of n_right
    t_min = sim["t"] / 60
    axes[0].plot(t_min, sim["n_right"], color="#3B82F6", linewidth=0.8, alpha=0.9)
    axes[0].axhline(sim["N"] / 2, color="#DC2626", linestyle="--", linewidth=1, label="N/2 (disordered)")
    axes[0].fill_between(t_min, sim["N"] * 0.6, sim["N"], alpha=0.08, color="#16A34A", label="ordered right")
    axes[0].fill_between(t_min, 0, sim["N"] * 0.4, alpha=0.08, color="#DC2626", label="ordered left")
    axes[0].set_xlabel("time (min)")
    axes[0].set_ylabel("# right-moving locusts")
    axes[0].set_title(f"Directional switching dynamics\n(N={sim['N']}, α={ALPHA}, β={BETA})")
    axes[0].legend(fontsize=8)

    # Order parameter over time (rolling mean)
    window = max(1, len(sim["order_param"]) // 80)
    smoothed = np.convolve(sim["order_param"], np.ones(window) / window, mode="same")
    axes[1].plot(t_min, sim["order_param"], color="#94A3B8", linewidth=0.5, alpha=0.6, label="raw")
    axes[1].plot(t_min, smoothed, color="#1E3A5F", linewidth=1.5, label="smoothed")
    axes[1].set_xlabel("time (min)")
    axes[1].set_ylabel("|order parameter|")
    axes[1].set_title("Collective order over time\n(1 = fully ordered, 0 = disordered)")
    axes[1].set_ylim(0, 1.05)
    axes[1].legend(fontsize=8)

    # Phase transition: density sweep
    Ns   = [r["N"] for r in sweep]
    ords = [r["mean_order"] for r in sweep]
    axes[2].plot(Ns, ords, "o-", color="#3B82F6", linewidth=2, markersize=7)
    axes[2].set_xlabel("Swarm size N")
    axes[2].set_ylabel("Mean |order parameter|")
    axes[2].set_title("Disorder → order phase transition\nas swarm density increases")
    axes[2].set_ylim(0, 1.05)
    axes[2].axhline(0.5, color="#DC2626", linestyle="--", linewidth=1, alpha=0.7, label="transition threshold")
    axes[2].legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS_DIR, "locust_swarm_model.png"), dpi=150)
    plt.close(fig)
    print("  saved locust_swarm_model.png")


# ── 2. Foraging swarm plots ───────────────────────────────────────────────────

def plot_foraging(result, robots, pheromone, food_sources, sweep):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8))

    # Arena snapshot
    ax = axes[0]
    ph = pheromone.grid
    im = ax.imshow(ph, origin="lower", extent=[0, ARENA_SIZE, 0, ARENA_SIZE],
                   cmap="YlOrRd", alpha=0.6, vmin=0, vmax=ph.max() + 0.01)
    fig.colorbar(im, ax=ax, label="pheromone intensity")

    for fsrc in food_sources:
        ax.add_patch(plt.Circle(fsrc, FOOD_RADIUS, color="#16A34A", alpha=0.4))
        ax.plot(*fsrc, "g^", markersize=7)
    ax.plot(*NEST_POS, "ks", markersize=10, label="nest")

    state_colors = {"EXPLORE": "#3B82F6", "FOUND_FOOD": "#F59E0B",
                    "RETURN_HOME": "#DC2626", "DEPOSIT": "#8B5CF6"}
    for r in robots:
        ax.plot(*r.pos, "o", color=state_colors.get(r.state, "grey"), markersize=6)

    legend_handles = [mpatches.Patch(color=c, label=s) for s, c in state_colors.items()]
    legend_handles.append(mpatches.Patch(color="#16A34A", alpha=0.4, label="food source"))
    ax.legend(handles=legend_handles, fontsize=7, loc="upper left")
    ax.set_title(f"Arena snapshot (end of run)\n{result['n_robots']} robots · {result['total_food']} food items collected")
    ax.set_xlabel("x (m)"); ax.set_ylabel("y (m)")

    # Cumulative food over time
    food_history = result["history"]["food_per_step"]
    axes[1].plot(food_history, color="#16A34A", linewidth=2)
    axes[1].set_xlabel("simulation step")
    axes[1].set_ylabel("total food collected")
    axes[1].set_title("Foraging progress over time\n(stigmergy accelerates collection)")

    # Swarm-size efficiency sweep
    Ns   = [r["n_robots"] for r in sweep]
    eff  = [r["food_per_robot"] for r in sweep]
    axes[2].plot(Ns, eff, "o-", color="#3B82F6", linewidth=2, markersize=7)
    axes[2].set_xlabel("swarm size (# robots)")
    axes[2].set_ylabel("food collected per robot")
    axes[2].set_title("Collective efficiency vs. swarm size\n(pheromone coordination → superlinear gain)")

    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS_DIR, "foraging_swarm.png"), dpi=150)
    plt.close(fig)
    print("  saved foraging_swarm.png")


# ── main ──────────────────────────────────────────────────────────────────────

def main():
    print("=" * 55)
    print("1/2  Locust swarm directional switching model")
    print("=" * 55)
    sim   = locust_sim(N=50, T_max=3600, seed=42)
    sweep_l = density_sweep(N_values=[5, 10, 20, 40, 80, 160], T_max=3600, seed=42)
    plot_locust(sim, sweep_l)

    print("\n" + "=" * 55)
    print("2/2  Foraging robot swarm simulation")
    print("=" * 55)
    result, robots, pheromone, food_sources = swarm_sim(n_robots=12, n_steps=800)
    sweep_f = swarm_size_sweep(sizes=[2, 4, 8, 12, 20], n_steps=800)
    plot_foraging(result, robots, pheromone, food_sources, sweep_f)

    print(f"\nAll figures saved to {os.path.abspath(RESULTS_DIR)}")


if __name__ == "__main__":
    main()
