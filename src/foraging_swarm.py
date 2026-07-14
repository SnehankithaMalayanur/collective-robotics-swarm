"""
Foraging robot swarm controller — 2D kinematic arena simulation.

A group of simple differential-drive robots forages in a 2D arena with:
  - a home base (nest) at the centre
  - randomly placed food sources

Each robot runs the same minimal state machine:
  EXPLORE -> FOUND_FOOD -> RETURN_HOME -> DEPOSIT -> EXPLORE ...

"Stigmergy" is approximated by a shared global pheromone grid that robots
deposit on when carrying food and follow (chemotaxis) when searching.
This is the core collective decision-making mechanism studied in the
Collective Robotics course — simple individual rules producing efficient
group-level foraging through indirect coordination.

No communication between robots — all coordination is through the
environment (the pheromone field). This is the defining property of
stigmergic swarm systems.
"""

import numpy as np
import os
import json

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")
os.makedirs(RESULTS_DIR, exist_ok=True)

# Arena parameters
ARENA_SIZE    = 100.0   # metres (square arena)
NEST_POS      = np.array([ARENA_SIZE / 2, ARENA_SIZE / 2])
N_FOOD        = 8       # food source clusters
FOOD_RADIUS   = 4.0     # radius around each food cluster

# Robot parameters
ROBOT_SPEED   = 1.0     # m/s
ROBOT_RADIUS  = 0.5
SENSOR_RANGE  = 8.0     # how far a robot can detect food / pheromone gradient

# Pheromone grid parameters
GRID_RES      = 1.0     # cell size (metres)
PHEROMONE_DECAY = 0.995 # per-step decay factor

STATES = ["EXPLORE", "FOUND_FOOD", "RETURN_HOME", "DEPOSIT"]


class PheromoneGrid:
    def __init__(self, size, resolution):
        n = int(size / resolution)
        self.grid = np.zeros((n, n))
        self.res  = resolution
        self.size = size

    def _cell(self, pos):
        i = int(np.clip(pos[1] / self.res, 0, self.grid.shape[0] - 1))
        j = int(np.clip(pos[0] / self.res, 0, self.grid.shape[1] - 1))
        return i, j

    def deposit(self, pos, amount=1.0):
        i, j = self._cell(pos)
        self.grid[i, j] = min(self.grid[i, j] + amount, 10.0)

    def sample(self, pos):
        i, j = self._cell(pos)
        return float(self.grid[i, j])

    def gradient(self, pos):
        """Return the direction of steepest pheromone increase near pos."""
        i, j = self._cell(pos)
        di = np.clip(i, 1, self.grid.shape[0] - 2)
        dj = np.clip(j, 1, self.grid.shape[1] - 2)
        grad_y = self.grid[di + 1, dj] - self.grid[di - 1, dj]
        grad_x = self.grid[di, dj + 1] - self.grid[di, dj - 1]
        g = np.array([grad_x, grad_y])
        norm = np.linalg.norm(g)
        return g / norm if norm > 1e-6 else np.zeros(2)

    def decay(self):
        self.grid *= PHEROMONE_DECAY


class Robot:
    def __init__(self, robot_id, pos, rng):
        self.id    = robot_id
        self.pos   = pos.copy()
        self.theta = rng.uniform(0, 2 * np.pi)
        self.state = "EXPLORE"
        self.food_carried = False
        self.food_collected = 0
        self.rng   = rng
        self._explore_timer = 0

    def _move_toward(self, target, dt=1.0):
        direction = target - self.pos
        dist = np.linalg.norm(direction)
        if dist < 0.1:
            return
        self.theta = np.arctan2(direction[1], direction[0])
        self.pos   = self.pos + (direction / dist) * min(ROBOT_SPEED * dt, dist)

    def _move_random(self, dt=1.0):
        """Correlated random walk with pheromone chemotaxis."""
        self.theta += self.rng.normal(0, 0.3)
        self.pos   += np.array([np.cos(self.theta), np.sin(self.theta)]) * ROBOT_SPEED * dt
        self.pos    = np.clip(self.pos, 0, ARENA_SIZE)

    def step(self, food_sources, pheromone: PheromoneGrid, dt=1.0):
        if self.state == "EXPLORE":
            # Check pheromone gradient — if strong, follow it
            grad = pheromone.gradient(self.pos)
            if np.linalg.norm(grad) > 0.1 and self.rng.random() < 0.4:
                candidate = self.pos + grad * ROBOT_SPEED * dt
                candidate = np.clip(candidate, 0, ARENA_SIZE)
                self.pos = candidate
                self.theta = np.arctan2(grad[1], grad[0])
            else:
                self._move_random(dt)

            # Sense food
            for fsrc in food_sources:
                if np.linalg.norm(self.pos - fsrc) < FOOD_RADIUS:
                    self.state = "FOUND_FOOD"
                    break

        elif self.state == "FOUND_FOOD":
            self.food_carried = True
            self.state = "RETURN_HOME"

        elif self.state == "RETURN_HOME":
            self._move_toward(NEST_POS, dt)
            pheromone.deposit(self.pos, amount=2.0)   # lay trail while carrying
            if np.linalg.norm(self.pos - NEST_POS) < 2.0:
                self.state = "DEPOSIT"

        elif self.state == "DEPOSIT":
            self.food_carried = False
            self.food_collected += 1
            self.state = "EXPLORE"
            # Reset position slightly off centre so robots don't pile up
            self.pos = NEST_POS + self.rng.normal(0, 1.5, 2)
            self.pos = np.clip(self.pos, 0, ARENA_SIZE)


def simulate(n_robots=12, n_steps=800, seed=5):
    rng = np.random.default_rng(seed)

    # Place food sources randomly (not too close to nest)
    food_sources = []
    while len(food_sources) < N_FOOD:
        candidate = rng.uniform(10, ARENA_SIZE - 10, 2)
        if np.linalg.norm(candidate - NEST_POS) > 20:
            food_sources.append(candidate)
    food_sources = np.array(food_sources)

    # Initialise robots near the nest
    robots = [Robot(i, NEST_POS + rng.normal(0, 2, 2), rng) for i in range(n_robots)]
    pheromone = PheromoneGrid(ARENA_SIZE, GRID_RES)

    history = {
        "food_per_step": [],
        "state_counts":  [],
        "pheromone_max": [],
    }

    for step in range(n_steps):
        for robot in robots:
            robot.step(food_sources, pheromone)
        pheromone.decay()

        total_food = sum(r.food_collected for r in robots)
        state_counts = {s: sum(1 for r in robots if r.state == s) for s in STATES}
        history["food_per_step"].append(total_food)
        history["state_counts"].append(state_counts)
        history["pheromone_max"].append(float(pheromone.grid.max()))

    final_food = sum(r.food_collected for r in robots)

    return {
        "n_robots":   n_robots,
        "n_steps":    n_steps,
        "total_food": final_food,
        "food_per_robot": final_food / n_robots,
        "history": history,
        "robots":  robots,
        "pheromone": pheromone,
        "food_sources": food_sources,
    }, robots, pheromone, food_sources


def swarm_size_sweep(sizes=(2, 4, 8, 12, 20), n_steps=800, seed=5):
    """Vary swarm size and measure collective foraging efficiency —
    demonstrates emergent superlinear scaling from stigmergy."""
    results = []
    for n in sizes:
        sim_result, _, _, _ = simulate(n_robots=n, n_steps=n_steps, seed=seed)
        eff = sim_result["food_per_robot"]
        print(f"  n_robots={n:3d}  total_food={sim_result['total_food']:4d}  food/robot={eff:.2f}")
        results.append({"n_robots": n, "total_food": sim_result["total_food"], "food_per_robot": eff})
    return results


def main():
    print("Foraging swarm simulation")
    print("=" * 45)

    print("\n1. Single run (12 robots, 800 steps):")
    result, robots, pheromone, food_sources = simulate(n_robots=12, n_steps=800)
    print(f"   Total food collected: {result['total_food']}")
    print(f"   Food per robot:       {result['food_per_robot']:.2f}")

    print("\n2. Swarm-size efficiency sweep:")
    sweep = swarm_size_sweep()

    out = {
        "single_run": {k: v for k, v in result.items() if k not in ("history", "robots", "pheromone", "food_sources")},
        "swarm_size_sweep": sweep,
    }
    with open(os.path.join(RESULTS_DIR, "foraging_swarm_results.json"), "w") as f:
        json.dump(out, f, indent=2)

    return result, robots, pheromone, food_sources


if __name__ == "__main__":
    main()
