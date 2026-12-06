import matplotlib.pyplot as plt
import numpy as np
from rover.env import RoverEnv
from rover.plotenv import plot_map
from rover.mapgen import generate_map, GRAVEL, BOULDER, CRATER
from pathlib import Path

output_dir = Path("outputs")
output_dir.mkdir(exist_ok=True)
output_path = output_dir / "terrain_probability_comparison.png"

CONFIGS = {
    "baseline":         {"p_gravel": 0.15, "p_boulder": 0.08, "p_crater": 0.06},
    "more_gravel":      {"p_gravel": 0.30, "p_boulder": 0.08, "p_crater": 0.06},
    "more_boulders":    {"p_gravel": 0.15, "p_boulder": 0.20, "p_crater": 0.06},
    "more_craters":     {"p_gravel": 0.15, "p_boulder": 0.08, "p_crater": 0.20},
    "more_everything":  {"p_gravel": 0.20, "p_boulder": 0.20, "p_crater": 0.15},
}

def main():
    fig, axes = plt.subplots(2,3,figsize=(15, 10))
    axes = axes.ravel()

    for ax, (name, probabilities) in zip(axes, CONFIGS.items()):
        rng = np.random.default_rng(0)
        grid, start, goal = generate_map(rng,**probabilities,b0=15,b_max=20)
        env = RoverEnv(fixed_map=grid,fixed_start=start,fixed_goal=goal,p_slip=0.20,b0=15)
        env.reset(seed=0)

        plot_map(env, ax=ax)
        gravel_count = int(np.sum(grid == GRAVEL))
        boulder_count = int(np.sum(grid == BOULDER))
        crater_count = int(np.sum(grid == CRATER))
        ax.set_title(f"{name.replace('_', ' ').title()}\n"
            f"G: {gravel_count} | B: {boulder_count} | C: {crater_count}")

    # Hide the last subplot since only 5 configs
    for ax in axes[len(CONFIGS):]:
        ax.axis("off")
        
    fig.suptitle("Terrain Probability Comparison", fontsize=16)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    print(f"Saved: {output_path.resolve()}")
    plt.show()

if __name__ == "__main__":
    main()