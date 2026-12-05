import numpy as np
from rover.mapgen import generate_map, GRAVEL, BOULDER, CRATER

# different map scenarios to test the generator with different probabilities of gravel, boulders, and craters
CONFIGS = {
    "baseline":         {"p_gravel": 0.15, "p_boulder": 0.08, "p_crater": 0.06},
    "more_gravel":      {"p_gravel": 0.30, "p_boulder": 0.08, "p_crater": 0.06},
    "more_boulders":    {"p_gravel": 0.15, "p_boulder": 0.20, "p_crater": 0.06},
    "more_craters":     {"p_gravel": 0.15, "p_boulder": 0.08, "p_crater": 0.20},
    "more_everything":  {"p_gravel": 0.20, "p_boulder": 0.20, "p_crater": 0.15},
}

def main():
    maps_per_config = 5
    for name, probabilities in CONFIGS.items():
        successful_maps = 0
        for seed in range(maps_per_config):
            rng = np.random.default_rng(seed)
            try:
                grid, start, goal = generate_map(rng,**probabilities,b0=15,b_max=20)
                successful_maps += 1
                print(f"{name} | seed={seed} | ", f"start={start} | goal={goal} | ", f"shape={grid.shape}")

            except (ValueError, RuntimeError) as error:
                print(f"{name} | seed={seed} | FAILED | {error}")
            gravel_count = int(np.sum(grid == GRAVEL))
            boulder_count = int(np.sum(grid == BOULDER))
            crater_count = int(np.sum(grid == CRATER))
            print(f"Gravel: {gravel_count}, Boulders: {boulder_count}, Craters: {crater_count}")
        print(f"{name}: {successful_maps}/{maps_per_config} ","maps generated successfully\n")


if __name__ == "__main__":
    main()