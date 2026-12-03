"""Random terrain generation with a feasibility guarantee."""
from collections import deque

import numpy as np

NORMAL, GRAVEL, BOULDER, CRATER, CHARGER, GOAL = range(6)
N_TERRAIN = 6
START = (0, 0)


def bfs_dist(grid: np.ndarray, src: tuple[int, int]) -> np.ndarray:
    """Shortest 4-connected distance over cells that are neither boulder nor crater (inf if unreachable)."""
    n = grid.shape[0]
    dist = np.full(grid.shape, np.inf)
    dist[src] = 0
    q = deque([src])
    while q:
        x, y = q.popleft()
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            nx, ny = x + dx, y + dy
            if 0 <= nx < n and 0 <= ny < n and np.isinf(dist[nx, ny]) and grid[nx, ny] not in (BOULDER, CRATER):
                dist[nx, ny] = dist[x, y] + 1
                q.append((nx, ny))
    return dist


def is_feasible(grid: np.ndarray, start: tuple[int,int], goal: tuple[int,int], b0: int, b_max: int) -> bool:
    """Optimistic (slip-free) check: goal reachable directly within b0-1 steps, or via the charger."""
    # n = grid.shape[0]
    # goal = (n - 1, n - 1) # uncomment for a locked goal position 
    # d_start = bfs_dist(grid, START) # uncomment for locked start position and comment next line
    d_start = bfs_dist(grid, start)

    # direct route without charging
    if d_start[goal] <= b0 - 1:
        return True
    charger_location = np.argwhere(grid == CHARGER)
    if len(charger_location) == 0:
        return False

    cx, cy = map(int, charger_location[0])
    d_charger = bfs_dist(grid, (cx, cy))
    return d_start[cx, cy] <= b0 - 1 and d_charger[goal] <= b_max - 1


def generate_map(rng: np.random.Generator, n: int = 10, p_gravel: float = 0.15, p_boulder: float = 0.08,
                 p_crater: float = 0.06, b0: int = 15, b_max: int = 20, max_tries: int = 1000) -> tuple[np.ndarray, tuple[int,int], tuple[int,int]]:
    """Sample an n x n map, various start and goal pos, one charger is placed."""
    
    probabilities = [p_gravel, p_boulder, p_crater] # check that probabilities are valid for demo selection
    if any(p < 0 or p > 1 for p in probabilities):
        raise ValueError("Terrain probabilities must be between 0 and 1.")
    if sum(probabilities) > 1:
        raise ValueError(
            "p_gravel + p_boulder + p_crater cannot exceed 1.0."
        )
    p_normal = 1 - sum(probabilities)

    for _ in range(max_tries):
        grid = rng.choice([NORMAL, GRAVEL, BOULDER, CRATER], size=(n, n),
                          p=[p_normal, p_gravel, p_boulder, p_crater])
        # select a valid random start cell
        valid_start = [(x,y) for x in range(n) for y in range(n) if grid[x,y] in (NORMAL,GRAVEL)]
        
        if len(valid_start) < 2:  # need at least two valid cells for start and goal
            continue
        start = valid_start[rng.integers(len(valid_start))]

        # select valid goal (not same as start)
        valid_goal = [cell for cell in valid_start if cell != start]
        goal = valid_goal[rng.integers(len(valid_goal))]

        # grid[START] = NORMAL
        # grid[n - 1, n - 1] = GOAL
        
        # mark start and goal on map
        grid[start] = NORMAL
        grid[goal] = GOAL

        # find free coordinates
        free = [(x, y) for x in range(n) for y in range(n)
                if grid[x, y] in (NORMAL, GRAVEL) and (x, y) not in (start,goal)]
        if not free:
            continue

        # generate charger location    
        cx, cy = free[rng.integers(len(free))]
        grid[cx, cy] = CHARGER
        if is_feasible(grid, start, goal, b0, b_max):
            return grid.astype(np.int8), start, goal
    raise RuntimeError("Could not generate a feasible map")
