"""Hazardous lunar terrain Gymnasium environment (see README for the MDP)."""
import gymnasium as gym
import numpy as np
from gymnasium import spaces

from rover.mapgen import BOULDER, CHARGER, CRATER, GOAL, GRAVEL, N_TERRAIN, NORMAL, START, generate_map

ACTIONS = ((-1, 0), (1, 0), (0, 1), (0, -1))  # N, S, E, W as (dx, dy) on grid[x, y]
PERPENDICULAR = {0: (2, 3), 1: (2, 3), 2: (0, 1), 3: (0, 1)}


class RoverEnv(gym.Env):
    metadata = {"render_modes": ["ansi"]}

    def __init__(self, fixed_map=None, fixed_start=None, fixed_goal=None, size=10, p_slip=0.30, b0=15, b_max=20, 
                 max_steps=100, map_kwargs=None):
        self.n, self.p_slip, self.b0, self.b_max, self.max_steps = size, p_slip, b0, b_max, max_steps
        self.fixed_map = None if fixed_map is None else np.asarray(fixed_map, dtype=np.int8)
        self.fixed_start = fixed_start
        self.fixed_goal = fixed_goal
        # self.map_kwargs = dict(map_kwargs or {}, n=size, b0=b0, b_max=b_max)
        if callable(map_kwargs):
            self.map_kwargs = map_kwargs
        else:
            self.map_kwargs = dict(map_kwargs or {},n=size,b0=b0,b_max=b_max)

        self.action_space = spaces.Discrete(4)
        # flat: terrain one-hot (6*n*n) + agent one-hot (n*n) + battery/b_max
        self.obs_dim = (N_TERRAIN + 1) * size * size + 1
        self.observation_space = spaces.Box(0.0, 1.0, (self.obs_dim,), np.float32)

    def _obs(self) -> np.ndarray:
        terrain = np.eye(N_TERRAIN, dtype=np.float32)[self.grid].transpose(2, 0, 1)
        agent = np.zeros((self.n, self.n), np.float32)
        agent[self.pos] = 1.0
        return np.concatenate([terrain.ravel(), agent.ravel(), [self.battery / self.b_max]]).astype(np.float32)

    def valid_actions(self):
        valid = np.ones(4, dtype=bool)
        x, y = self.pos
        for action, (dx, dy) in enumerate(ACTIONS):
            nx, ny = x + dx, y + dy
            # Do not allow actions outside the map
            if not (0 <= nx < self.n and 0 <= ny < self.n):
                valid[action] = False
            # Do not allow movement into boulders
            elif self.grid[nx, ny] == BOULDER:
                valid[action] = False
        return valid

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)

        if self.fixed_map is not None:
            self.grid = self.fixed_map.copy()
            self.start = (
                self.fixed_start
                if self.fixed_start is not None
                else START
            )

            if self.fixed_goal is not None:
                self.goal = self.fixed_goal
            else:
                goal_pos = np.argwhere(self.grid == GOAL)[0]
                self.goal = tuple(int(value) for value in goal_pos)

        else:
            if callable(self.map_kwargs):
                current_map_kwargs = self.map_kwargs(self.np_random)
            else:
                current_map_kwargs = self.map_kwargs

            self.grid, self.start, self.goal = generate_map(
                self.np_random,
                **current_map_kwargs,
            )

        self.pos = self.start
        self.visited = {self.pos}
        self.battery = self.b0
        self.charger_rewarded = False
        self.t = 0

        return self._obs(), {}

    def step(self, action: int):
        self.t += 1
        old_pos = self.pos
        old_distance = (abs(self.pos[0] - self.goal[0])+ abs(self.pos[1] - self.goal[1]))

        a, cost, reward, slipped, outcome = int(action), 1, -1.0, False, None
        dx, dy = ACTIONS[a]
        nx, ny = self.pos[0] + dx, self.pos[1] + dy
        inb = 0 <= nx < self.n and 0 <= ny < self.n
        blocked = False
        if inb and self.grid[nx, ny] == GRAVEL and self.np_random.random() < self.p_slip:
            slipped, cost = True, 3
            dx, dy = ACTIONS[PERPENDICULAR[a][self.np_random.integers(2)]]
            nx, ny = self.pos[0] + dx, self.pos[1] + dy  # perpendicular cell
            inb = 0 <= nx < self.n and 0 <= ny < self.n
        if not inb:
            nx, ny = self.pos  # wall: stay put
            reward += -5.0
            blocked = True
        elif self.grid[nx, ny] == BOULDER:
            nx, ny = self.pos
            reward += -25.0
            blocked = True
        
        self.pos = (nx, ny)
        if self.pos in self.visited:
            reward -= 0.4
        else:
            self.visited.add(self.pos)

        new_distance = (abs(self.pos[0] - self.goal[0])+ abs(self.pos[1] - self.goal[1]))
        
        reward += 0.7 * (old_distance - new_distance) # Favor moving closer to the goal, penalize moving away from the goal
        
        self.battery = max(self.battery - cost, 0)
        cell = self.grid[self.pos]
        terminated = False
        if cell == GOAL:
            reward, terminated, outcome = reward + 100.0, True, "success"
        elif cell == CRATER:
            reward, terminated, outcome = reward - 100.0, True, "crater"
        else:
            if cell == CHARGER:
                self.battery = self.b_max
                if self.pos != old_pos and not self.charger_rewarded:
                    reward += 10.0
                    self.charger_rewarded = True # only give positive reward for the first visit to the charger
            if self.battery == 0:
                reward, terminated, outcome = reward - 100.0, True, "battery"
        truncated = not terminated and self.t >= self.max_steps
        if truncated:
            reward -= 25.0
        return self._obs(), reward, terminated, truncated, {"outcome": outcome or ("timeout" if truncated else None), "slipped": slipped, "blocked": blocked}

    def render(self):
        sym = ".~#XCG"
        rows = []
        for x in range(self.n):
            row = ""
            for y in range(self.n):
                if (x,y) == self.pos:
                    symbol = "R"
                elif (x,y) == self.start:
                    symbol = "S"
                else:
                    symbol = sym[self.grid[x,y]]
                row += symbol
            rows.append(row)
            # rows.append("".join("R" if (x, y) == self.pos else sym[self.grid[x, y]] for y in range(self.n)))
        return "\n".join(rows) + f"\nbattery={self.battery}"
