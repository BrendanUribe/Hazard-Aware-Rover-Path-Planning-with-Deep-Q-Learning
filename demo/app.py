import matplotlib.pyplot as plt
import streamlit as st
import numpy as np
import torch
import time
from pathlib import Path
from rover.env import RoverEnv
from rover.plotenv import plot_map
from rover.ppo import PPOAgent, PPOConfig
from rover.dqn import DQNAgent, DQNConfig
from rover.qlearn import QConfig, QTableAgent, state_of


st.set_page_config(page_title="Lunar Rover Demo", layout="wide")
st.title("Hazard-Aware Lunar Rover")
st.write("Generate a lunar terrain map and inspect its hazards.")

col1, col2, col3 = st.columns(3)

with col1:
    gravel_percent = st.slider("Gravel probability", 0, 60, 15)
    boulder_percent = st.slider("Boulder probability", 0, 30, 8)
    policy_name = st.selectbox("Select policy",["Random","Q-Learning Fixed Map", "Q-Learning Random Map","DQN","PPO"])
with col2:
    crater_percent = st.slider("Crater probability", 0, 30, 6)
    battery = st.slider("Initial battery", 1, 20, 15)
    seed_mode = st.radio("Map seed mode",["Fixed seed", "Random seed"],horizontal=True)
    if seed_mode == "Fixed seed":
        selected_seed = st.number_input("Map seed",min_value=0,value=5,step=1)
    else:
        selected_seed = None
with col3:
    slip_percent = st.slider("Slip probability", 0, 100, 20)

total_percent = gravel_percent + boulder_percent + crater_percent

if total_percent > 100:
    st.error("Gravel, boulder, and crater probabilities cannot exceed 100%.")


# time placeholders for animation 
map_placeholder = st.empty()
status_placeholder = st.empty()

if st.button("Generate Map"):
    if total_percent <= 100:
        if policy_name is "Q-Learning Fixed Map":
            map_data = np.load(Path(__file__).resolve().parents[1] / "runs" / "qlearn" / "qlearn_seed30" / "fixed_map_data.npz")
            env = RoverEnv(fixed_map=map_data["grid"],fixed_start=tuple(map(int, map_data["start"])),fixed_goal=tuple(map(int, map_data["goal"])),p_slip=0.20,b0=15)
            map_seed = 30
            st.warning("This map is fixed from training; the probabilities sliders will not affect the map. To generate a new map, select a different policy.")
        else:
            map_kwargs = {"p_gravel": gravel_percent / 100,"p_boulder": boulder_percent / 100,"p_crater": crater_percent / 100}
            env = RoverEnv(p_slip=slip_percent / 100,b0=battery,map_kwargs=map_kwargs)
            if selected_seed is None:
                map_seed = np.random.randint(0, 100_000_000)
            else:
                map_seed = selected_seed
        try:
            obs,_ = env.reset(seed=map_seed)
            trajectory = [env.pos]
            total_return, terminated, truncated = 0.0, False, False
            step_number = 0

            # Policy slector block.
            project_root = Path(__file__).resolve().parents[1]
            if policy_name == "PPO":
                model_path = project_root / "runs" / "ppo_wide_random_76m" / "ppo_seed0" / "best_model.pt" # changed path based on saved training
                if not model_path.exists():
                    st.error(f"Model not found: {model_path}")
                    st.stop()
                agent = PPOAgent(env.obs_dim,PPOConfig())
                agent.ac.load_state_dict(torch.load(model_path, map_location="cpu"))
                agent.ac.eval()

            elif policy_name == "DQN":
                model_path = project_root / "runs" / "dqn_wide_random_50m" / "ddqn_seed0" / "best_model.pt" # changed path based on saved training
                if not model_path.exists():
                    st.error(f"Model not found: {model_path}")
                    st.stop()
                agent = DQNAgent(env.obs_dim,DQNConfig())
                agent.q.load_state_dict(torch.load(model_path, map_location="cpu"))
                agent.q.eval()

            elif policy_name == "Q-Learning Fixed Map":
                qlearn_path = (project_root / "runs" / "qlearn" / "qlearn_seed30")
                map_data = np.load(qlearn_path / "fixed_map_data.npz")
                env = RoverEnv(fixed_map=map_data["grid"],fixed_start=tuple(map(int, map_data["start"])),
                                fixed_goal=tuple(map(int, map_data["goal"])),p_slip=slip_percent / 100,b0=battery)
                obs, _ = env.reset(seed=map_seed)
                agent = QTableAgent(env.n,env.b_max,QConfig())
                agent.Q = np.load(qlearn_path / "qtable.npy")

            elif policy_name == "Q-Learning Random Map":
                agent = QTableAgent(env.n, env.b_max, QConfig())
                agent.Q = np.load(project_root / "runs" / "qlearn" / "qlearn_seed30" / "qtable.npy")
                st.warning("This Q-table was trained on a different fixed map and is being tested without retraining on this new map.")

            while not (terminated or truncated):
                if policy_name in ("PPO", "DQN"):
                    action = agent.act(obs, eps=0.0, action_mask=env.valid_actions())

                elif policy_name in ("Q-Learning Fixed Map", "Q-Learning Random Map"):
                    state = state_of(env)
                    q_values = agent.Q[state]
                    valid_actions = np.flatnonzero(env.valid_actions())
                    action = int(valid_actions[np.argmax(q_values[valid_actions])])                  

                elif policy_name == "Random":
                    valid_actions = np.flatnonzero(env.valid_actions())
                    action = int(np.random.choice(valid_actions))                  

                obs, reward, terminated, truncated, info = env.step(action)
                
                total_return += reward
                trajectory.append(env.pos)
                step_number += 1

            figure, axis = plt.subplots(figsize=(6.5,5))
            plot_map(env, trajectory=trajectory, ax=axis)
            axis.set_title(f"{policy_name} | {info['outcome']} | "f"Steps: {len(trajectory) - 1}")
            map_placeholder.pyplot(figure, use_container_width=False)
            status_placeholder.write(f"Seed: {map_seed} | "f" Final Position: {env.pos}")

            plt.close(figure)
            time.sleep(1)  # Pause to allow the plot to render
            st.success(
                f"Outcome: {info['outcome']} | "
                f"Return: {total_return} | "
                f"Steps: {step_number}"
            )       

        except RuntimeError as error:
            st.error(f"Could not generate a feasible map: {error}")