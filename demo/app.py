import matplotlib.pyplot as plt
import streamlit as st
import numpy as np

from rover.env import RoverEnv
from rover.plotenv import plot_map

st.set_page_config(page_title="Lunar Rover Demo", layout="wide")
st.title("Hazard-Aware Lunar Rover")
st.write("Generate a lunar terrain map and inspect its hazards.")

col1, col2 = st.columns(2)

with col1:
    slip_percent = st.slider("Slip probability", 0, 100, 20)
    gravel_percent = st.slider("Gravel probability", 0, 60, 15)
    boulder_percent = st.slider("Boulder probability", 0, 60, 8)

with col2:
    crater_percent = st.slider("Crater probability", 0, 60, 6)
    battery = st.slider("Initial battery", 1, 20, 15)

    seed_mode = st.radio("Map seed mode",["Fixed seed", "Random seed"],horizontal=True)
    if seed_mode == "Fixed seed":
        selected_seed = st.number_input("Map seed",min_value=0,value=5,step=1)
    else:
        selected_seed = None

total_percent = gravel_percent + boulder_percent + crater_percent

if total_percent > 100:
    st.error("Gravel, boulder, and crater probabilities cannot exceed 100%.")

if st.button("Generate Map"):
    if total_percent <= 100:
        map_kwargs = {"p_gravel": gravel_percent / 100,"p_boulder": boulder_percent / 100,"p_crater": crater_percent / 100}
        env = RoverEnv(p_slip=slip_percent / 100,b0=battery,map_kwargs=map_kwargs)
        if selected_seed is None:
            map_seed = np.random.randint(0, 100_000_000)
        else:
            map_seed = selected_seed
        try:
            env.reset(seed=map_seed)
            figure, axis = plt.subplots(figsize=(5.5,4))
            plot_map(env, ax=axis)
            st.pyplot(figure, use_container_width=False)
            plt.close(figure)
            st.success("Map generated successfully.")
            st.write(f"Start position: {env.start}")
            st.write(f"Goal position: {env.goal}")
            st.write(f"Map seed: {map_seed}")
            st.write(f"Total terrain probability: {total_percent}%")
        except RuntimeError as error:
            st.error(f"Could not generate a feasible map: {error}")