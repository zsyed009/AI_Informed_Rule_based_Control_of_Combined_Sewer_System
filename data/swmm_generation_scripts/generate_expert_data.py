import os
import sys
import numpy as np
import pandas as pd
from pyswmm import Simulation, Nodes, Links, RainGages

# Add path to import environment configurations
sys.path.append(os.path.join(_PROJ_ROOT, "env"))
from envs.swmm_rl_env import (SWMMLSTMEnv, CONTROL_DT, STORAGE_IDS,
                               CSO_OUTFALL_IDS, ORIFICE_IDS, PUMP_IDS,
                               JUNCTION_NAMES, UPSTREAM_JCTS)

script_dir = os.path.dirname(os.path.abspath(__file__))
_PROJ_ROOT = os.path.abspath(os.path.join(script_dir, "..", ".."))

SWMM_INPUT_ORIGINAL = os.path.join(_PROJ_ROOT, "model", "7MPF_CSO_08.inp")

# Rainfall input path
RAINFALL_CSV = os.path.join(_PROJ_ROOT, "data", "unified_precipitation.csv")
if not os.path.exists(RAINFALL_CSV):
    RAINFALL_CSV = os.path.join(_PROJ_ROOT, "data", "unified_precipitation.csv")

# Primary output path in pipeline data directory
OUTPUT_NPZ = os.path.join(_PROJ_ROOT, "data", "expert_transitions.npz")
# Mirror output path for legacy compatibility
OUTPUT_NPZ_LEGACY = os.path.join(_PROJ_ROOT, "data", "expert_transitions.npz")

class ExpertEnv(SWMMLSTMEnv):
    """
    Inherits from SWMMLSTMEnv but forces the use of the original .inp file 
    so native SWMM [CONTROLS] (RBC rules) execute.
    """
    def __init__(self):
        super().__init__(rainfall_csv=RAINFALL_CSV)
        # Override the stripped .inp with the original one that has rules
        self.swmm_input = SWMM_INPUT_ORIGINAL

    def step(self, action=None):
        """Passively steps the simulation to allow native SWMM rules to execute."""
        rain_idx = min(self.t, len(self.current_rain) - 1)
        self.rg.total_precip = float(self.current_rain[rain_idx]) if self.current_rain[rain_idx] > 0 else 0.0

        self.sim.__next__()
        self.t += 1

        # Read what SWMM rules decided and update our state tracker
        self.gate_positions = np.array([self.orifices[o].target_setting for o in ORIFICE_IDS], dtype=np.float32)
        
        terminated = self.t >= self.T
        obs = self._get_obs()
        
        # Update depths for next observation delta calculation
        self.prev_depths = np.array([self.storages[s].depth for s in STORAGE_IDS])

        return obs, 0.0, terminated, False, {}

def generate_expert_data():
    if not os.path.exists(RAINFALL_CSV):
        print(f"Dataset missing: {RAINFALL_CSV}")
        return

    print("Generating Continuous Expert Data (RBC trajectories)...")
    env = ExpertEnv()
    rain_df = pd.read_csv(RAINFALL_CSV, index_col=0)
    
    all_obs = []
    all_positions = []
    
    os.makedirs(os.path.dirname(OUTPUT_NPZ), exist_ok=True)
    
    for col in rain_df.columns:
        print(f"Simulating Event: {col}")
        
        # Set the storm for this run
        env.current_rain_col = col
        env.current_rain = env.rain_data[col]
        
        # Initialize SWMM simulation manually
        if env.sim is not None:
            env.sim.close()
            
        env.sim = Simulation(env.swmm_input)
        env.sim.step_advance(CONTROL_DT)
        
        # Extract nodes and links
        nobj = Nodes(env.sim)
        lobj = Links(env.sim)
        env.all_nodes = nobj
        
        env.storages = {s: nobj[s] for s in STORAGE_IDS}
        env.cso_outs = [nobj[c] for c in CSO_OUTFALL_IDS]
        env.junctions = [nobj[n] for n in JUNCTION_NAMES]
        env.jct_2112 = nobj["JCT-2112"]
        env.jct_3090 = nobj["JCT-3090"]
        env.src_7M = nobj["3528_A"]
        env.src_PF = nobj["3529_A"]
        env.upstream_nodes = {jid: nobj[jid] for jid in UPSTREAM_JCTS}
        
        env.orifices = {o: lobj[o] for o in ORIFICE_IDS}
        env.pumps = {p: lobj[p] for p in PUMP_IDS}
        env.cso_conduits = {"35281_A": lobj["35281_A"], "35291_A": lobj["35291_A"]}
        env.rg = RainGages(env.sim)["Design_RG"]
        
        # Start sim
        env.T = int((env.sim.end_time - env.sim.start_time).total_seconds() / CONTROL_DT) - 1
        env.t = 0
        env.sim.start()
        
        # Initial states
        env.gate_positions = np.full(7, 1.0, dtype=np.float32)
        env.prev_depths = np.array([env.storages[s].depth for s in STORAGE_IDS])
        env.rg.total_precip = float(env.current_rain[0]) if env.current_rain[0] > 0 else 0.0
        
        obs_seq = []
        pos_seq = []
        
        # Run through the storm
        while env.t < env.T:
            # Record state BEFORE stepping
            obs_seq.append(env._get_obs().copy())
            
            # Step forward (SWMM rules apply automatically)
            env.step()
            
            # Record the continuous gate positions SWMM chose
            pos_seq.append(env.gate_positions.copy())
        
        all_obs.append(np.array(obs_seq))
        all_positions.append(np.array(pos_seq))
        
    env.close()
    
    # Stack all storms together
    final_obs = np.vstack(all_obs)
    final_pos = np.vstack(all_positions)
    
    print(f"\nGenerated {len(final_obs)} transitions | Obs shape: {final_obs.shape} | Pos shape: {final_pos.shape}")
    np.savez_compressed(OUTPUT_NPZ, obs=final_obs, positions=final_pos)
    print(f"Saved to: {OUTPUT_NPZ}")

    # Mirror to legacy path if directory exists
    legacy_dir = os.path.dirname(OUTPUT_NPZ_LEGACY)
    if os.path.exists(legacy_dir):
        np.savez_compressed(OUTPUT_NPZ_LEGACY, obs=final_obs, positions=final_pos)
        print(f"Mirrored to: {OUTPUT_NPZ_LEGACY}")

if __name__ == "__main__":
    generate_expert_data()