
import csv
import os
import sys
import time
from pathlib import Path
from typing import Sequence, Callable
import math
from inspect import signature
import torch.nn as nn
import torch.nn.functional as F
import torch.nn.init as init
import torch
from tqdm import tqdm
from PIL import Image
import numpy as np
import matplotlib.pyplot as plt
import random
import pickle

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), os.path.pardir)))
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), os.path.pardir, 'NUDGE')))
from torch.optim import Optimizer, Adam

from nudge.agents.logic_agent import LogicPPO
from nudge.agents.neural_agent import NeuralPPO
from nudge.utils import make_deterministic, save_hyperparams
from nudge.env import NudgeBaseEnv

from env_src.getout.getout.paramLevelGenerator import ParameterizedLevelGenerator
from env_src.getout.getout.getout import Getout
from env_src.getout.getout.actions import GetoutActions


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

OUT_PATH = Path("out/")
IN_PATH = Path("in/")


def create_getout_instance(seed=None):
        getout = Getout()
        level_generator = ParameterizedLevelGenerator(enemies=False)
        level_generator.generate(getout, seed=seed)
        getout.render()
        return getout

def exp_decay(episode: int):
    """Reaches 2% after about 850 episodes."""
    return max(math.exp(-episode / 500), 0.02)

def env_instance(algorithm: str = "logic",
         environment: str = "getout",
         env_kwargs: dict = None,
         seed: int = 1,
         ):
    make_deterministic(seed)
    if env_kwargs is None:
        env_kwargs = dict()


    env = NudgeBaseEnv.from_name(environment, mode=algorithm, **env_kwargs)
    getout = create_getout_instance()

    return env, getout

def main_agent_creation(algorithm: str = "logic",
         environment: str = "getout",
         env_kwargs: dict = None,
         rules: str = "getout_check",
         seed: int = 10,
         device: str = device,
         epochs: int = 20,
         eps_clip: float = 0.2,
         gamma: float = 0.99,
         optimizer: Optimizer = Adam,
         lr_actor: float = 0.001,
         lr_critic: float = 0.0003,
         epsilon_fn: Callable = exp_decay,
         env = None,
         getout = None,
        ):

    if algorithm == "ppo":
        agent = NeuralPPO(env, lr_actor, lr_critic, optimizer,
                          gamma, epochs, eps_clip, device)
    else:  # logic
        agent = LogicPPO(env, rules, lr_actor, lr_critic, optimizer,
                         gamma, epochs, eps_clip, device)
    n_episodes = 1

    state_expl = []
    actual_action = []
    epsilon = epsilon_fn(n_episodes)

    state = env.extract_logic_state(getout), env.extract_neural_state(getout).to(device)
    action = agent.select_action(state, epsilon=epsilon)
    state_expl.append(agent.policy_old.actor.explaining_staet)
    actual_action.append([action])

    return state_expl[-1], actual_action[-1], agent.buffer.actions_V[-1], agent.prednames, agent

def agent_action(agent, env, getout, epsilon = 1):
    state = env.extract_logic_state(getout), env.extract_neural_state(getout).to(device)
    action = agent.select_action(state, epsilon=epsilon)
    return agent.policy_old.actor.explaining_staet,  [action], agent.buffer.actions_V[-1], agent.prednames

def valuefunc(reward_list):
    gamma = 1
    reverse_reward = reward_list[::-1]
    value_list = []
    for i in range(len(reverse_reward)):
        if i == 0:
            value_list.append(reverse_reward[i])
        else:
            value_list.append(reverse_reward[i] + gamma * value_list[i-1])

    return value_list[::-1]

information_name = input("Enter saving state information document: ")
rules_set = ["getout_bs_rf1"]
n_episodes = 10
agent_list = []
stacked_val = []
save_step = 10
env, getout = env_instance()
trajectory_step = 200

# Text file for human-readable output
human_readable_file = information_name + "_human_readable.txt"

# Variable to track if we have already saved a random image in this run
random_image_saved = False

with open(human_readable_file, "w") as hr_f:
    hr_file_path = os.path.abspath(human_readable_file)
    print(f"Trajectories will be saved to: {hr_file_path}")
    
    for epoch in tqdm(range(n_episodes)):
        reward_list = []
        agent_index = 0
        state_v_list = []
        state_expl_agent = []
        
        # Buffer for the current episode text
        episode_text = []
        episode_text.append("="*50)
        episode_text.append(f"EPISODE: {epoch}")
        episode_text.append("="*50)

        for game_step in range(trajectory_step):
            # Save one random image during training (0.01% chance per step, only once per run)
            if not random_image_saved and random.random() < 0.0001:
                state_img = getout.camera.screen
                img = Image.fromarray(np.array(state_img))
                img.save('random_training_sample.png')
                print(f"\n[INFO] Saved a random training frame to 'random_training_sample.png' at Episode {epoch}, Step {game_step}")
                random_image_saved = True

            if game_step == 0 and epoch == 0:
                for i,rule in enumerate(rules_set):
                    state_expl, actual_action, V, pred_name, agent = main_agent_creation(rules= rule, env= env, getout= getout)
                    agent_list.append(agent)
                    if i == 0:
                        state_expl_agent.append(state_expl)
                    if i > 0:
                        agent.buffer.clear()
            else:
                state_expl, actual_action, V, pred_name = agent_action(agent_list[agent_index], env, getout, epsilon=epoch)
                state_expl_agent.append(state_expl)

            # Record step in text buffer
            episode_text.append(f"STEP: {game_step}")
            episode_text.append(f"ACTION: {actual_action}")
            # Clean up explanation text (remove newlines and batch headers for readability)
            clean_expl = state_expl.replace("----BATCH 0----\n", "").replace("\n", " ").strip()
            episode_text.append(f"PREDICATES: {clean_expl}")
            episode_text.append("-" * 30)

            sampled_key = actual_action
            stateV = agent_list[agent_index].policy_old.actor.V_0
            state_v_list.append(stateV)
            reward = getout.step(sampled_key)
            reward_list.append(reward)
            done = getout.level.terminated

            for agent in agent_list:
                agent.buffer.rewards.append(reward)
                agent.buffer.is_terminals.append(done)

            if done or game_step == trajectory_step - 1:
                state_expl, _, _, _ = agent_action(agent_list[agent_index], env, getout, epsilon=epoch)
                state_expl_agent.append(state_expl)
                stateV = agent_list[agent_index].policy_old.actor.V_0
                state_v_list.append(stateV)
                
                outcome = "Timeout"
                if reward_list[-1] < -20: outcome = "Failure (Hit Hazard)"
                elif done: outcome = "Success (Goal Reached)"
                
                episode_text.insert(2, f"OUTCOME: {outcome}")
                episode_text.append(f"FINAL REWARD SUM: {sum(reward_list)}")
                episode_text.append("\n")
                
                # Write the whole episode to the file at once
                hr_f.write("\n".join(episode_text) + "\n")
                hr_f.flush() 

                # Also save the original binary data for training
                with open(information_name+'.pkl', 'ab+') as f:
                    pickle.dump({"label": outcome, "state_expl_agent": state_expl_agent, "V":state_v_list}, f)

                getout = create_getout_instance()
                for agent in agent_list:
                    agent.buffer.clear()
                break
