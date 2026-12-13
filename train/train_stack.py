import os
import argparse
import datetime
import json
from pathlib import Path

import gymnasium as gym
from gymnasium import spaces
import numpy as np
import optuna as opt
import panda_gym
from sb3_contrib import RecurrentPPO, TQC
from stable_baselines3 import PPO, HerReplayBuffer
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import VecNormalize
from stable_baselines3.common.evaluation import evaluate_policy

ENV_ID = "PandaStackJoints-v3"
param_dir = os.path.join(os.path.curdir, "tuned_params", "RPPO")
tensorlog_dir = os.path.join(os.path.curdir, "tensor_logs")
def sample_params(trail):
    params = {}
    # Core PPO parameters
    params["learning_rate"] = trail.suggest_float("learning_rate", 1e-4, 1e-2, log=True)
    params["n_steps"] = trail.suggest_int("n_steps", 1024, 1024*5)
    params["batch_size"] = trail.suggest_categorical("batch_size", (512, 1024, 1024*3, 1024*5))
    params["n_epochs"] = trail.suggest_int("n_epochs", 20, 100)
    
    # Gamma and GAE lambda
    params["gamma"] = trail.suggest_float("gamma", 0.8, 0.9999)
    params["gae_lambda"] = trail.suggest_float("gae_lambda", 0.9, 0.99)
    
    # Clipping and regularization
    params["clip_range"] = trail.suggest_float("clip_range", 0.1, 0.4)
    params["ent_coef"] = trail.suggest_float("ent_coef", 1e-8, 1e-2, log=True)
    params["vf_coef"] = trail.suggest_float("vf_coef", 0.3, 1.0)
    params["max_grad_norm"] = trail.suggest_float("max_grad_norm", 0.3, 1.0)
    
    # Policy kwargs
    policy_params = {}
    net_arch_choice = trail.suggest_int("net_arch_choice", 0, 3)
    net_arch_options = [
        [256, 256],
        [512, 512],
        [256, 512, 256],
        [512, 1024, 512]
    ]
    policy_params["net_arch"] = net_arch_options[net_arch_choice]
    params["policy_kwargs"] = policy_params
    
    print("=========================================")
    print(f"\n\n\n\tTrail Parameters {params}\n\n\n")
    print("=========================================")
    return params


def tunning_env(trail):
    try:
        train_time = 250000
        print(f"\n{'='*50}")
        print("Step 1: Creating environment...")
        env = make_vec_env(ENV_ID, n_envs=4)
        print("✓ Environment created")
        
        print("Step 2: Checking observation space...")
        # Check if observation is Dict or Box
        
        sample_env = env.envs[0]
        obs_space = sample_env.observation_space
        print(f"  Observation space type: {type(obs_space)}")
        
        # Determine which policy to use
        if isinstance(obs_space, spaces.Dict):
            policy_name = "MultiInputLstmPolicy"
            print(f"  → Using {policy_name} for Dict observations")
        else:
            policy_name = "MlpLstmPolicy"
            print(f"  → Using {policy_name} for Box observations")
        
        print("Step 3: Applying VecNormalize...")
        env = VecNormalize(env)
        print("✓ VecNormalize applied")
        
        print("Step 4: Sampling hyperparameters...")
        params = sample_params(trail)
        print("✓ Parameters sampled")
        
        # Extract policy_kwargs from params before unpacking
        policy_kwargs = params.pop("policy_kwargs")
        print(f"Step 5: Creating RecurrentPPO model with {policy_name}...")
        
        tunning_model = RecurrentPPO(
            policy=policy_name,
            env=env,
            policy_kwargs=policy_kwargs,
            **params,
            tensorboard_log=tensorlog_dir,
            verbose=2
        )
        print("✓ Model created successfully")
        
        print(f"Step 6: Starting training for {train_time} timesteps...")
        tunning_model.learn(total_timesteps=train_time)
        print("✓ Training completed")
        
        print("Step 7: Evaluating policy...")
        mean_reward, _ = evaluate_policy(tunning_model, env, n_eval_episodes=50, render=False)
        print(f"✓ Evaluation completed. Mean reward: {mean_reward}")
        
        env.close()
        return mean_reward
        
    except Exception as ex:
        print("-"*50)
        print("EXCEPTION DETAILS:")
        print("-"*50)
        import traceback
        traceback.print_exc()
        print("-"*50)
        return 0.0

def tunning():
    try:
        hyp_tune = opt.create_study(direction="maximize")
        hyp_tune.optimize(tunning_env, n_trials=12, n_jobs=4, show_progress_bar=True, gc_after_trial=True)
        np.save(param_dir, hyp_tune)
    except Exception as ex:
        print("-"*50)
        print("EXCEPTION DETAILS:")
        print("-"*50)
        import traceback
        traceback.print_exc()
        print("-"*50)
        return 0.0

def training():
    pass

def inference():
    pass

def main():
    try:
        arg_parse = argparse.ArgumentParser(description="Panda Robot For Stack Task with RPPO")
        cmds = arg_parse.add_subparsers(dest="mode", required=True)
        tune = cmds.add_parser("tune", help="Tunning for best possible parameters.")
        train = cmds.add_parser("train", help="Training model with best parameters.")
        infer = cmds.add_parser("infer", help="Inferencing task with best model.")
        tune.add_argument("--tune", type=bool, default=True)
        train.add_argument("--train", type=bool, default=True)
        infer.add_argument("--infer", type=bool, default=True)
        arg = arg_parse.parse_args()
        if arg.mode == "tune":
            tunning()
        elif arg.mode == "train":
            training()
        elif arg.mode == "infer":
            inference()
        else:
            print("Choose a mode:")
            print("1. tune  - Hyperparameter tuning")
            print("2. train - Training with best parameters")
            print("3. infer - Run inference")
    except Exception as ex:
        print("-"*50)
        print("EXCEPTION DETAILS:")
        print("-"*50)
        import traceback
        traceback.print_exc()
        print("-"*50)

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("User Interupted")
    except Exception as ex:
        print("-"*50)
        print("EXCEPTION DETAILS:")
        print("-"*50)
        import traceback
        traceback.print_exc()
        print("-"*50)
    finally:
        print("=><="*30)
        print("Ending Environment")
        print("=><="*30)
