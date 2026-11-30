import datetime
import argparse
import json
import joblib
from pathlib import Path

import gymnasium as gym
import numpy as np
import panda_gym  # Registers Panda environments.
from sb3_contrib import TQC
from stable_baselines3 import HerReplayBuffer
from stable_baselines3.common.env_util import make_vec_env
import time

date = datetime.date.today()
time = datetime.datetime.now()
ROOT = Path(__file__).resolve().parent.parent
ENV_ID = "PandaStackDense-v3"
DEFAULT_PARAMS = (
    ROOT / "logs" / "best_trials" / "PPO_PandaStackDense-v3_20261129_163619_787012.npz"
)
DEFAULT_MODEL = ROOT / "trained_models" / "panda_stack_tqc.pickle"


def load_best_params(path):
    with np.load(path, allow_pickle=False) as archive:
        params = json.loads(str(archive["best_params"].item()))

    policy_kwargs = {
        name: params.pop(name)
        for name in ("net_arch", "n_critics", "share_features_extractor")
    }
    retries = sorted(
        (key for key in params if key.startswith("learning_starts_retry_")),
        key=lambda key: int(key.rsplit("_", 1)[1]),
    )
    for key in retries:
        params["learning_starts"] = params.pop(key)
    params["policy_kwargs"] = policy_kwargs
    return params


def train(params_path, model_path, timesteps):
    if model_path.suffix not in [".zip", ".pickle"]:
        raise ValueError("The model path must end in .zip or .pickle")
    if model_path.exists():
        raise FileExistsError(f"Model already exists: {model_path}")
    params = load_best_params(params_path)
    env = make_vec_env(ENV_ID, n_envs=5)
    try:
        model = TQC(
            "MultiInputPolicy",
            env,
            **params,
            replay_buffer_class=HerReplayBuffer,
            verbose=1,
            device="auto",
        )
        model.learn(total_timesteps=timesteps)
        model_path.parent.mkdir(parents=True, exist_ok=True)
        
        if model_path.suffix == ".pickle":
            model.env = None
            model.save(str(model_path))
            joblib.dump(model, model_path)
        
        print(f"Saved trained model to {model_path}")
    finally:
        env.close()


def infer(model_path, episodes, render):
    env = gym.make(ENV_ID, render_mode="human" if render else "rgb_array")
    try:
        if model_path.suffix == ".pickle":
            model = joblib.load(model_path)
            model.env = env
        else:
            model = TQC.load(str(model_path), env=env, device="auto")
        
        for episode in range(episodes):
            observation, _ = env.reset()
            terminated = truncated = False
            total_reward = 0.0
            while not (terminated or truncated):
                steps = steps +1
                action, _ = model.predict(observation, deterministic=True)
                observation, reward, terminated, truncated, info = env.step(action)
                total_reward += reward
                env.render()
            print(
                f"Episode {episode + 1}: reward={total_reward:.3f}, "
                f"success={info.get('is_success', 'unknown')}"
            )
    finally:
        env.close()


def positive_int(value):
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return number


def main():
    parser = argparse.ArgumentParser(description="Train or run a Panda Reach TQC model.")
    commands = parser.add_subparsers(dest="command", required=True)
    training = commands.add_parser("train", help="Train using saved best-trial parameters")
    training.add_argument("--params", type=Path, default=DEFAULT_PARAMS)
    training.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    training.add_argument("--timesteps", type=positive_int, default=150_000)
    inference = commands.add_parser("infer", help="Run a trained model")
    inference.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    inference.add_argument("--episodes", type=positive_int, default=5)
    inference.add_argument("--no-render", action="store_true")
    args = parser.parse_args()
    if args.command == "train":
        train(args.params, args.model, args.timesteps)
    else:
        infer(args.model, args.episodes, not args.no_render)


if __name__ == "__main__":
    main()