# evaluate.py
import argparse
import json
import os
import numpy as np
import gymnasium as gym
import ale_py

from breakout_policy import (
    build_weights,
    preprocess_obs,
    forward_with_activations,
    act,
)

gym.register_envs(ale_py)

ACTION_NAMES = {0: "NOOP", 1: "FIRE", 2: "RIGHT", 3: "LEFT"}

def load_or_build_weights(weights_path: str) -> dict:
    if os.path.exists(weights_path):
        data = np.load(weights_path)
        return {k: data[k].astype(np.float32) for k in ["W1", "b1", "W2", "b2", "W3", "b3"]}
    weights = build_weights()
    np.savez(weights_path, **weights)
    return weights

def make_ale_env(render_mode=None):
    return gym.make(
        "ALE/Breakout-v5",
        frameskip=4,
        repeat_action_probability=0.25,
        render_mode=render_mode,
    )

def run_render_episode(
    weights: dict,
    save_gif_path: str = "breakout_episode.gif",
    seed: int = 42,
    max_steps: int = 10000,
    deterministic: bool = False,
):
    try:
        from PIL import Image
    except ImportError:
        print("Please install Pillow to render GIFs: pip install pillow")
        return

    env = make_ale_env(render_mode="rgb_array")
    rng = np.random.default_rng(seed)

    obs_rgb, info = env.reset(seed=seed)
    prev_state = None
    current_lives = int(info.get("lives", 5))
    frames = []
    ep_reward = 0.0
    steps = 0

    print(f"Recording episode to {save_gif_path}...")

    while steps < max_steps:
        # Upscale 2x (320x420) for cleaner viewing
        img = Image.fromarray(obs_rgb).resize((320, 420), resample=Image.NEAREST)
        frames.append(img)

        obs_flat, prev_state = preprocess_obs(obs_rgb, prev_state)
        action = act(obs_flat, weights, deterministic=deterministic, rng=rng)
        obs_rgb, reward, terminated, truncated, info = env.step(action)

        ep_reward += float(reward)
        steps += 1

        new_lives = int(info.get("lives", current_lives))
        if new_lives < current_lives:
            prev_state = None
            current_lives = new_lives

        if terminated or truncated:
            break

    env.close()

    if frames:
        frames[0].save(
            save_gif_path,
            save_all=True,
            append_images=frames[1:],
            duration=40,
            loop=0,
        )
    print(f"Saved GIF ({len(frames)} frames, Score={ep_reward:.1f}, Steps={steps}) to {save_gif_path}")


def run_benchmark(weights: dict, episodes: int = 100, seed: int = 42, max_steps: int = 10000, deterministic: bool = False):
    env = make_ale_env(render_mode=None)
    rng = np.random.default_rng(seed)

    scores = []
    lengths = []
    lives_used_list = []
    log_lines = []

    for ep in range(episodes):
        obs_rgb, info = env.reset(seed=seed + ep)
        prev_state = None
        ep_reward = 0.0
        steps = 0
        initial_lives = int(info.get("lives", 5))
        current_lives = initial_lives

        while steps < max_steps:
            obs_flat, prev_state = preprocess_obs(obs_rgb, prev_state)
            action = act(obs_flat, weights, deterministic=deterministic, rng=rng)
            obs_rgb, reward, terminated, truncated, info = env.step(action)

            ep_reward += float(reward)
            steps += 1

            new_lives = int(info.get("lives", current_lives))
            if new_lives < current_lives:
                prev_state = None
                current_lives = new_lives

            if terminated or truncated:
                break

        lives_used = initial_lives - int(info.get("lives", 0))
        scores.append(ep_reward)
        lengths.append(steps)
        lives_used_list.append(lives_used)

        line = f"Episode {ep + 1:3d}/{episodes} | Score: {ep_reward:6.1f} | Steps: {steps:5d} | Lives Used: {lives_used}"
        log_lines.append(line)
        print(line)

    env.close()
    
    scores_arr = np.array(scores, dtype=np.float32)
    results = {
        "environment": "ALE/Breakout-v5",
        "episodes": episodes,
        "mean_score": float(np.mean(scores_arr)),
        "std_score": float(np.std(scores_arr)),
        "median_score": float(np.median(scores_arr)),
        "max_score": float(np.max(scores_arr)),
        "mean_episode_length": float(np.mean(lengths)),
    }

    with open("eval_results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print(f"\nMean Score: {results['mean_score']:.2f}")

def main():
    parser = argparse.ArgumentParser(description="Evaluate Hand-Authored ALE Breakout Policy")
    parser.add_argument("--weights", type=str, default="breakout_weights.npz")
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--max-steps", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--deterministic", action="store_true")
    
    # Restored GIF rendering arguments
    parser.add_argument("--render-episode", action="store_true")
    parser.add_argument("--save-gif", type=str, default="breakout_episode.gif")
    args = parser.parse_args()

    weights = load_or_build_weights(args.weights)
    
    if args.render_episode:
        run_render_episode(
            weights, 
            save_gif_path=args.save_gif, 
            seed=args.seed, 
            max_steps=args.max_steps, 
            deterministic=args.deterministic
        )
    else:
        run_benchmark(
            weights, 
            episodes=args.episodes, 
            seed=args.seed, 
            max_steps=args.max_steps, 
            deterministic=args.deterministic
        )

if __name__ == "__main__":
    main()