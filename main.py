import argparse
import os
import numpy as np
import torch

import DDPG
import utils
import environment
from baselines import random_baseline, alternating_optimization, manifold_solver


def whiten(state):
    std = np.std(state)
    if std < 1e-8:
        std = 1e-8
    return (state - np.mean(state)) / std


def set_seed(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)


def get_replay_size(replay_buffer):
    """Best-effort function to obtain replay buffer current size."""
    # Try common APIs (.size(), .__len__(), .count, .length)
    try:
        if hasattr(replay_buffer, "size"):
            s = replay_buffer.size
            if callable(s):
                return s()
            return s
    except Exception:
        pass
    try:
        if hasattr(replay_buffer, "__len__"):
            return len(replay_buffer)
    except Exception:
        pass
    # last-resort: return a large number so update_parameters can run (original code did this)
    return 999999


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    # ===== Experiment setup =====
    parser.add_argument('--experiment_type', default='custom', choices=['custom', 'power', 'rsi_elements', 'learning_rate', 'decay'])
    parser.add_argument('--policy', default='DDPG')
    parser.add_argument('--env', default='RIS_MISO')
    parser.add_argument('--seed', default=0, type=int)
    parser.add_argument('--gpu', default="0", type=int)

    # ===== Training parameters =====
    parser.add_argument('--start_time_steps', default=0, type=int)
    parser.add_argument('--buffer_size', default=100000, type=int)
    parser.add_argument('--batch_size', default=16, type=int)
    parser.add_argument('--save_model', action="store_true")
    parser.add_argument('--load_model', default="")

    # ===== Environment parameters =====
    parser.add_argument('--num_antennas', default=4, type=int)
    parser.add_argument('--num_RIS_elements', default=8, type=int)
    parser.add_argument('--num_users', default=4, type=int)
    parser.add_argument('--power_t', default=30, type=float)
    parser.add_argument('--num_time_steps_per_eps', default=10000, type=int)
    parser.add_argument('--num_eps', default=10, type=int)
    parser.add_argument('--awgn_var', default=1e-2, type=float)
    parser.add_argument('--channel_est_error', default=False, type=bool)

    # ===== Algorithm parameters =====
    parser.add_argument('--exploration_noise', default=0.0, type=float)
    parser.add_argument('--discount', default=0.99, type=float)
    parser.add_argument('--tau', default=1e-3, type=float)
    parser.add_argument("--lr", default=5e-4, type=float)
    parser.add_argument('--decay', default=1e-5, type=float)

    args = parser.parse_args()

    print("---------------------------------------")
    print(f"Policy: {args.policy}, Env: {args.env}, Seed: {args.seed}")
    print("---------------------------------------")

    file_name = f"{args.num_antennas}_{args.num_RIS_elements}_{args.num_users}_{args.power_t}_{args.lr}_{args.decay}"

    os.makedirs(f"./Learning Curves/{args.experiment_type}", exist_ok=True)
    if args.save_model:
        os.makedirs("./Models", exist_ok=True)

    # ===== Initialize environment =====
    env = environment.RIS_MISO(args.num_antennas, args.num_RIS_elements, args.num_users, AWGN_var=args.awgn_var)

    # ===== Reproducibility =====
    set_seed(args.seed)
    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")

    # ===== Initialize DDPG =====
    kwargs = {
        "state_dim": env.state_dim,
        "action_dim": env.action_dim,
        "power_t": args.power_t,
        "max_action": 1,
        "M": args.num_antennas,
        "N": args.num_RIS_elements,
        "K": args.num_users,
        "actor_lr": args.lr,
        "critic_lr": args.lr,
        "actor_decay": args.decay,
        "critic_decay": args.decay,
        "device": device,
        "discount": args.discount,
        "tau": args.tau
    }
    agent = DDPG.DDPG(**kwargs)

    if args.load_model != "":
        policy_file = file_name if args.load_model == "default" else args.load_model
        agent.load(f"./Models/{policy_file}")

    replay_buffer = utils.ExperienceReplayBuffer(env.state_dim, env.action_dim, max_size=args.buffer_size)

    # ===== Training Loop =====
    max_reward = -np.inf
    instant_rewards = []
    R_CLIP = 100.0  # Clip rewards to this range for stable training

    print("\n--- Training Phase ---\n")

    for eps in range(args.num_eps):
        state, done = env.reset(), False
        state = whiten(state)
        eps_rewards = []
        episode_reward = 0.0

        for t in range(args.num_time_steps_per_eps):
            # --- Select action and bound it ---
            action = agent.select_action(np.array(state))
            # Ensure actor outputs are within [-1,1]
            try:
                action = np.clip(action, -1.0, 1.0)
            except Exception:
                # if action is a torch tensor
                action = np.clip(np.array(action).astype(np.float64), -1.0, 1.0)

            # --- Apply action in env ---
            next_state, reward, done, _ = env.step(action)

            # Make done consistent with training loop's end-of-episode
            done_flag = float(t == args.num_time_steps_per_eps - 1)

            # --- Sanitize & clip reward before storing ---
            if not np.isfinite(reward) or np.isnan(reward):
                print(f"⚠️ Non-finite reward detected (ep {eps+1}, t {t+1}). Replacing with 0.")
                reward_to_store = 0.0
            else:
                # Clip to avoid extreme outliers that destabilize training
                reward_to_store = float(np.clip(reward, -R_CLIP, R_CLIP))

            # Very occasional debug print for huge (but finite) rewards
            if abs(reward) > R_CLIP * 0.5:
                print(f"[Debug] Large reward observed (ep {eps+1} step {t+1}): raw={reward:.3f}, clipped={reward_to_store:.3f}")

            # Store into replay buffer
            try:
                replay_buffer.add(state, action, next_state, reward_to_store, done_flag)
            except Exception as e:
                # fallback if your replay_buffer has a different API
                try:
                    replay_buffer.add(state, action, next_state, reward_to_store)
                except Exception:
                    # Finally, print and continue (should not happen in normal repo)
                    print(f"⚠️ replay_buffer.add failed: {e}")

            state = whiten(next_state)
            eps_rewards.append(reward_to_store)
            episode_reward += reward_to_store

            if reward_to_store > max_reward:
                max_reward = reward_to_store

            # --- Train the agent (guarded by replay size) ---
            try:
                replay_size = get_replay_size(replay_buffer)
            except Exception:
                replay_size = 0

            if replay_size >= args.batch_size:
                # update parameters (agent handles its own internal checks)
                agent.update_parameters(replay_buffer, args.batch_size)

            if (t + 1) % 500 == 0:
                print(f"[Ep {eps + 1}] Step {t + 1} | Reward (clipped): {reward_to_store:.3f} | Max (so far): {max_reward:.3f}")

        instant_rewards.append(eps_rewards)
        # Save per-episode instant rewards (one file per experiment type)
        np.save(f"./Learning Curves/{args.experiment_type}/{file_name}_eps_{eps+1}.npy", instant_rewards)

    # ===== Save Model =====
    if args.save_model:
        agent.save(f"./Models/{file_name}")

    print("\nTraining Completed ✅")

    print("\n--- Checking Reward Scale ---")
    for _ in range(3):
        s = env.reset()
        a = np.random.uniform(-1, 1, env.action_dim)
        _, r, _, _ = env.step(a)
        print("Random step reward =", r)

    # ===== Evaluation Phase =====
    # print("\n--- Evaluating Competitive Baselines ---\n")

    # rand_mean, rand_std = random_baseline(env, num_samples=50)
    # ao_mean, ao_std = alternating_optimization(env, max_iter=3)
    # try:
    #     manifold_rate = manifold_solver(env, maxiter=20)
    # except Exception as e:
    #     manifold_rate = None
    #     print(f"⚠️ Manifold baseline skipped ({e})")

    # ===== Evaluate DDPG Policy =====
    # def evaluate(agent, env, episodes=10):
    #     eval_rewards = []
    #     for ep in range(episodes):
    #         env.randomize_channels()  # ensure consistent start
    #         np.random.seed(ep)        # fix channel seed for reproducible eval
    #         state, done = env.reset(), False
    #         state = whiten(state)
    #         total_r = 0.0
    #         while True:
    #             # ensure deterministic / bounded evaluation actions
    #             action = agent.select_action(state)
    #             try:
    #                 action = np.clip(action, -1.0, 1.0)
    #             except Exception:
    #                 action = np.clip(np.array(action).astype(np.float64), -1.0, 1.0)

    #             next_state, reward, done, _ = env.step(action)
    #             total_r += 0.0 if (not np.isfinite(reward) or np.isnan(reward)) else float(np.clip(reward, -R_CLIP, R_CLIP))
    #             state = whiten(next_state)
    #             if done:
    #                 break
    #         eval_rewards.append(total_r)
    #     return np.mean(eval_rewards), np.std(eval_rewards)

    # ddpg_mean, ddpg_std = evaluate(agent, env)

    # print(f"\n========= Evaluation Summary =========")
    # print(f"Random + ZF  → Mean: {rand_mean:.3f}, Std: {rand_std:.3f}")
    # print(f"Alt. Opt. (AO) → Mean: {ao_mean:.3f}, Std: {ao_std:.3f}")
    # if manifold_rate is not None:
    #     print(f"Manifold Solver → Mean: {manifold_rate:.3f}")
    # else:
    #     print("Manifold Solver → skipped")
    # print(f"DDPG (Ours)  → Mean: {ddpg_mean:.3f}, Std: {ddpg_std:.3f}")
    # print(f"=====================================\n")

    # # ===== Save Results Table =====
    # results = {
    #     "Random": (rand_mean, rand_std),
    #     "AO": (ao_mean, ao_std),
    #     "DDPG": (ddpg_mean, ddpg_std),
    #     "Manifold": (manifold_rate if manifold_rate is not None else np.nan, np.nan)
    # }
    # np.save(f"./Learning Curves/{args.experiment_type}/{file_name}_results.npy", results)

    # print("All results saved successfully ✅")

    import time

    # ===== Evaluation Phase =====
    print("\n--- Evaluating Competitive Baselines ---\n")

    # Add a fast evaluation flag (skip heavy baselines)
    FAST_EVAL = False  # Set to True for quick testing

    if FAST_EVAL:
        start_time = time.time()
        print("⚡ Fast evaluation mode enabled: skipping slow baselines (AO, Manifold).")
        rand_mean, rand_std = random_baseline(env, num_samples=10)
        ao_mean, ao_std = (0, 0)
        manifold_rate = None
        # Print how long the entire evaluation took
        print(f"Total baseline evaluation time: {time.time() - start_time:.2f}s")
    else:
        # Random + ZF baseline
        start_time = time.time()
        rand_mean, rand_std = random_baseline(env, num_samples=30)
        print(f"Random baseline done in {time.time() - start_time:.2f}s")

        # Alternating optimization baseline (slow)
        start_time = time.time()
        ao_mean, ao_std = alternating_optimization(env, max_iter=3)
        print(f"AO baseline done in {time.time() - start_time:.2f}s")

        # Manifold solver (very slow)
        try:
            start_time = time.time()
            manifold_rate = manifold_solver(env)
            print(f"Manifold baseline done in {time.time() - start_time:.2f}s")
        except Exception as e:
            manifold_rate = None
            print(f"⚠️ Manifold baseline skipped ({e})")
        
        # Print how long the entire evaluation took
        print(f"Total baseline evaluation time: {time.time() - start_time:.2f}s")

    # ===== Evaluate DDPG Policy =====
    def evaluate(agent, env, episodes=3):
        eval_rewards = []
        for _ in range(episodes):
            state, done = env.reset(), False
            state = whiten(state)
            total_r = 0
            while not done:
                action = agent.select_action(state)
                next_state, reward, done, _ = env.step(action)
                total_r += reward
                state = whiten(next_state)
            eval_rewards.append(total_r)
        return np.mean(eval_rewards), np.std(eval_rewards)

    ddpg_mean, ddpg_std = evaluate(agent, env)

    print(f"\n========= Evaluation Summary =========")
    print(f"Random + ZF  → Mean: {rand_mean:.3f}, Std: {rand_std:.3f}")
    print(f"Alt. Opt. (AO) → Mean: {ao_mean:.3f}, Std: {ao_std:.3f}")
    if manifold_rate:
        print(f"Manifold Solver → Mean: {manifold_rate:.3f}")
    print(f"DDPG (Ours)  → Mean: {ddpg_mean:.3f}, Std: {ddpg_std:.3f}")
    print(f"=====================================\n")

