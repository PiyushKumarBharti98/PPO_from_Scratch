from torch._prims_common import dtype_or_default
import gymnasium as gym
import torch
import os
import csv


def _logs(ep_lens, ep_rews, ep_num):

    ep_lens = str(round(ep_lens, 3))
    ep_rews = str(round(ep_rews, 3))

    print(flush=True)
    print(f"episode no {ep_num}", flush=True)
    print(f"episode rewards {ep_rews}", flush=True)
    print(f"episode length {ep_lens}", flush=True)


def eval_policy(policy, env, render: bool = True, num_test_episodes: int = 10):
    ep_num = 0
    log_filename = "logs/test_results.csv"
    file_exists = os.path.isfile(log_filename)

    with open(log_filename, mode="a", newline="") as log_file:
        csv_writer = csv.writer(log_file)
        if not file_exists:
            csv_writer.writerow(["Episode", "Length", "Reward"])

        while ep_num < num_test_episodes:
            obs, _ = env.reset()
            done = False
            t = 0
            ep_ret = 0

            while not done:
                t += 1
                if render:
                    env.render()

                obs_tensor = torch.tensor(obs, dtype=torch.float32)
                action = policy(obs_tensor).detach().numpy()
                obs, rew, terminated, truncated, _ = env.step(action)
                done = terminated | truncated
                ep_ret += rew

            ep_num += 1
            print(f"Episode {ep_num}/{num_test_episodes} Finished ===", flush=True)
            print(f"Length: {t} steps", flush=True)
            print(f"Reward: {round(ep_ret, 3)}", flush=True)
            print(".......\n", flush=True)

            csv_writer.writerow([ep_num, t, round(ep_ret, 3)])
            log_file.flush()

    print(f"Testing complete! Results saved to {log_filename}")
