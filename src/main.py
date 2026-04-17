from arguments import get_args
from eval_policy import eval_policy
import sys
import torch
import gymnasium as gym
from ppo import PPO
from network import FeedForwardNetwork


def train(env, hyperparameters, actor_model, critic_model):

    print("training....", flush=True)

    model = PPO(policy_class=FeedForwardNetwork, env=env, **hyperparameters)

    if actor_model != "" and critic_model != "":
        print(f"training {actor_model} & {critic_model}", flush=True)
        model.actor.load_state_dict(torch.load(actor_model))
        model.critic.load_state_dict(torch.load(critic_model))
        print("model successsfully loaded ", flush=True)
    elif actor_model != "" or critic_model != "":
        print("either specify both or neither of the actor or critic models ")
        sys.exit(0)
    else:
        print("training from scratch")

    model.learn(total_timesteps=2_000_000)

    print("Training finished! Saving models...", flush=True)
    torch.save(model.actor.state_dict(), "models/ppo_actor.pth")
    torch.save(model.critic.state_dict(), "models/ppo_critic.pth")
    print("Models saved successfully!", flush=True)


def test(env, actor_model):
    print("testing ", flush=True)

    if actor_model == "":
        print("didn't specify model file exiting ", flush=True)
        sys.exit(0)

    obs_dim = env.observation_space.shape[0]
    act_dim = env.action_space.shape[0]

    policy = FeedForwardNetwork(obs_dim, act_dim)

    policy.load_state_dict(torch.load(actor_model))

    eval_policy(policy=policy, env=env, render=True)


def make_env():
    return gym.make(
        "Pendulum-v1",
        render_mode="human" if args.mode == "test" else "rgb_array",
    )


def main(args):

    hyperparameters = {
        "lr": 3e-4,
        "mode": ["train", "test"],
        "gamma": 0.98,  # discount factor
        "epsilon": [0.01, 0.05, 0.1, 0.2, 0.3],  # for clipping range
        "timesteps_per_batch": 2048,
        "max_timesteps_per_batch": 200,
        "render": True,
        "render_per_i": 10,
    }

    env = gym.vector.AsyncVectorEnv([make_env for _ in range(8)])

    if args.mode == "train":
        train(
            env=env,
            hyperparameters=hyperparameters,
            actor_model=args.actor_model,
            critic_model=args.critic_model,
        )
    else:
        env = make_env()
        test(env=env, actor_model=args.actor_model)


if __name__ == "__main__":
    args = get_args()
    main(args)
