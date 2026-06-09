"""
Training script for the affordance-based graph RL model in JAX/Flax.

The end-to-end JIT-compiled training loop architecture (using jax.lax.scan) 
is heavily inspired by highly optimized open-source JAX RL implementations, 
such as PureJaxRL (Lu et al., 2022) and CleanRL.

Modifications have been made to integrate custom GCN-RL architectures 
and dynamic pursuit environments.
"""

from __future__ import annotations

import argparse
import json
import os
import pickle
import time
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Generic, Optional, TypeVar

import yaml
import distrax
import jax
import jax.numpy as jnp
import jax.tree_util as jtu
import optax
from flax import struct
from flax.training.train_state import TrainState

from src.model.policy import GCNRNNActorCritic
from src.env.constants import EnvParams, EnvState
from src.env.env import GymForager, environment
from src.env.wrappers import ClipAction2Dim

# ---------------------------------------------------------------------
# Data containers
# ---------------------------------------------------------------------

EnvStateT = TypeVar("EnvStateT", bound="EnvState")


class TimeStep(struct.PyTreeNode, Generic[EnvStateT]):
    """Environment transition state tracked during training."""
    state: EnvStateT
    reward: jax.Array
    observation: jax.Array
    done: jax.Array

class Transition(struct.PyTreeNode):
    """Rollout transition used for PPO updates."""
    done: jax.Array
    action: jax.Array
    value: jax.Array
    reward: jax.Array
    log_prob: jax.Array
    obs: jax.Array

class RolloutStats(struct.PyTreeNode):
    """Simple evaluation statistics aggregated across episodes."""
    reward: jax.Array
    length: jax.Array
    episodes: jax.Array


# ---------------------------------------------------------------------
# PPO utilities
# ---------------------------------------------------------------------

def calculate_gae(
    transitions: Transition,
    last_val: jax.Array,
    gamma: float,
    gae_lambda: float,
) -> tuple[jax.Array, jax.Array]:
    """Compute generalized advantage estimates and value targets."""

    def _get_advantages(gae_and_next_value, transition):
        gae, next_value = gae_and_next_value
        delta = (
            transition.reward
            + gamma * next_value * (1 - transition.done)
            - transition.value
        )
        gae = delta + gamma * gae_lambda * (1 - transition.done) * gae
        return (gae, transition.value), gae

    _, advantages = jax.lax.scan(
        _get_advantages,
        (jnp.zeros_like(last_val), last_val),
        transitions,
        reverse=True,
    )
    return advantages, advantages + transitions.value


def ppo_update_networks(
    train_state: TrainState,
    transitions: Transition,
    init_hstate: jax.Array,
    advantages: jax.Array,
    targets: jax.Array,
    clip_eps: float,
    vf_coef: float,
    ent_coef: float,
    edge_coef: float,
):
    """Run one PPO update step on a single minibatch."""

    advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
    targets = (targets - targets.mean()) / (targets.std() + 1e-8)

    def _loss_fn(params):
        dist, value, _, aux = train_state.apply_fn(
            params,
            {
                "observation": transitions.obs,
            },
            init_hstate,
        )

        edge_attention = aux["modified_adj_matrix"]

        log_prob = dist.log_prob(transitions.action)

        value_pred_clipped = transitions.value + (
            value - transitions.value
        ).clip(-clip_eps, clip_eps)
        value_loss = jnp.square(value - targets)
        value_loss_clipped = jnp.square(value_pred_clipped - targets)
        value_loss = 0.5 * jnp.maximum(value_loss, value_loss_clipped).mean()

        ratio = jnp.exp(log_prob - transitions.log_prob)
        actor_loss1 = advantages * ratio
        actor_loss2 = advantages * jnp.clip(ratio, 1.0 - clip_eps, 1.0 + clip_eps)
        actor_loss = -jnp.minimum(actor_loss1, actor_loss2).mean()

        entropy = dist.entropy().mean()
        edge_entropy = -jnp.sum(
            edge_attention * jnp.log(edge_attention + 1e-8), axis=-1
        ).mean()

        total_loss = (
            actor_loss
            + vf_coef * value_loss
            - ent_coef * entropy
            - edge_coef * edge_entropy
        )
        return total_loss, (value_loss, actor_loss, entropy, edge_entropy)

    (loss, (vloss, aloss, entropy, edge_entropy)), grads = jax.value_and_grad(
        _loss_fn, has_aux=True
    )(train_state.params)

    train_state = train_state.apply_gradients(grads=grads)
    update_info = {
        "total_loss": loss,
        "value_loss": vloss,
        "actor_loss": aloss,
        "entropy": entropy,
        "edge_entropy": edge_entropy,
    }
    return train_state, update_info


# ---------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------

def rollout(
    rng: jax.Array,
    env: environment,
    env_params: EnvParams,
    train_state: TrainState,
    init_hstate: jax.Array,
    num_consecutive_episodes: int,
    num_env_on_device: int,
) -> RolloutStats:
    """Run evaluation rollouts until the requested episode count is reached."""

    def _cond_fn(carry):
        _, stats, *_ = carry
        return jnp.less(stats.episodes, num_consecutive_episodes)

    def _body_fn(carry):
        rng, stats, observation, env_state, prev_reward, hstate = carry

        rng, action_rng = jax.random.split(rng)
        dist, _, hstate, _ = train_state.apply_fn(
            train_state.params,
            {
                "observation": observation[None, None, ...]
            },
            hstate,
        )
        action = dist.sample(seed=action_rng).squeeze()

        rng, step_rng = jax.random.split(rng)
        obsv, env_state, reward, done, _ = env.step(
            step_rng, env_state, action, env_params
        )

        stats = stats.replace(
            reward=stats.reward + reward,
            length=stats.length + 1,
            episodes=stats.episodes + done,
        )
        return (rng, stats, obsv, env_state, reward, hstate)

    obsv, env_state = env.reset(rng, env_params)
    init_stats = RolloutStats(
        reward=jnp.asarray(0.0),
        length=jnp.asarray(0),
        episodes=jnp.asarray(0),
    )
    init_carry = (
        rng,
        init_stats,
        obsv,
        env_state,
        jnp.asarray(0),
        init_hstate,
    )
    final_carry = jax.lax.while_loop(_cond_fn, _body_fn, init_val=init_carry)
    return final_carry[1]


# ---------------------------------------------------------------------
# Training config
# ---------------------------------------------------------------------

@dataclass
class TrainConfig:
    """Configuration for environment, model, and PPO training."""

    # Environment
    obs_type: str = "random_array"
    x_pixels: int = 1280
    y_pixels: int = 720
    prey_slowest_speed: int = 4
    reward: str = "12, 36, 60, 84, 108"
    player_acc: float = 0.01
    max_agent_vel: float = 180.0
    max_steps_in_episodes: int = 500
    time_penalty: float = -0.0001
    prey_num: int = 1
    colors_norm: str = "[1.0, 0.1, 0.3, 0.5, 0.7, 0.9]"
    task_type: str = "normal"
    init_weight_scale: float = 3.0

    # Graph
    graph_type: str = "GCN"
    node_out: int = 64
    attn_activation: Optional[str] = None
    num_heads: int = 1
    temperature: float = 1.0

    # Agent
    rnn_hidden_dim: int = 512
    rnn_num_layers: int = 1
    head_hidden_dim: int = 128

    # Training
    num_envs: int = 64
    num_steps: int = 128
    update_epochs: int = 1
    num_minibatches: int = 32
    total_timesteps: int = 5_000_000
    lr: float = 1e-5
    clip_eps: float = 0.2
    gamma: float = 0.99
    gae_lambda: float = 0.95
    ent_coef: float = 0.01
    vf_coef: float = 0.5
    edge_coef: float = 1.0
    max_grad_norm: float = 0.5
    eval_episodes: int = 40
    seed: int = 44


    def __post_init__(self):
        num_devices = jax.local_device_count()
        if self.num_envs % num_devices != 0:
            raise ValueError(
                f"num_envs ({self.num_envs}) must be divisible by "
                f"local_device_count ({num_devices})."
            )
        if self.eval_episodes % num_devices != 0:
            raise ValueError(
                f"eval_episodes ({self.eval_episodes}) must be divisible by "
                f"local_device_count ({num_devices})."
            )

        self.num_envs_per_device = self.num_envs // num_devices
        self.total_timesteps_per_device = self.total_timesteps // num_devices
        self.eval_episodes_per_device = self.eval_episodes // num_devices
        self.num_updates = (
            self.total_timesteps_per_device
            // self.num_steps
            // self.num_envs_per_device
        )
        print(f"Num devices: {num_devices}, Num updates: {self.num_updates}")


# ---------------------------------------------------------------------
# Config helpers
# ---------------------------------------------------------------------

def load_yaml_config(path: str) -> dict:
    """Load a YAML config file."""
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def build_train_config(config_dict: dict) -> TrainConfig:
    """Build TrainConfig from a plain dictionary."""
    valid_fields = {f.name for f in fields(TrainConfig)}
    filtered = {k: v for k, v in config_dict.items() if k in valid_fields}
    return TrainConfig(**filtered)


def override_config(config_dict: dict, args: argparse.Namespace) -> dict:
    """Override YAML config values with explicitly provided CLI arguments."""
    override_keys = [
        "seed",
        "total_timesteps",
        "prey_num",
        "edge_coef",
        "attn_activation",
        "graph_type",
        "temperature",
        "task_type",
        "num_envs",
        "num_steps",
        "update_epochs",
        "num_minibatches",
        "lr",
        "eval_episodes",
    ]

    updated = dict(config_dict)
    for key in override_keys:
        value = getattr(args, key, None)
        if value is not None:
            updated[key] = value
    return updated


# ---------------------------------------------------------------------
# Training factory
# ---------------------------------------------------------------------

def make_train(config: TrainConfig, params: Optional[dict] = None):
    """Build a pure training function closed over the provided config."""

    env = GymForager(
        obs_type_key=config.obs_type,
        prey_num=config.prey_num,
        task_type=config.task_type,
        x_pixels = config.x_pixels,
        y_pixels = config.y_pixels,
        prey_slowest_speed = config.prey_slowest_speed
    )
    env_params = env.default_params
    env = ClipAction2Dim(env)

    def train(rng: jax.Array):
        network = GCNRNNActorCritic(
            num_actions=2,
            node_out=config.node_out,
            rnn_hidden_dim=config.rnn_hidden_dim,
            rnn_num_layers=config.rnn_num_layers,
            head_hidden_dim=config.head_hidden_dim,
            attn_activation=config.attn_activation,
            evaluation=False,
            num_heads=config.num_heads,
            graph_type=config.graph_type,
            init_weight_scale=config.init_weight_scale,
            temperature=config.temperature,
        )

        rng, init_rng = jax.random.split(rng)
        init_obs = {
            "observation": jnp.zeros((config.num_envs_per_device, 1, *env.obs_shape)),
        }
        init_hstate = network.initialize_carry(batch_size=config.num_envs_per_device)

        if params is None:
            network_params = network.init(init_rng, init_obs, init_hstate)
        else:
            network_params = params

        tx = optax.chain(
            optax.clip_by_global_norm(config.max_grad_norm),
            optax.inject_hyperparams(optax.adam)(
                learning_rate=config.lr,
                eps=1e-8,
            ),
        )
        train_state = TrainState.create(
            apply_fn=network.apply,
            params=network_params,
            tx=tx,
        )

        rng, reset_rng = jax.random.split(rng)
        reset_rng = jax.random.split(reset_rng, config.num_envs_per_device)
        obsv, env_state = jax.vmap(env.reset, in_axes=(0, None))(
            reset_rng, env_params
        )

        timestep = TimeStep(
            state=env_state,
            reward=jnp.zeros((obsv.shape[0]), dtype=jnp.float32),
            observation=obsv,
            done=jnp.zeros((obsv.shape[0]), dtype=jnp.bool_),
        )

        def _update_step(runner_state, _):
            def _env_step(runner_state, _):
                rng, train_state, prev_timestep, prev_hstate = runner_state

                rng, action_rng = jax.random.split(rng)
                dist, value, hstate, _ = train_state.apply_fn(
                    train_state.params,
                    {
                        "observation": prev_timestep.observation[:, None],
                    },
                    prev_hstate,
                )
                action, log_prob = dist.sample_and_log_prob(seed=action_rng)
                action = action.squeeze(1)
                value = value.squeeze(1)
                log_prob = log_prob.squeeze(1)

                rng, step_rng = jax.random.split(rng)
                step_rng = jax.random.split(step_rng, config.num_envs_per_device)
                obsv, env_state, reward, done, info = jax.vmap(
                    env.step, in_axes=(0, 0, 0, None)
                )(step_rng, prev_timestep.state, action, env_params)

                timestep = TimeStep(
                    state=env_state,
                    reward=reward,
                    observation=obsv,
                    done=done
                )

                transition = Transition(
                    done=timestep.done,
                    action=action,
                    value=value,
                    reward=timestep.reward,
                    log_prob=log_prob,
                    obs=prev_timestep.observation
                )
                runner_state = (rng, train_state, timestep, hstate)
                return runner_state, transition

            initial_hstate = runner_state[-1]
            runner_state, transitions = jax.lax.scan(
                _env_step, runner_state, None, config.num_steps
            )

            rng, train_state, timestep, hstate = runner_state
            _, last_val, _, _ = train_state.apply_fn(
                train_state.params,
                {
                    "observation": timestep.observation[:, None]
                },
                hstate,
            )
            advantages, targets = calculate_gae(
                transitions,
                last_val.squeeze(1),
                config.gamma,
                config.gae_lambda,
            )

            def _update_epoch(update_state, _):
                def _update_minbatch(train_state, batch_info):
                    init_hstate, transitions, advantages, targets = batch_info
                    new_train_state, update_info = ppo_update_networks(
                        train_state=train_state,
                        transitions=transitions,
                        init_hstate=init_hstate.squeeze(1),
                        advantages=advantages,
                        targets=targets,
                        clip_eps=config.clip_eps,
                        vf_coef=config.vf_coef,
                        ent_coef=config.ent_coef,
                        edge_coef=config.edge_coef,
                    )
                    return new_train_state, update_info

                rng, train_state, init_hstate, transitions, advantages, targets = update_state

                rng, perm_rng = jax.random.split(rng)
                permutation = jax.random.permutation(perm_rng, config.num_envs_per_device)

                batch = (init_hstate, transitions, advantages, targets)
                batch = jtu.tree_map(lambda x: x.swapaxes(0, 1), batch)

                shuffled_batch = jtu.tree_map(
                    lambda x: jnp.take(x, permutation, axis=0), batch
                )
                minibatches = jtu.tree_map(
                    lambda x: jnp.reshape(
                        x, (config.num_minibatches, -1) + x.shape[1:]
                    ),
                    shuffled_batch,
                )

                train_state, update_info = jax.lax.scan(
                    _update_minbatch, train_state, minibatches
                )
                update_state = (
                    rng, train_state, init_hstate, transitions, advantages, targets
                )
                return update_state, update_info

            init_hstate = initial_hstate[None, :]
            update_state = (
                rng,
                train_state,
                init_hstate,
                transitions,
                advantages,
                targets,
            )
            update_state, loss_info = jax.lax.scan(
                _update_epoch, update_state, None, config.update_epochs
            )

            loss_info = jtu.tree_map(lambda x: x.mean(-1).mean(-1), loss_info)

            rng, train_state = update_state[:2]

            rng, eval_rng = jax.random.split(rng)
            eval_rng = jax.random.split(eval_rng, num=config.eval_episodes_per_device)
            eval_stats = jax.vmap(
                rollout, in_axes=(0, None, None, None, None, None, None)
            )(
                eval_rng,
                env,
                env_params,
                train_state,
                jnp.zeros((1, config.rnn_num_layers, config.rnn_hidden_dim)),
                10,
                config.eval_episodes_per_device,
            )

            loss_info.update(
                {
                    "eval/lengths": eval_stats.length.mean(0),
                    "eval/returns": eval_stats.reward,
                    # "lr": train_state.opt_state[-1].hyperparams["learning_rate"],
                }
            )

            runner_state = (rng, train_state, timestep, hstate)
            return runner_state, loss_info

        runner_state = (rng, train_state, timestep, init_hstate)
        runner_state, loss_info = jax.lax.scan(
            _update_step, runner_state, None, config.num_updates
        )
        return {
            "params": train_state.params,
            "runner_state": runner_state,
            "loss_info": loss_info,
        }

    return train


# ---------------------------------------------------------------------
# Saving / loading
# ---------------------------------------------------------------------

def save_model_info(train_info, file_path: str, config: TrainConfig) -> str:
    """Save config and training outputs into a new numbered run directory."""
    os.makedirs(file_path, exist_ok=True)
    folder_count = str(len(os.listdir(file_path)))
    new_file_path = os.path.join(file_path, folder_count)
    os.mkdir(new_file_path)
    print(f"Saving files into: {new_file_path}")

    with open(f"{new_file_path}/config.json", "w", encoding="utf-8") as file:
        json.dump(asdict(config), file, indent=4)

    with open(f"{new_file_path}/config.yaml", "w", encoding="utf-8") as file:
        yaml.safe_dump(asdict(config), file, sort_keys=False)

    for key, value in train_info.items():
        if key == "runner_state":
            with open(f"{new_file_path}/{key}.pickle", "wb") as file:
                pickle.dump(value[1].params, file)
        elif key == "loss_info":
            with open(f"{new_file_path}/{key}.pickle", "wb") as file:
                pickle.dump(value, file)

    return new_file_path


def load_params(path: str):
    """Load pretrained parameters from a pickle file."""
    with open(path, "rb") as f:
        return pickle.load(f)


# ---------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train the affordance-based graph RL model."
    )
    parser.add_argument(
        "--config",
        type=str,
        required=True,
        help="Path to YAML config file.",
    )
    parser.add_argument(
        "--save-dir",
        type=str,
        required=True,
        help="Output directory.",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help="Optional path to pretrained params (.pickle) for warm-start.",
    )
    parser.add_argument("--run-name", type=str, default=None)

    # Optional overrides
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--total-timesteps", type=int, default=None)
    parser.add_argument("--prey-num", type=int, default=None)
    parser.add_argument("--edge-coef", type=float, default=None)
    parser.add_argument("--attn-activation", type=str, default=None)
    parser.add_argument("--graph-type", type=str, default=None)
    parser.add_argument("--temperature", type=float, default=None)
    parser.add_argument("--num-envs", type=int, default=None)
    parser.add_argument("--num-steps", type=int, default=None)
    parser.add_argument("--update-epochs", type=int, default=None)
    parser.add_argument("--num-minibatches", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--eval-episodes", type=int, default=None)

    return parser.parse_args()


def main() -> None:
    args = parse_args()

    raw_config = load_yaml_config(args.config)
    raw_config = override_config(raw_config, args)
    config = build_train_config(raw_config)
    print(config)
    params = load_params(args.checkpoint) if args.checkpoint else None

    rng = jax.random.PRNGKey(config.seed)
    start_time = time.time()

    train_jit = jax.jit(make_train(config, params))
    train_info = train_jit(rng)

    elapsed_time = time.time() - start_time
    final_return = float(train_info["loss_info"]["eval/returns"].mean(1)[-1])

    print(f"Training finished in {elapsed_time:.2f}s")
    print(f"Final return: {final_return:.6f}")

    save_root = args.save_dir
    if args.run_name:
        run_name = args.run_name
    else:
        run_name = Path(args.config).stem
    
    save_root = os.path.join(save_root, run_name)
    os.makedirs(save_root, exist_ok=True)

    saved_path = save_model_info(train_info, save_root, config)
    print(f"Saved run to: {saved_path}")


if __name__ == "__main__":
    main()