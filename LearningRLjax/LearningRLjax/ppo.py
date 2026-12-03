"""PPO in JAX, rsl_rl's algorithm (clipped surrogate, clipped value loss, GAE, adaptive KL learning rate, time-out
bootstrapping with the step's own value), an asymmetric actor-critic of ELU MLPs and a state-independent Gaussian."""

from __future__ import annotations

import dataclasses
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np


@dataclasses.dataclass
class PPOCfg:
    hidden: tuple = (256, 128, 64)
    init_std: float = 0.3
    steps_per_env: int = 24
    epochs: int = 5
    minibatches: int = 4
    clip: float = 0.2
    value_coef: float = 1.0
    entropy_coef: float = 0.005
    lr: float = 3e-4
    adaptive_lr: bool = True
    desired_kl: float = 0.01
    lr_bounds: tuple = (1e-4, 1e-3)
    gamma: float = 0.99
    lam: float = 0.95
    max_grad_norm: float = 1.0


# ------------------------------------------------------------------ networks
def mlp_init(key, sizes, out_scale):
    params = []
    keys = jax.random.split(key, len(sizes) - 1)
    for i, (k, a, b) in enumerate(zip(keys, sizes[:-1], sizes[1:])):
        gain = out_scale if i == len(sizes) - 2 else np.sqrt(2.0)
        W = jax.nn.initializers.orthogonal(gain)(k, (a, b), jnp.float32)
        params.append({"W": W, "b": jnp.zeros((b,), jnp.float32)})
    return params


def mlp(params, x):
    for layer in params[:-1]:
        x = jax.nn.elu(x @ layer["W"] + layer["b"])
    return x @ params[-1]["W"] + params[-1]["b"]


def init_params(key, cfg: PPOCfg, actor_dim, critic_dim, act_dim):
    ka, kc = jax.random.split(key)
    return {
        "actor": mlp_init(ka, (actor_dim, *cfg.hidden, act_dim), 0.01),
        "critic": mlp_init(kc, (critic_dim, *cfg.hidden, 1), 1.0),
        "log_std": jnp.full((act_dim,), np.log(cfg.init_std), jnp.float32),
    }


def act_mean(params, obs):
    return mlp(params["actor"], obs)


def value(params, critic_obs):
    return mlp(params["critic"], critic_obs)[..., 0]


def log_prob(mean, log_std, a):
    return jnp.sum(-0.5 * jnp.square((a - mean) / jnp.exp(log_std)) - log_std - 0.5 * np.log(2 * np.pi), -1)


# ------------------------------------------------------------------ Adam with global-norm clipping
def adam_init(params):
    z = jax.tree.map(jnp.zeros_like, params)
    return {"m": z, "v": z, "t": jnp.zeros((), jnp.int32)}


def adam_step(params, grads, opt, lr, max_norm, b1=0.9, b2=0.999, eps=1e-8):
    gn = jnp.sqrt(sum(jnp.sum(jnp.square(g)) for g in jax.tree.leaves(grads)))
    scale = jnp.minimum(1.0, max_norm / (gn + 1e-6))
    grads = jax.tree.map(lambda g: g * scale, grads)
    t = opt["t"] + 1
    m = jax.tree.map(lambda m, g: b1 * m + (1 - b1) * g, opt["m"], grads)
    v = jax.tree.map(lambda v, g: b2 * v + (1 - b2) * g * g, opt["v"], grads)
    c1, c2 = 1 - b1**t, 1 - b2**t
    params = jax.tree.map(lambda p, m, v: p - lr * (m / c1) / (jnp.sqrt(v / c2) + eps), params, m, v)
    return params, {"m": m, "v": v, "t": t}, gn


# ------------------------------------------------------------------ batch
class Batch(NamedTuple):
    obs: jax.Array
    critic: jax.Array
    actions: jax.Array
    logp: jax.Array
    mean: jax.Array
    values: jax.Array
    returns: jax.Array
    adv: jax.Array


def gae(rewards, values, dones, last_value, gamma, lam):
    """(T, N) arrays; `dones` ends the bootstrap (time-outs already folded into the reward)."""

    def body(carry, x):
        adv_next, v_next = carry
        r, v, d = x
        nonterm = 1.0 - d
        delta = r + gamma * v_next * nonterm - v
        adv = delta + gamma * lam * nonterm * adv_next
        return (adv, v), adv

    _, adv = jax.lax.scan(body, (jnp.zeros_like(last_value), last_value), (rewards, values, dones), reverse=True)
    return adv, adv + values


def update(params, opt, lr, batch: Batch, key, cfg: PPOCfg):
    """`epochs` passes of `minibatches` minibatches; returns params, opt, lr and mean losses / KL."""
    n = batch.obs.shape[0]
    mb = n // cfg.minibatches

    def loss_fn(p, b: Batch):
        mean = act_mean(p, b.obs)
        logp = log_prob(mean, p["log_std"], b.actions)
        ratio = jnp.exp(logp - b.logp)
        adv = (b.adv - b.adv.mean()) / (b.adv.std() + 1e-8)
        surr = -jnp.minimum(ratio * adv, jnp.clip(ratio, 1 - cfg.clip, 1 + cfg.clip) * adv).mean()
        v = value(p, b.critic)
        v_clip = b.values + jnp.clip(v - b.values, -cfg.clip, cfg.clip)
        vloss = jnp.maximum(jnp.square(v - b.returns), jnp.square(v_clip - b.returns)).mean()
        ent = jnp.sum(p["log_std"] + 0.5 * np.log(2 * np.pi * np.e))
        return surr + cfg.value_coef * vloss - cfg.entropy_coef * ent, (surr, vloss, ent, mean)

    s_old = jnp.exp(params["log_std"])  # the rollout's std (b.mean is the rollout's mean)

    def mb_step(carry, idx):
        p, o, lr = carry
        b = jax.tree.map(lambda x: x[idx], batch)
        (_, (surr, vloss, ent, mean)), g = jax.value_and_grad(loss_fn, has_aux=True)(p, b)
        # KL(old || new) of diagonal Gaussians, before the step (rsl_rl's adaptive schedule)
        s_new = jnp.exp(p["log_std"])
        kl = jnp.mean(
            jnp.sum(jnp.log(s_new / s_old) + (s_old**2 + jnp.square(b.mean - mean)) / (2 * s_new**2) - 0.5, -1)
        )
        if cfg.adaptive_lr:
            lr = jnp.where(kl > 2 * cfg.desired_kl, lr / 1.5, jnp.where(kl < cfg.desired_kl / 2, lr * 1.5, lr))
            lr = jnp.clip(lr, *cfg.lr_bounds)
        p, o, gn = adam_step(p, g, o, lr, cfg.max_grad_norm)
        return (p, o, lr), jnp.stack((surr, vloss, ent, kl, gn))

    keys = jax.random.split(key, cfg.epochs)
    idx = jnp.concatenate(
        [jax.random.permutation(k, n)[: mb * cfg.minibatches].reshape(cfg.minibatches, mb) for k in keys]
    )
    (params, opt, lr), stats = jax.lax.scan(mb_step, (params, opt, lr), idx)
    return params, opt, lr, stats.mean(0)
