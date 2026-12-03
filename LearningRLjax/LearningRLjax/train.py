"""Train LearningRL-RPO-Wipe with PPO on MuJoCo Warp (host GPU, JAX).

    python -m LearningRLjax.train --run_name wipe [--iterations 3000] [--resume <run_dir>]

Writes <log_root>/<date>_<run_name>/: model_<it>.pkl checkpoints (numpy params, optimizer, lr), metrics.jsonl (one line
per iteration) and config.json. Rollout and update are two compiled programs; the rollout is a scan over env steps.
"""

from __future__ import annotations

import argparse
import dataclasses
import datetime
import json
import os
import pickle
import time

import jax
import jax.numpy as jnp
import numpy as np

from . import ppo, task
from .env import Env, EnvCfg

LOG_ROOT = os.path.join(os.path.dirname(__file__), "..", "..", "..", "logs", "rsl_rl", "learningrl_rpo_wipe")


def to_np(tree):
    return jax.tree.map(lambda x: np.asarray(x), tree)


def save(path, params, opt, lr, it, extra=None):
    with open(path, "wb") as f:
        pickle.dump({"params": to_np(params), "opt": to_np(opt), "lr": float(lr), "it": it, **(extra or {})}, f)


def load(path):
    with open(path, "rb") as f:
        return pickle.load(f)


def latest(run_dir):
    its = [int(f[6:-4]) for f in os.listdir(run_dir) if f.startswith("model_") and f.endswith(".pkl")]
    return os.path.join(run_dir, f"model_{max(its)}.pkl") if its else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_name", default="wipe")
    ap.add_argument("--log_root", default=LOG_ROOT)
    ap.add_argument("--num_envs", type=int, default=4096)
    ap.add_argument("--iterations", type=int, default=3000)
    ap.add_argument("--save_every", type=int, default=250)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--resume", default=None, help="a run dir: continue from its last checkpoint, in that dir")
    ap.add_argument("--init_from", default=None, help="a checkpoint: start a NEW run from its params")
    ap.add_argument("--set", nargs="*", default=[], help="overrides: env.start_mix=0.3 ppo.entropy_coef=0.01 w.force=4")
    args = ap.parse_args()

    ecfg, pcfg = EnvCfg(num_envs=args.num_envs, seed=args.seed), ppo.PPOCfg()
    for kv in args.set:
        k, v = kv.split("=", 1)
        scope, name = k.split(".", 1)
        if scope == "w":
            task.WEIGHTS[name] = float(v)
        else:
            obj = {"env": ecfg, "ppo": pcfg}[scope]
            cur = getattr(obj, name)
            setattr(obj, name, type(cur)(json.loads(v)) if not isinstance(cur, str) else v)

    if args.resume:
        run_dir = os.path.abspath(args.resume)
    else:
        stamp = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        run_dir = os.path.abspath(os.path.join(args.log_root, f"{stamp}_{args.run_name}"))
        os.makedirs(run_dir, exist_ok=True)
    print(f"[wipe] run dir {run_dir}", flush=True)
    with open(os.path.join(run_dir, "config.json"), "w") as f:
        json.dump(
            {
                "env": dataclasses.asdict(ecfg),
                "ppo": dataclasses.asdict(pcfg),
                "weights": task.WEIGHTS,
                "args": vars(args),
            },
            f,
            indent=1,
            default=str,
        )

    env = Env(ecfg)
    key = jax.random.PRNGKey(args.seed)
    key, k_init, k_env = jax.random.split(key, 3)
    params = ppo.init_params(k_init, pcfg, task.ACTOR_DIM, task.CRITIC_DIM, task.J)
    opt, lr, it0 = ppo.adam_init(params), jnp.asarray(pcfg.lr, jnp.float32), 0
    ck = latest(run_dir) if args.resume else args.init_from
    if ck:
        c = load(ck)
        params = jax.tree.map(jnp.asarray, c["params"])
        if args.resume:
            opt, lr, it0 = jax.tree.map(jnp.asarray, c["opt"]), jnp.asarray(c["lr"], jnp.float32), c["it"]
        print(f"[wipe] loaded {ck} (it {c['it']})", flush=True)
    s = env.init(k_env, train=True)
    T, N = pcfg.steps_per_env, ecfg.num_envs

    @jax.jit
    def rollout(params, s, key):
        def body(carry, _):
            s, key = carry
            key, k = jax.random.split(key)
            mean = ppo.act_mean(params, s.obs)
            a = mean + jnp.exp(params["log_std"]) * jax.random.normal(k, mean.shape)
            logp = ppo.log_prob(mean, params["log_std"], a)
            v = ppo.value(params, s.critic)
            s1, info = env.step(s, a, train=True)
            r = info.reward + pcfg.gamma * v * info.truncated
            done = (info.terminated | info.truncated).astype(jnp.float32)
            m = info.m
            term = info.terminated
            contact = m["force"] > 1.0
            stats = jnp.stack(
                [
                    info.reward.mean(),
                    m["err"].mean(),
                    m["force"].mean(),
                    ((m["force"] > 7.0) & (m["force"] < 13.0)).mean(),
                    contact.mean(),
                    term.sum(),
                    info.truncated.sum(),
                    (term * m["steps"]).sum(),
                    (info.truncated * m["steps"]).sum(),
                    (term & (m["height"] < task.MIN_HEIGHT)).sum(),
                    (term & (m["tilt"] > task.MAX_TILT)).sum(),
                    (term & (m["drift"] > task.MAX_FOOT_DRIFT)).sum(),
                    (term & (m["gap"] < -task.CONTACT_TOL)).sum(),
                    (term & (m["force"] > task.MAX_FORCE)).sum(),
                    m["diverged"].sum(),
                    m["drift"].mean(),
                    m["pad_tilt"].mean(),
                    jnp.abs(m["torso_yaw"]).mean(),
                ]
            )
            ep = (done[:, None] * m["ep_sums"]).sum(0)
            caps = ((m["cap_gap"] < -task.CONTACT_TOL) & term[:, None]).sum(0)  # illegal contacts per capsule
            return (s1, key), (s.obs, s.critic, a, logp, mean, v, r, done, stats, (ep, caps))

        (s, _), out = jax.lax.scan(body, (s, key), None, length=T)
        obs, critic, a, logp, mean, v, r, done, stats, (ep, caps) = out
        last_v = ppo.value(params, s.critic)
        adv, ret = ppo.gae(r, v, done, last_v, pcfg.gamma, pcfg.lam)
        flat = lambda x: x.reshape((T * N,) + x.shape[2:])  # noqa: E731
        batch = ppo.Batch(flat(obs), flat(critic), flat(a), flat(logp), flat(mean), flat(v), flat(ret), flat(adv))
        return s, batch, stats, ep.sum(0), caps.sum(0)

    update = jax.jit(lambda p, o, lr, b, k: ppo.update(p, o, lr, b, k, pcfg))
    names = [
        "reward",
        "err",
        "force",
        "force_in_band",
        "contact",
        "terminated",
        "timeouts",
        "term_len",
        "timeout_len",
        "t_height",
        "t_tilt",
        "t_drift",
        "t_contact",
        "t_force",
        "diverged",
        "drift",
        "pad_tilt",
        "torso_yaw",
    ]
    mlog = os.path.join(run_dir, "metrics.jsonl")
    t_start = time.time()
    for it in range(it0, args.iterations):
        t0 = time.time()
        key, k_r, k_u = jax.random.split(key, 3)
        s, batch, stats, ep, caps = rollout(params, s, k_r)
        params, opt, lr, ls = update(params, opt, lr, batch, k_u)
        st, ep, ls = np.asarray(stats), np.asarray(ep), np.asarray(ls)
        dt = time.time() - t0
        sums = st.sum(0)
        means = st.mean(0)
        n_done = sums[5] + sums[6]
        rec = {
            "it": it,
            "s": round(dt, 3),
            "fps": int(T * N / dt),
            "lr": float(lr),
            "std": float(np.exp(np.asarray(params["log_std"])).mean()),
            "surr": float(ls[0]),
            "vloss": float(ls[1]),
            "kl": float(ls[3]),
            "gnorm": float(ls[4]),
        }
        for i, n in enumerate(names):
            rec[n] = float(sums[i] if n in ("terminated", "timeouts", "diverged") or n.startswith("t_") else means[i])
        rec["ep_len_s"] = float((sums[7] + sums[8]) / max(n_done, 1) * task.DT)
        rec["timeout_frac"] = float(sums[6] / max(n_done, 1))
        rec["contact_caps"] = {b: int(n) for (b, *_), n in zip(task.BODY_CAPSULES, np.asarray(caps)) if n}
        if n_done:
            rec.update({f"r_{k}": float(v / n_done) for k, v in zip(task.TERMS, ep)})
        with open(mlog, "a") as f:
            f.write(json.dumps(rec) + "\n")
        if it % 10 == 0 or it == args.iterations - 1:
            print(
                f"[wipe] it {it} {dt:.2f}s {rec['fps']}/s rew {rec['reward']:.4f} err {rec['err'] * 100:.1f}cm "
                f"F {rec['force']:.1f}N band {rec['force_in_band']:.2f} contact {rec['contact']:.2f} "
                f"ep {rec['ep_len_s']:.1f}s to {rec['timeout_frac']:.2f} term h/t/d/c/f "
                f"{int(sums[9])}/{int(sums[10])}/{int(sums[11])}/{int(sums[12])}/{int(sums[13])} std {rec['std']:.3f} "
                f"lr {rec['lr']:.1e} kl {rec['kl']:.4f}",
                flush=True,
            )
        if not np.isfinite(ls).all():
            raise FloatingPointError(f"non-finite update at it {it}: {ls}")
        if (it + 1) % args.save_every == 0 or it == args.iterations - 1:
            save(os.path.join(run_dir, f"model_{it + 1}.pkl"), params, opt, lr, it + 1)
    print(
        f"[wipe] done: {args.iterations} iterations in {(time.time() - t_start) / 60:.1f} min; run dir {run_dir}",
        flush=True,
    )


if __name__ == "__main__":
    main()
