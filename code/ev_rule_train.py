"""Optimise the 4-parameter rule policy with PGPE (policy gradient over a Gaussian on the parameters).
Usage: ev_rule_train.py --seed 0"""
import argparse, json, time
from multiprocessing import Pool
import numpy as np
import ev_common as C
import ev_rule as R
from ev2gym_rl_common import departure_shortfall_kwh

_ENVS = {}


def _episode(args):
    theta, day, seed = args
    env = _ENVS.get(day)
    if env is None:
        env = _ENVS[day] = C.make_env(C.day_config(day), 0)
    env.reset(seed=seed)
    ctl, tot = R.RulePolicy(theta), 0.0
    while True:
        _, r, te, tr, _ = env.step(ctl.get_action(env))
        tot += r
        if te or tr:
            return tot


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--iters", type=int, default=40)
    ap.add_argument("--pop", type=int, default=32)
    ap.add_argument("--days_per_iter", type=int, default=12)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    sp = C.make_splits()
    train = sp["train"]
    rng = np.random.default_rng(a.seed)
    mu, sig = R.INIT_MEAN.copy(), R.INIT_STD.copy()
    hist = []
    t0 = time.time()
    with Pool(a.workers) as pool:
        for it in range(a.iters):
            days = [train[i] for i in rng.choice(len(train), a.days_per_iter, replace=False)]
            seeds = rng.integers(0, 10**6, a.days_per_iter)
            eps = rng.standard_normal((a.pop, 4))
            thetas = mu + sig * eps
            jobs = [(th, d, int(s)) for th in thetas for d, s in zip(days, seeds)]
            res = np.array(pool.map(_episode, jobs, chunksize=6)).reshape(a.pop, -1).mean(1)
            adv = (res - res.mean()) / (res.std() + 1e-8)
            mu = mu + 0.3 * sig * (adv[:, None] * eps).mean(0) * 2.0
            sig = sig * np.exp(0.1 * (adv[:, None] * (eps ** 2 - 1)).mean(0))
            hist.append(dict(iter=it, mean_reward=float(res.mean()), best=float(res.max()), mu=mu.tolist(), sigma=sig.tolist()))
            print(f"it {it:2d} pop-mean {res.mean():9.2f} best {res.max():9.2f} mu {np.round(mu,2)} ({time.time()-t0:.0f}s)", flush=True)
    json.dump(dict(mu=mu.tolist(), sigma=sig.tolist(), hist=hist), open(f"results/runs/rule_s{a.seed}.json", "w"))


if __name__ == "__main__":
    main()
