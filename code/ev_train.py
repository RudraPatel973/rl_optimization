"""Train one Double-DQN agent on many price days. Usage: ev_train.py --variant norm_feat --seed 0"""
import argparse, copy, json, time
from pathlib import Path
import numpy as np, torch
import ev_common as C
from ev_agents import QFunction, DQNController, evaluate, ACT, HP
from ev_common import build_state, state_size, day_config, make_env, discrete_to_ev2gym_action
from ev2gym_rl_common import departure_shortfall_kwh

OUT = Path(__file__).parent / "results" / "runs"
VAL_SEED0 = 223 + 50_000


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", required=True, choices=C.STATE_VARIANTS)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--episodes", type=int, default=800)
    ap.add_argument("--validate_from", type=int, default=100)
    ap.add_argument("--validate_every", type=int, default=20)
    ap.add_argument("--days", default="multi", choices=["multi", "single"])
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    name = f"{a.tag}{a.variant}_{a.days}_s{a.seed}"
    OUT.mkdir(parents=True, exist_ok=True)
    sp = C.make_splits()
    train_days = sp["train"] if a.days == "multi" else [C.PHASE1_DAY]
    q = QFunction(state_size(a.variant), ACT, seed=a.seed)
    rng = np.random.default_rng(1000 + a.seed)
    log, best, best_state, best_ep = [], -np.inf, None, 0
    t0 = time.time()
    for ep in range(a.episodes):
        day = train_days[int(rng.integers(len(train_days)))]
        env = make_env(day_config(day), 223 + a.seed * 100_000 + ep)
        s, _ = env.reset(seed=223 + a.seed * 100_000 + ep)
        s = build_state(a.variant, s, env)
        tot = sf = 0.0
        while True:
            idx = q.select_action(s, training=True)
            s2, r, term, trunc, st = env.step(discrete_to_ev2gym_action(env, idx))
            sf += departure_shortfall_kwh(env)
            s2 = build_state(a.variant, s2, env)
            done = bool(term or trunc)
            q.update(s, idx, r, s2, done)
            tot += float(r)
            s = s2
            if done:
                break
        profit = float(st["total_profits"])
        env.close()
        rec = dict(episode=ep + 1, day=day.isoformat(), reward=tot, profit=profit, shortfall_kwh=sf,
                   eps=q.epsilon, val=None)
        if ep + 1 >= a.validate_from and (ep + 1) % a.validate_every == 0:
            q.model.eval()
            rows = evaluate(DQNController(q.model, a.variant), sp["val"], VAL_SEED0)
            q.model.train()
            v = float(np.mean([r["reward"] for r in rows]))
            rec["val"] = v
            if v > best:
                best, best_ep = v, ep + 1
                best_state = copy.deepcopy(q.model.state_dict())
            print(f"[{name}] ep {ep+1} val {v:.2f} best {best:.2f}@{best_ep} ({time.time()-t0:.0f}s)", flush=True)
        log.append(rec)
    q.model.load_state_dict(best_state)
    torch.save(dict(obssize=state_size(a.variant), actsize=ACT, model_state_dict=q.model.state_dict(),
                    variant=a.variant, best_episode=best_ep, best_val=best), OUT / f"{name}.pt")
    json.dump(log, open(OUT / f"{name}_log.json", "w"))
    print(f"[{name}] done best val {best:.2f} @ {best_ep}; {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
