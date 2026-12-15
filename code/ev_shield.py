"""DQN + deadline shield: the learned policy decides the economics, a hard rule guarantees deadlines.
If any needy EV has laxity <= th, the charge count is raised so that EV is charged (and any
discharge request is cancelled). Threshold th is chosen on validation days only."""
import csv, glob, os, sys
from multiprocessing import Pool
import numpy as np, torch
import ev_common as C
import ev_rule as R
from ev_agents import DQNController, evaluate

sp = C.make_splits()


class ShieldedDQN:
    def __init__(self, base, th):
        self.base, self.th = base, th

    def get_action(self, env):
        s = C.build_state(self.base.variant, env._get_observation(), env)
        with torch.no_grad():
            idx = int(self.base.model(torch.as_tensor(s).unsqueeze(0)).argmax(1).item())
        evs = R._evs(env)
        k = R._count_for(evs, lambda e: e[3] > 1e-6 and e[2] <= self.th, True)
        if k > 0:
            idx = max(idx, 10 + k)
        return C.discrete_to_ev2gym_action(env, idx)


def val_job(args):
    path, th = args
    name = os.path.basename(path)[:-3]
    variant = name[: name.rindex("_multi_")]
    rows = evaluate(ShieldedDQN(DQNController.load(path, variant), th), sp["val"], 100223 + 50_000)
    return th, float(np.mean([r["reward"] for r in rows]))


def test_job(args):
    path, th = args
    name = os.path.basename(path)[:-3]
    variant = name[: name.rindex("_multi_")]
    ctl = ShieldedDQN(DQNController.load(path, variant), th)
    out = []
    for setname in ("test22", "test23"):
        for r in evaluate(ctl, sp[setname]):
            out.append(dict(set=setname, controller=f"{variant} | multi-day train + shield", run=name[-2:], **r))
    return out


if __name__ == "__main__":
    pts = sorted(glob.glob("results/runs/*_multi_s*.pt"))
    ths = [-1, 0, 2, 4, 6, 8, 12]
    with Pool(24) as p:
        res = p.map(val_job, [(pt, th) for pt in pts for th in ths])
    for th in ths:
        print("th", th, "val reward", round(np.mean([r for t, r in res if t == th]), 2))
    best = max(ths, key=lambda th: np.mean([r for t, r in res if t == th]))
    print("chosen th (validation):", best)
    with Pool(24) as p:
        out = p.map(test_job, [(pt, best) for pt in pts])
    rows = [r for o in out for r in o]
    with open("results/eval_shield.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
