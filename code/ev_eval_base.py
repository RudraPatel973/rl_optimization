"""Evaluate heuristics + the original Phase I checkpoint on the held-out day sets."""
import csv
import ev_common as C
from ev_agents import DQNController, evaluate
from ev2gym.baselines.heuristics import ChargeAsFastAsPossible, ChargeAsLateAsPossible

sp = C.make_splits()
ctl = {"Charge fast": ChargeAsFastAsPossible(), "Charge late": ChargeAsLateAsPossible(),
       "Phase I DQN (orig ckpt)": DQNController.load("results/ev2gym_dqn_model.pt", "raw")}
rows = []
for setname in ("test22", "test23"):
    for name, c in ctl.items():
        for r in evaluate(c, sp[setname]):
            rows.append(dict(set=setname, controller=name, **r))
        print(setname, name, flush=True)
with open("results/eval_baselines.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
