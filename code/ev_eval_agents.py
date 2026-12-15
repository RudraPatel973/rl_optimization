"""Score every trained agent (and the rule policies) on the held-out test sets."""
import csv, glob, json, os, sys
from multiprocessing import Pool
import numpy as np
import ev_common as C
import ev_rule as R
from ev_agents import DQNController, evaluate

sp = C.make_splits()


def job(path):
    name = os.path.basename(path)[:-3]
    variant, days, seed = name.split("_")[0:1] + [name.split("_")[-2], name.split("_")[-1]]
    variant = name[: name.rindex(f"_{days}_")]
    ctl = DQNController.load(path, variant)
    rows = []
    for setname in ("test22", "test23"):
        for r in evaluate(ctl, sp[setname]):
            rows.append(dict(set=setname, controller=f"{variant} | {days}-day train", run=seed, **r))
    return rows


def rule_job(path):
    th = json.load(open(path))["mu"]
    seed = os.path.basename(path)[:-5].split("_")[-1]
    rows = []
    for setname in ("test22", "test23"):
        for r in evaluate(R.RulePolicy(th), sp[setname]):
            rows.append(dict(set=setname, controller="Rule policy (4 params)", run=seed, **r))
    return rows


if __name__ == "__main__":
    pts = sorted(glob.glob("results/runs/*.pt"))
    rules = sorted(glob.glob("results/runs/rule_s*.json"))
    with Pool(12) as p:
        out = p.map(job, pts) + p.map(rule_job, rules)
    rows = [r for o in out for r in o]
    with open("results/eval_agents.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print(len(rows), "rows from", len(pts), "agents,", len(rules), "rule runs")
