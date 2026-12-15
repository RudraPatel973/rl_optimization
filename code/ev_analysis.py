import glob, json, os
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import ev_common as C
import ev_rule as R
from ev_agents import DQNController

sp = C.make_splits()
a = pd.concat([pd.read_csv(f"results/{n}.csv") for n in ("eval_agents", "eval_baselines", "eval_oracle", "eval_shield")])
a["run"] = a["run"].fillna("-").astype(str)
a["variant_name"] = a["controller"]

def label(c):
    return (c.replace("raw_feat", "raw+feat").replace("norm_feat", "norm+feat").replace(" | multi-day train", " (multi-day)")
             .replace(" | single-day train", " (single-day)"))
a["controller"] = a["controller"].map(label)
per = a.groupby(["set", "controller", "run"]).agg(reward=("reward", "mean"), profit=("profit", "mean"),
        short=("shortfall_kwh", "sum"), req=("required_kwh", "sum"), served=("evs_served", "mean")).reset_index()
per["unmet"] = 100 * per.short / per.req
tab = per.groupby(["set", "controller"]).agg(reward=("reward", "mean"), reward_sd=("reward", "std"), profit=("profit", "mean"),
        profit_sd=("profit", "std"), shortfall_kwh_day=("short", lambda s: s.mean() / 1), unmet_pct=("unmet", "mean"),
        unmet_sd=("unmet", "std"), served=("served", "mean"), n_runs=("run", "count")).reset_index()
ndays = {"test22": 20, "test23": 30}
tab["shortfall_kwh_day"] = tab.apply(lambda r: r.shortfall_kwh_day / ndays[r.set], axis=1)
# headroom captured (profit-based)
for s in ndays:
    f = tab[(tab.set == s) & (tab.controller == "Charge fast")].profit.item()
    o = tab[(tab.set == s) & (tab.controller == "Oracle (perfect foresight)")].profit.item()
    m = tab.set == s
    tab.loc[m, "headroom_captured_pct"] = 100 * (tab.loc[m, "profit"] - f) / (o - f)
tab.round(3).to_csv("results/summary_table.csv", index=False)
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 20)
print(tab.round(2).to_string())

# ---- Fig 1: validation curves
fig, ax = plt.subplots(1, 2, figsize=(9, 3.2))
arms = [("raw", "multi"), ("norm", "multi"), ("raw_feat", "multi"), ("norm_feat", "multi"), ("raw", "single")]
cols = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#7f7f7f"]
for (v, d), c in zip(arms, cols):
    curves = []
    for f in sorted(glob.glob(f"results/runs/{v}_{d}_s*_log.json")):
        log = json.load(open(f)); curves.append([(r["episode"], r["val"]) for r in log if r["val"] is not None])
    if not curves: continue
    ep = np.array([e for e, _ in curves[0]]); vals = np.array([[x for _, x in cv] for cv in curves])
    ax[0].plot(ep, np.median(vals, 0), color=c, label=f"{v} ({d}-day)", lw=1.6)
    ax[0].fill_between(ep, np.percentile(vals, 25, 0), np.percentile(vals, 75, 0), color=c, alpha=0.12)
ax[0].set_yscale("symlog", linthresh=50); ax[0].set_xlabel("training episode"); ax[0].set_ylabel("validation reward (symlog)")
ax[0].set_title("Validation reward, median & IQR over 5 seeds", fontsize=9); ax[0].legend(fontsize=6.5)
for f in sorted(glob.glob("results/runs/rule_s*.json")):
    h = json.load(open(f))["hist"]; ax[1].plot([x["mean_reward"] for x in h], lw=1.4, label=os.path.basename(f)[5:-5] + " (seed)")
ax[1].set_yscale("symlog", linthresh=30); ax[1].set_xlabel("PGPE iteration"); ax[1].set_ylabel("population-mean training reward (symlog)")
ax[1].set_title("4-parameter rule policy: policy-gradient search", fontsize=9); ax[1].legend(fontsize=7)
plt.tight_layout(); plt.savefig("figures/fig_training.png", dpi=200); plt.close()

# ---- Fig 2: bars profit / unmet
order = ["Charge fast", "Phase I DQN (orig ckpt)", "raw (single-day)", "raw (multi-day)", "norm (multi-day)", "raw+feat (multi-day)",
         "norm+feat (multi-day)", "raw (multi-day) + shield", "norm+feat (multi-day) + shield", "Rule policy (4 params)", "Oracle (perfect foresight)"]
fig, ax = plt.subplots(2, 2, figsize=(10, 5.4), sharex=True)
for j, s in enumerate(["test22", "test23"]):
    t = tab[tab.set == s].set_index("controller").loc[order]
    x = np.arange(len(order))
    ax[0, j].bar(x, t.profit, yerr=t.profit_sd.fillna(0), color="#4c72b0", capsize=2)
    ax[0, j].set_title(f"{'Held-out 2022 days (20)' if s=='test22' else '2023 days (30)'}", fontsize=9)
    ax[0, j].set_ylabel("profit (EUR/day)")
    sd = t.unmet_sd.fillna(0).values; lo = np.minimum(sd, t.unmet_pct.values * 0.999)
    ax[1, j].bar(x, t.unmet_pct, yerr=[lo, sd], color="#c44e52", capsize=2); ax[1, j].set_ylabel("unmet energy (%)")
    ax[1, j].set_yscale("log"); ax[1, j].set_ylim(5e-3, 20)
    ax[1, j].set_xticks(x); ax[1, j].set_xticklabels(order, rotation=60, ha="right", fontsize=7)
plt.tight_layout(); plt.savefig("figures/fig_results.png", dpi=200); plt.close()

# ---- Fig 3: gain over fast vs price spread (per day)
d = a.copy()
def day_series(name, ssub):
    x = d[(d.controller == name) & (d.set == ssub)].groupby("day").profit.mean(); return x
fig, ax = plt.subplots(1, 2, figsize=(9, 3.3), sharey=False)
for j, s in enumerate(["test22", "test23"]):
    fast = day_series("Charge fast", s)
    spread = pd.Series({str(dd): C.day_price_stats(dd)[1] for dd in sp[s]}).loc[fast.index]
    for name, c, mk in [("Oracle (perfect foresight)", "k", "o"), ("Rule policy (4 params)", "#2ca02c", "s"),
                        ("raw (multi-day) + shield", "#1f77b4", "^"), ("Phase I DQN (orig ckpt)", "#d62728", "x")]:
        g = (day_series(name, s) - fast).loc[fast.index]
        ax[j].scatter(spread, g, s=14, c=c, marker=mk, label=name, alpha=.8)
    ax[j].axhline(0, color="gray", lw=.6); ax[j].set_xlabel("day price spread, max-min over 28 h (EUR/kWh)")
    ax[j].set_ylabel("profit gain over charge-fast (EUR)"); ax[j].set_title("Held-out 2022" if s == "test22" else "2023", fontsize=9)
ax[0].legend(fontsize=6.5)
plt.tight_layout(); plt.savefig("figures/fig_headroom_vs_spread.png", dpi=200); plt.close()

# correlation numbers
for s in ["test22", "test23"]:
    fast = day_series("Charge fast", s); spread = pd.Series({str(dd): C.day_price_stats(dd)[1] for dd in sp[s]}).loc[fast.index]
    for name in ["Oracle (perfect foresight)", "Rule policy (4 params)"]:
        g = (day_series(name, s) - fast).loc[fast.index]; print(s, name, "corr(gain,spread)=", round(np.corrcoef(g, spread)[0, 1], 2))

# rule parameters
rs = [json.load(open(f))["mu"] for f in sorted(glob.glob("results/runs/rule_s*.json"))]
print("rule theta per seed", np.round(rs, 2).tolist())

# ---- behaviour: share of steps discharging / charging / idle
class Rec:
    def __init__(self, c): self.c, self.n = c, np.zeros(3)
    def get_action(self, env):
        a = self.c.get_action(env); 
        if (a < 0).any(): self.n[0] += 1
        elif (a > 0).any(): self.n[2] += 1
        else: self.n[1] += 1
        return a
from ev2gym.baselines.heuristics import ChargeAsFastAsPossible
from ev_agents import evaluate
ctls = {"Charge fast": ChargeAsFastAsPossible(), "Rule policy": R.RulePolicy(np.mean(rs, 0)),
        "DQN raw multi s0": DQNController.load("results/runs/raw_multi_s0.pt", "raw"),
        "DQN norm+feat multi s0": DQNController.load("results/runs/norm_feat_multi_s0.pt", "norm_feat"),
        "Phase I DQN": DQNController.load("results/ev2gym_dqn_model.pt", "raw")}
beh = {}
for k, c in ctls.items():
    r = Rec(c); evaluate(r, sp["test22"]); beh[k] = (100 * r.n / r.n.sum()).round(1).tolist()
print("behaviour % steps [discharge, idle, charge] on test22:", beh)
json.dump(beh, open("results/behaviour.json", "w"))

# outlier analysis
for s_ in ["test22", "test23"]:
    fast = day_series("Charge fast", s_); orc = day_series("Oracle (perfect foresight)", s_); rule = day_series("Rule policy (4 params)", s_)
    gain_r = (rule - fast); gain_o = (orc - fast)
    worst = gain_r.idxmin(); print(s_, "worst rule day", worst, round(gain_r.min(), 2), "oracle gain that day", round(gain_o[worst], 2), "spread", C.day_price_stats(__import__("datetime").date.fromisoformat(worst)))
    keep = gain_r.index != worst
    print(s_, "headroom captured excluding that day: %.1f%%" % (100 * gain_r[keep].sum() / gain_o[keep].sum()), " incl: %.1f%%" % (100 * gain_r.sum() / gain_o.sum()))
    print(s_, "days rule > fast:", int((gain_r > 0.01).sum()), "/", len(gain_r), " days rule within 1 EUR of oracle:", int(((gain_o - gain_r) < 1).sum()))
