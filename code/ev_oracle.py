"""Perfect-foresight oracle (offline LP) used as an upper bound on achievable reward.

Why our own LP: EV2Gym's Gurobi oracle exceeds the size limit of the free licence.
Model (calibrated against the simulator, see GUIDE in report): each EV j present at steps
[arr_j, dep_j) has battery-side charge x^c_t and discharge x^d_t (kWh per step), each at most
P_j * 0.9 * dt (P_j = min(EV max AC power, 22.17 kW charger limit)); energy e_{t+1} = e_t + x^c - x^d
kept within [min_cap, cap]; e_dep >= desired. Profit = sum_t price_t (x^d - x^c).
The LP actions are replayed in the real simulator and scored with the unchanged reward."""
import sys, csv, copy, datetime
import numpy as np
from scipy.optimize import linprog
from scipy.sparse import lil_matrix
import ev_common as C
from ev2gym.baselines.heuristics import ChargeAsFastAsPossible

EFF, CHARGER_KW = 0.9, 32 * 400 * np.sqrt(3) / 1000.0


def _steps_to_finish(ev, first_amps, limit):
    """Exact number of steps (including the first one at `first_amps`) the real two-stage
    battery model needs to reach the desired capacity charging at full rate afterwards."""
    e = copy.deepcopy(ev)
    for n in range(1, limit + 1):
        e.step(first_amps if n == 1 else 32.0, 400, phases=3, type="AC")
        if e.current_capacity >= e.desired_capacity - 1e-9:
            return n
    return limit + 1


class OracleController:
    """LP plan + feasibility guard: follow the plan unless doing so would make it
    impossible to reach the desired energy by departure (exact battery model)."""
    def __init__(self, plan):             # plan: {ev_id: {step: action in [-1,1]}}
        self.plan = plan

    def get_action(self, env):
        act = np.zeros(env.action_space.shape)
        port = 0
        for cs in env.charging_stations:
            for ev in cs.evs_connected:
                if ev is not None:
                    a = self.plan.get((port, ev.time_of_arrival), {}).get(env.current_step, 0.0)
                    remaining = ev.time_of_departure - env.current_step - 1
                    if ev.current_capacity < ev.desired_capacity - 1e-9:
                        amps = a * 32.0 if a > 0 else (a * 32.0 if a < 0 else 0.0)
                        if _steps_to_finish(ev, amps, remaining) > remaining:
                            a = 1.0
                    act[port] = a
                port += 1
        return act


def _connected_evs(cfg, seed):
    """Which EVs actually occupy a port (and when), observed with a dummy run."""
    env = C.make_env(cfg, seed); env.reset(seed=seed)
    seen, c = {}, ChargeAsFastAsPossible()
    while True:
        port = -1
        for cs in env.charging_stations:
            for ev in cs.evs_connected:
                port += 1
                if ev is not None and (port, ev.time_of_arrival) not in seen:
                    seen[(port, ev.time_of_arrival)] = dict(arr=env.current_step, dep=ev.time_of_departure, cap=ev.battery_capacity,
                                       minc=ev.min_battery_capacity, e0=ev.current_capacity,
                                       des=ev.desired_capacity, pmax=min(ev.max_ac_charge_power, CHARGER_KW),
                                       pdis=min(abs(ev.max_discharge_power), CHARGER_KW))
        _, _, te, tr, _ = env.step(c.get_action(env))
        if te or tr:
            break
    prices = np.array(env.discharge_prices[0], dtype=float)   # EUR/kWh sell price per step
    dt, H = env.timescale / 60.0, env.simulation_length
    env.close()
    return seen, prices, dt, H


def solve(cfg, seed, margin=0.0):
    evs, prices, dt, H = _connected_evs(cfg, seed)
    ids = list(evs)
    idx, n = {}, 0
    for j in ids:
        e = evs[j]
        for t in range(e["arr"], min(e["dep"] - 1, H)):
            idx[(j, t)] = n; n += 2           # charge var, discharge var
    if n == 0:
        return OracleController({}), 0.0
    c = np.zeros(n)
    ub = np.zeros(n)
    for (j, t), k in idx.items():
        e = evs[j]
        c[k] = prices[t]                      # minimise: +price * charge
        c[k + 1] = -prices[t]                 #           -price * discharge
        ub[k] = e["pmax"] * EFF * dt
        ub[k + 1] = e["pdis"] * EFF * dt
    rows, rhs = [], []
    A = lil_matrix((3 * len(idx), n)); b = []; r = 0
    for j in ids:
        e = evs[j]
        ts = [t for t in range(e["arr"], min(e["dep"] - 1, H))]
        for m, t in enumerate(ts):
            for tt in ts[:m + 1]:
                k = idx[(j, tt)]
                A[r, k] = 1; A[r, k + 1] = -1     # e_{t+1} - e0
            b.append(e["cap"] - e["e0"]); r += 1                        # <= cap
            for tt in ts[:m + 1]:
                k = idx[(j, tt)]
                A[r, k] = -1; A[r, k + 1] = 1
            b.append(e["e0"] - e["minc"]); r += 1                       # >= min cap
        if ts:
            for tt in ts:
                k = idx[(j, tt)]
                A[r, k] = -1; A[r, k + 1] = 1
            b.append(-(min(e["des"] + margin, e["cap"]) - e["e0"])); r += 1   # final >= desired
    res = linprog(c, A_ub=A[:r].tocsr(), b_ub=np.array(b), bounds=[(0, u) for u in ub], method="highs")
    if res.status != 0:
        raise RuntimeError(f"LP failed: {res.message}")
    plan = {}
    for (j, t), k in idx.items():
        xc, xd = res.x[k], res.x[k + 1]
        if xc > 1e-9 and xc > xd:
            a = (xc / (EFF * dt)) / CHARGER_KW
        elif xd > 1e-9:
            a = -(xd / (EFF * dt)) / CHARGER_KW
        else:
            continue
        plan.setdefault(j, {})[t] = float(np.clip(a * 1.0005, -1, 1))
    return OracleController(plan), float(-res.fun)


def oracle_episode(day, seed, margin=0.05):
    cfg = C.day_config(day)
    ctl, lp_profit = solve(cfg, seed, margin)
    m = C.run_controller_episode(ctl, cfg, seed)
    m["lp_profit"] = lp_profit
    return m


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "test":
        for d in [datetime.date(2023, 3, 15), datetime.date(2022, 1, 17)]:
            print(d, oracle_episode(d, 100223))
            print(d, C.run_controller_episode(ChargeAsFastAsPossible(), C.day_config(d), 100223))
        sys.exit()
    sp = C.make_splits()
    rows = []
    for setname in ("test22", "test23"):
        for i, day in enumerate(sp[setname]):
            m = oracle_episode(day, C.TEST_SEED0 + i)
            rows.append(dict(set=setname, controller="Oracle (perfect foresight)", day=day.isoformat(),
                             seed=C.TEST_SEED0 + i, **m))
            print(setname, day, round(m["reward"], 2), round(m["lp_profit"], 2), round(m["shortfall_kwh"], 2), flush=True)
    with open("results/eval_oracle.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
