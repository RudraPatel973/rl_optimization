"""Phase II shared code: multi-day environments, state variants, fast price lookup.

Builds on the Phase I helper module (ev2gym_rl_common.py, unchanged).
"""
import datetime
import warnings
warnings.filterwarnings("ignore")
from pathlib import Path

import numpy as np
import pandas as pd
import pkg_resources
import yaml

import ev2gym.models.ev2gym_env as _envmod
from ev2gym_rl_common import (
    RESULTS_DIR, SEED, build_config, make_env, normalize_state,
    run_controller_episode, discrete_to_ev2gym_action,
)

# ----------------------------------------------------------------------------
# Fast price lookup (the stock loader re-parses the 5.5 MB CSV every episode,
# ~4 s; this gives identical prices from a dict built once).
# ----------------------------------------------------------------------------
_TABLE = None


def _table():
    global _TABLE
    if _TABLE is None:
        path = pkg_resources.resource_filename(
            "ev2gym", "data/Netherlands_day-ahead-2015-2024.csv")
        df = pd.read_csv(path)
        ts = pd.DatetimeIndex(df["Datetime (UTC)"])
        _TABLE = {(y, m, d, h): p / 1000.0 for y, m, d, h, p in
                  zip(ts.year, ts.month, ts.day, ts.hour, df["Price (EUR/MWhe)"])}
    return _TABLE


def fast_load_prices(env):
    table = _table()
    charge = np.zeros((env.cs, env.simulation_length))
    date = env.sim_date
    for i in range(env.simulation_length):
        p = table[(date.year, date.month, date.day, date.hour)]
        charge[:, i] = -p
        date += datetime.timedelta(minutes=env.timescale)
    discharge = -charge * env.config["discharge_price_factor"]
    return charge, discharge


_envmod.load_electricity_prices = fast_load_prices

# ----------------------------------------------------------------------------
# Days
# ----------------------------------------------------------------------------
CFG_DIR = RESULTS_DIR / "day_configs"
PHASE1_DAY = datetime.date(2022, 1, 17)


def weekdays(start, end):
    d, out = start, []
    while d <= end:
        if d.weekday() < 5:
            out.append(d)
        d += datetime.timedelta(days=1)
    return out


def make_splits(seed=0):
    """Train / validation: disjoint 2022 weekdays. Test A: held-out 2022 weekdays
    (same year, unseen day). Test B: 2023 weekdays (new year, new price regime)."""
    rng = np.random.default_rng(seed)
    d22 = [d for d in weekdays(datetime.date(2022, 1, 3), datetime.date(2022, 12, 30))]
    perm = list(rng.permutation(len(d22)))
    d22 = [d22[i] for i in perm]
    test22 = d22[:20]
    val = d22[20:40]
    train = d22[40:]
    if PHASE1_DAY in test22 + val:        # keep the Phase I day in the training pool
        for lst in (test22, val):
            if PHASE1_DAY in lst:
                lst.remove(PHASE1_DAY)
                lst.append(train.pop(0))
        train.append(PHASE1_DAY)
    d23 = weekdays(datetime.date(2023, 1, 2), datetime.date(2023, 12, 29))
    idx = np.linspace(0, len(d23) - 1, 30).astype(int)
    test23 = [d23[i] for i in idx]
    return dict(train=sorted(train), val=sorted(val), test22=sorted(test22), test23=test23)


def day_config(day):
    """Config file for a given date (cached)."""
    CFG_DIR.mkdir(parents=True, exist_ok=True)
    path = CFG_DIR / f"{day.isoformat()}.yaml"
    if path.exists():
        return path
    # Parallel workers (PGPE pool, concurrent DQN runs) used to race here:
    # build_config() rewrites the shared base config on every call, so another
    # process could read it half-written. Serialise creation with a file lock
    # and publish each day config with an atomic rename.
    import fcntl, os, tempfile
    with open(CFG_DIR / ".lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not path.exists():
            base = build_config()
            with open(base, encoding="utf-8") as f:
                cfg = yaml.safe_load(f)
            cfg.update(year=day.year, month=day.month, day=day.day, random_day=False)
            fd, tmp = tempfile.mkstemp(dir=CFG_DIR, suffix=".tmp")
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                yaml.safe_dump(cfg, f, sort_keys=False)
            os.replace(tmp, path)
    return path


def day_price_stats(day):
    """Mean and spread (max-min) of the 28 h price window used by the simulator."""
    t = _table()
    d = datetime.datetime(day.year, day.month, day.day, 5)
    p = []
    for i in range(28):
        p.append(t[((d + datetime.timedelta(hours=i)).year, (d + datetime.timedelta(hours=i)).month,
                    (d + datetime.timedelta(hours=i)).day, (d + datetime.timedelta(hours=i)).hour)])
    p = np.array(p)
    return float(p.mean()), float(p.max() - p.min())

# ----------------------------------------------------------------------------
# State variants
# ----------------------------------------------------------------------------
PRICE_SCALE = 0.1      # EUR/kWh, fixed constant used to scale mean-subtracted prices
NEED_SCALE = 50.0      # kWh
LAX_SCALE = 112.0      # steps
N_PORTS = 10

STATE_VARIANTS = ("raw", "norm", "raw_feat", "norm_feat")


def _ports(env):
    for station in env.charging_stations:
        for ev in station.evs_connected:
            yield ev


def ev_features(env):
    """Per port: energy still needed (kWh, scaled) and laxity (steps, scaled).
    laxity = steps until departure - minimum steps to finish at full charge rate."""
    dt = env.timescale / 60.0
    out = []
    for ev in _ports(env):
        if ev is None:
            out += [0.0, 0.0]
            continue
        need = max(0.0, float(ev.desired_capacity - ev.current_capacity))
        power = max(float(ev.max_ac_charge_power), 1e-6) * 0.9 * dt  # kWh/step incl. efficiency
        min_steps = np.ceil(need / power)
        lax = (ev.time_of_departure - env.current_step) - min_steps
        out += [need / NEED_SCALE, float(np.clip(lax, -LAX_SCALE, LAX_SCALE)) / LAX_SCALE]
    return np.array(out, dtype=np.float32)


def build_state(variant, raw_state, env):
    """raw_state is the stock V2G_profit_max observation."""
    s = normalize_state(raw_state, env)        # Phase I scaling
    if variant.startswith("norm"):
        prices = np.asarray(raw_state[2:22], dtype=np.float32)
        # Remaining prices past the horizon are zero-padded by the env; only
        # average over the real part of the window.
        n_real = max(1, min(20, env.simulation_length - env.current_step))
        mean = prices[:n_real].mean()
        s[2:22] = np.where(np.arange(20) < n_real, (prices - mean) / PRICE_SCALE, 0.0)
    if variant.endswith("feat"):
        s = np.concatenate([s, ev_features(env)])
    return s.astype(np.float32)


def state_size(variant):
    return 42 + (2 * N_PORTS if variant.endswith("feat") else 0)


# Test-scenario seed base. 9_000_223 is disjoint from every training seed (DQN: 223+s*1e5+ep < 5e5; rule: <1e6)
# and from validation seeds (50_223.., 150_223..). The original run used 100_223, which DQN seed 1 also trained on.
import os as _os
TEST_SEED0 = int(_os.environ.get("EV_TEST_SEED0", 9_000_223))
