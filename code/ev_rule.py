"""Small interpretable policy (4 parameters) trained with a policy-gradient method over its parameters.

  z      = (current price - mean of the 20-step price window) / 0.1 EUR/kWh
  urgent = connected EVs that still need energy and have laxity <= th_urgent
  cheap  = z <= th_cheap        -> charge every EV that still needs energy
  pricey = z >= th_pricey       -> discharge EVs whose laxity >= th_spare (if none is urgent)
  otherwise                     -> charge only the urgent EVs
Output is one of the same 21 discrete actions the DQN uses."""
import numpy as np
import ev_common as C
from ev_common import PRICE_SCALE, discrete_to_ev2gym_action

NAMES = ["th_urgent (steps)", "th_cheap (z)", "th_pricey (z)", "th_spare (steps)"]
INIT_MEAN = np.array([4.0, -0.5, 0.5, 20.0])
INIT_STD = np.array([4.0, 0.6, 0.6, 12.0])


def _evs(env):
    """Connected EVs as (steps_to_departure, soc, laxity, need) in the adapter's tie-break fields."""
    dt = env.timescale / 60.0
    out = []
    for ev in C._ports(env):
        if ev is None:
            continue
        need = max(0.0, float(ev.desired_capacity - ev.current_capacity))
        power = max(float(ev.max_ac_charge_power), 1e-6) * 0.9 * dt
        lax = (ev.time_of_departure - env.current_step) - np.ceil(need / power)
        out.append((ev.time_of_departure - env.current_step, ev.get_soc(), lax, need))
    return out


def _count_for(evs, wanted, charge):
    """Smallest EV count k such that the adapter's first-k (urgency order) covers every wanted EV."""
    order = sorted(range(len(evs)), key=(lambda i: (evs[i][0], evs[i][1])) if charge
                   else (lambda i: (-evs[i][0], -evs[i][1])))
    k = 0
    for rank, i in enumerate(order):
        if wanted(evs[i]):
            k = rank + 1
    return k


class RulePolicy:
    def __init__(self, theta):
        self.theta = np.asarray(theta, dtype=float)

    def get_action(self, env):
        th_u, th_c, th_p, th_s = self.theta
        raw = env._get_observation()
        n_real = max(1, min(20, env.simulation_length - env.current_step))
        z = (raw[2] - np.mean(raw[2:2 + n_real])) / PRICE_SCALE
        evs = _evs(env)
        needy = lambda e: e[3] > 1e-6
        urgent = lambda e: e[3] > 1e-6 and e[2] <= th_u
        k_urgent = _count_for(evs, urgent, True)
        if z <= th_c:
            idx = 10 + _count_for(evs, needy, True)
        elif z >= th_p and k_urgent == 0:
            idx = 10 - _count_for(evs, lambda e: e[2] >= th_s, False)
        else:
            idx = 10 + k_urgent
        return discrete_to_ev2gym_action(env, int(np.clip(idx, 0, 20)))
