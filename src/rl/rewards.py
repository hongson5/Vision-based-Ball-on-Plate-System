"""Pure, versioned reward calculation; diagnostics are step contributions in SI units.

Version 1 deliberately retains the original arithmetic and speed-cost cap.
Version 2 is a braking-aware rate (maximum 1.5/s), integrated over control_dt.
IK rejection and failure are discrete event penalties, not rates. Its quadratic
costs are deliberately uncapped: arbitrary high-speed states can make failure
preferable, so the -5 event penalty is not a global no-early-death guarantee.
"""
import math

import numpy as np


def compute_reward(xy, velocity, action, previous_action, control_dt, *,
                   version=1, ik_rejected=False, failure=False):
    """Return ``(total, terms)`` without mutating inputs or simulator state.

    All diagnostic values are finite Python floats and JSON serializable.
    ``terms`` contains additive per-step contributions (including event costs).
    Privileged xy/velocity are reward-only inputs, never actor observations.
    """
    if type(version) is not int or version not in (1, 2, 3):
        raise ValueError('Reward version must be integer 1, 2 or 3')
    vectors = [np.asarray(v, dtype=float) for v in (xy, velocity, action, previous_action)]
    if any(v.shape != (2,) or not np.all(np.isfinite(v)) for v in vectors):
        raise ValueError('Reward inputs must be finite two-dimensional vectors')
    if not math.isfinite(control_dt) or control_dt <= 0:
        raise ValueError('control_dt must be positive and finite')
    xy, velocity, action, previous_action = vectors
    distance2 = float(xy @ xy)
    speed2 = float(velocity @ velocity)
    action2 = float(action @ action)
    delta2 = float(np.sum((action - previous_action) ** 2))
    if version == 1:
        position = math.exp(-distance2 / .02**2)
        speed_cost = -.05 * min(speed2 / .3**2, 100)
        # Keep exactly the original grouping for bit-for-bit legacy rewards.
        total = control_dt * (position + speed_cost - .02 * action2 - .01 * delta2)
        terms = dict(position=control_dt * position, speed_cost=control_dt * speed_cost,
                     action_cost=-control_dt * .02 * action2,
                     action_delta_cost=-control_dt * .01 * delta2)
    elif version == 2:
        position = math.exp(-distance2 / .02**2)
        rates = dict(position=position,
                     settled_bonus=.5 * math.exp(-distance2 / .01**2 - speed2 / .03**2),
                     distance_cost=-.5 * distance2 / .05**2,
                     speed_cost=-.3 * speed2 / .10**2,
                     braking_cost=-.3 * position * speed2 / .10**2,
                     action_cost=-.02 * action2, action_delta_cost=-.01 * delta2)
        terms = {key: float(control_dt * value) for key, value in rates.items()}
        total = sum(terms.values())
    else:
        # Version 3: proximity-scaled action penalty.  Near the target, acting
        # is expensive (up to ~2.0 * ||a||²) so the agent learns to relax; far
        # from the target, action cost reverts to the v2 baseline (0.02).
        # Settled bonus is doubled and the speed gate tightened to reward
        # genuine stillness, not just proximity.
        position = math.exp(-distance2 / .02**2)
        settled_bonus = 1.0 * math.exp(-distance2 / .01**2 - speed2 / .02**2)
        proximity = math.exp(-distance2 / .02**2)
        rates = dict(position=position,
                     settled_bonus=settled_bonus,
                     distance_cost=-.5 * distance2 / .05**2,
                     speed_cost=-.3 * speed2 / .10**2,
                     braking_cost=-.3 * proximity * speed2 / .10**2,
                     action_cost=-(.02 + 2.0 * proximity) * action2,
                     action_delta_cost=-.01 * delta2)
        terms = {key: float(control_dt * value) for key, value in rates.items()}
        total = sum(terms.values())
    terms['ik_rejection'] = -.1 * bool(ik_rejected)
    terms['failure'] = -5. if failure else 0.
    total -= .1 * bool(ik_rejected)
    if failure:
        total -= 5.
    if not math.isfinite(total) or not all(math.isfinite(value) for value in terms.values()):
        raise ValueError('Reward arithmetic must remain finite')
    return float(total), terms
