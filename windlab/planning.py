"""Secondary finite-candidate, two-UAV planning probe in SI units.

This evaluates forecast-induced decisions on held-out future grids, not real
flight safety or globally optimal trajectories.  Grid interpolation is clipped
at boundaries, but every resulting domain/stencil excursion is counted rather
than discarded.  Routes and all 82 candidate controls depend only on geometry,
horizon and seed, never on future wind or model outputs.  The caller must
check SI units and true 2-D/3-D geometry before using this probe.
"""
from __future__ import annotations

from itertools import product
import math
import numpy as np


CONFIG = {
    "beta_1_s": 0.35, "max_integration_step_s": 0.05,
    "minimum_separation_m": 3.0, "max_speed_m_s": 5.5,
    "max_control_acceleration_m_s2": 2.5,
    "control_segments": 4, "candidate_count": 82,
    "tracking_weight": 1.0, "terminal_weight": 3.0,
    "control_weight": 0.025, "segment_change_weight": 0.05,
    "violation_penalty_scale": 1000.0, "feasibility_tolerance": 1e-10,
    "minimum_horizontal_extent_m": 24.0, "minimum_vertical_extent_m": 12.0,
    "maximum_probe_horizon_s": 8.0,
}


class GridWind:
    """Time-linear and spatial multilinear interpolation on rectilinear grids."""
    def __init__(self, fields, spacing, dt, fluid_mask=None):
        self.fields = np.asarray(fields, dtype=np.float64)
        self.ndim = self.fields.ndim - 2
        self.spacing = np.asarray(spacing, dtype=np.float64)
        self.dt = float(dt)
        if self.ndim not in (2, 3) or self.fields.shape[1] != self.ndim:
            raise ValueError("fields must be [T,2,Y,X] or [T,3,Z,Y,X]")
        if self.fields.shape[0] < 2 or min(self.fields.shape[2:]) < 2:
            raise ValueError("at least two times and two nodes per spatial axis are required")
        if self.spacing.shape != (self.ndim,) or np.any(self.spacing <= 0) or not np.isfinite(self.spacing).all():
            raise ValueError("spacing must be positive finite in tensor spatial-axis order")
        if not math.isfinite(self.dt) or self.dt <= 0 or not np.isfinite(self.fields).all():
            raise ValueError("wind values and positive dt must be finite")
        self.spatial_shape = np.asarray(self.fields.shape[2:], dtype=int)
        self.extent = ((self.spatial_shape - 1) * self.spacing)[::-1]
        self.horizon = (len(self.fields)-1) * self.dt
        self.corners = np.array(list(product((0, 1), repeat=self.ndim)), dtype=int)
        self.fluid_mask = None
        if fluid_mask is not None:
            mask = np.asarray(fluid_mask)
            if mask.shape != tuple(self.spatial_shape) or not np.isfinite(mask).all():
                raise ValueError("fluid_mask must be finite and match spatial shape")
            self.fluid_mask = mask.astype(bool)

    def sample(self, points, time):
        points = np.asarray(points, dtype=np.float64)
        original = points.shape
        if original[-1] != self.ndim or not np.isfinite(points).all():
            raise ValueError("points must be finite Cartesian coordinates")
        time = float(time)
        if not math.isfinite(time) or time < -1e-10 or time > self.horizon+1e-10:
            raise ValueError("time is outside the forecast horizon")
        flat = points.reshape(-1, self.ndim)
        out_of_domain = np.any((flat < 0) | (flat > self.extent), axis=1)
        coordinate = np.clip(flat, 0, self.extent)[:, ::-1] / self.spacing
        lower = np.minimum(np.floor(coordinate).astype(int), self.spatial_shape-2)
        fraction = coordinate-lower
        indexes = lower[None, :, :] + self.corners[:, None, :]
        weights = np.prod(np.where(self.corners[:, None, :] == 1,
                                   fraction[None], 1-fraction[None]), axis=-1)
        k = min(int(np.floor(max(0.0, time)/self.dt)), len(self.fields)-2)
        alpha = np.clip(time/self.dt-k, 0., 1.)
        spatial_index = tuple(indexes[:, :, axis] for axis in range(self.ndim))
        first = self.fields[(k, slice(None), *spatial_index)]
        second = self.fields[(k+1, slice(None), *spatial_index)]
        # NumPy advanced indexing produces [corner,point,component].
        value = (((1-alpha)*first + alpha*second)*weights[..., None]).sum(axis=0)
        solid = np.zeros(len(flat), dtype=bool)
        if self.fluid_mask is not None:
            solid = ~self.fluid_mask[spatial_index].all(axis=0)
        return (value.reshape(original), out_of_domain.reshape(original[:-1]),
                solid.reshape(original[:-1]))

    def __call__(self, points, time):
        return self.sample(points, time)[0]


def make_query(extent, horizon, query_seed):
    """A fixed physical-scale crossing encounter, with seed-only perturbation."""
    extent = np.asarray(extent, dtype=float)
    ndim = len(extent)
    rng = np.random.default_rng(int(query_seed))
    angle = float(rng.uniform(-0.2, 0.2))
    rotation = np.eye(ndim)
    rotation[:2, :2] = [[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]]
    center = extent/2
    center[:2] += rng.uniform(-0.5, 0.5, 2)
    p0 = np.zeros((2, ndim)); p1 = p0.copy(); v0 = p0.copy(); v1 = p0.copy()
    p0[:, 0] = -horizon
    p0[:, 1] = [-3.3, 3.3]
    p1[:, 0] = [horizon+0.5, horizon-0.5]
    p1[:, 1] = [-1.35, 1.35]
    v0[:, 0] = [2.2, 1.8]; v0[:, 1] = [0.35, -0.35]
    v1[:, 0] = [2.2, 1.8]
    return {"seed": int(query_seed), "horizon_s": float(horizon),
            "p0": p0@rotation.T+center, "p1": p1@rotation.T+center,
            "v0": v0@rotation.T, "v1": v1@rotation.T, "rotation": rotation}


def reference(time, query):
    horizon = query["horizon_s"]
    s = np.asarray(time)[..., None, None]/horizon
    p0, p1, v0, v1 = (np.asarray(query[k]) for k in ("p0", "p1", "v0", "v1"))
    pos = (2*s**3-3*s**2+1)*p0+(s**3-2*s**2+s)*horizon*v0+(-2*s**3+3*s**2)*p1+(s**3-s**2)*horizon*v1
    vel = (6*s**2-6*s)*p0/horizon+(3*s**2-4*s+1)*v0+(-6*s**2+6*s)*p1/horizon+(3*s**2-2*s)*v1
    acc = (12*s-6)*p0/horizon**2+(6*s-4)*v0/horizon+(-12*s+6)*p1/horizon**2+(6*s-2)*v1/horizon
    return pos, vel, acc


def make_candidates(query, initial_wind=None):
    ndim = query["p0"].shape[-1]
    times = (np.arange(4)+0.5)*query["horizon_s"]/4
    _, velocity, acceleration = reference(times, query)
    current = np.zeros_like(query["p0"]) if initial_wind is None else np.asarray(initial_wind,dtype=float)
    if current.shape != query["p0"].shape or not np.isfinite(current).all():
        raise ValueError("One finite starting wind vector per vehicle is required")
    compensation = CONFIG["beta_1_s"]*current
    nominal = acceleration+CONFIG["beta_1_s"]*velocity-compensation[None]
    if ndim == 2:
        modes = np.array(list(product((-.6, 0., .6), (-.3, 0., .3))))
    else:
        modes = np.array([[0, 0, 0], [-.6, 0, 0], [.6, 0, 0], [0, -.3, 0],
                          [0, .3, 0], [0, 0, -.3], [0, 0, .3],
                          [0, -.3/np.sqrt(2), -.3/np.sqrt(2)], [0, .3/np.sqrt(2), .3/np.sqrt(2)]])
    controls = []
    for first, second in product(modes, repeat=2):
        variation = np.stack((first, second))@query["rotation"].T
        control = nominal.copy()
        control[:2] += variation; control[2:] -= 0.5*variation
        controls.append(control)
    separation = np.zeros_like(nominal)
    separation[:, :, 0] = CONFIG["beta_1_s"]*(query["v0"]@query["rotation"])[:, 0]
    separation[:, 0, 1] = -1.; separation[:, 1, 1] = 1.
    controls.append(separation@query["rotation"].T-compensation[None])
    controls = np.stack(controls)
    norm = np.linalg.norm(controls, axis=-1, keepdims=True)
    controls *= np.minimum(1., CONFIG["max_control_acceleration_m_s2"]/np.maximum(norm, 1e-12))
    return controls


def rollout(field: GridWind, controls, query):
    """Exact frozen-midpoint-wind drag step, not exact continuous flow motion."""
    controls = np.asarray(controls, dtype=float)
    n, _, _, ndim = controls.shape
    horizon = query["horizon_s"]
    steps = max(4, int(np.ceil(horizon/CONFIG["max_integration_step_s"] / 4))*4)
    step_dt = horizon/steps
    beta = CONFIG["beta_1_s"]
    decay = np.exp(-beta*step_dt); integral = -np.expm1(-beta*step_dt)/beta
    p = np.broadcast_to(query["p0"], (n, 2, ndim)).copy()
    v = np.broadcast_to(query["v0"], (n, 2, ndim)).copy()
    min_separation = np.linalg.norm(p[:, 0]-p[:, 1], axis=-1)
    max_speed = np.linalg.norm(v, axis=-1).max(axis=1)
    outside = np.maximum(-p, 0)+np.maximum(p-field.extent, 0)
    domain_violation = outside.max(axis=(1, 2))
    sampled_outside = np.zeros(n, dtype=bool); solid_contact = np.zeros(n, dtype=bool)
    tracking = np.zeros(n)
    _, initial_outside, initial_solid = field.sample(p, 0.)
    sampled_outside |= initial_outside.any(axis=1); solid_contact |= initial_solid.any(axis=1)
    desired_all = reference((np.arange(steps)+1)*step_dt, query)[0]
    for step in range(steps):
        midpoint = p+0.5*step_dt*v
        wind, out, solid = field.sample(midpoint, (step+0.5)*step_dt)
        sampled_outside |= out.any(axis=1); solid_contact |= solid.any(axis=1)
        domain_violation = np.maximum(domain_violation,
            (np.maximum(-midpoint, 0)+np.maximum(midpoint-field.extent, 0)).max(axis=(1, 2)))
        segment = min(3, step*4//steps)
        equilibrium = controls[:, segment]/beta+wind
        new_p = p+integral*v+(step_dt-integral)*equilibrium
        new_v = decay*v+(1-decay)*equilibrium
        relative = p[:, 0]-p[:, 1]
        change = (new_p[:, 0]-new_p[:, 1])-relative
        fraction = np.clip(-np.sum(relative*change, axis=-1)/np.maximum(np.sum(change**2, axis=-1), 1e-15), 0, 1)
        min_separation = np.minimum(min_separation, np.linalg.norm(relative+fraction[:, None]*change, axis=-1))
        max_speed = np.maximum(max_speed, np.linalg.norm(new_v, axis=-1).max(axis=1))
        domain_violation = np.maximum(domain_violation,
            (np.maximum(-new_p, 0)+np.maximum(new_p-field.extent, 0)).max(axis=(1, 2)))
        tracking += np.mean((new_p-desired_all[step])**2, axis=(1, 2))*step_dt
        p, v = new_p, new_v
    _, endpoint_outside, endpoint_solid = field.sample(p, horizon)
    sampled_outside |= endpoint_outside.any(axis=1); solid_contact |= endpoint_solid.any(axis=1)
    endpoint = np.mean((p-query["p1"])**2, axis=(1, 2))
    control_norm = np.linalg.norm(controls, axis=-1).max(axis=(1, 2))
    effort = np.sum(controls**2, axis=(1, 2, 3))*horizon/4
    changes = np.sum(np.diff(controls, axis=1)**2, axis=(1, 2, 3))
    cost = (CONFIG["tracking_weight"]*tracking+CONFIG["terminal_weight"]*endpoint
            +CONFIG["control_weight"]*effort+CONFIG["segment_change_weight"]*changes)
    violation = (np.maximum(CONFIG["minimum_separation_m"]-min_separation, 0)**2
                 +np.maximum(max_speed-CONFIG["max_speed_m_s"], 0)**2
                 +domain_violation**2+solid_contact.astype(float)
                 +np.maximum(control_norm-CONFIG["max_control_acceleration_m_s2"], 0)**2)
    feasible = (violation <= CONFIG["feasibility_tolerance"]) & ~sampled_outside & ~solid_contact
    # Adaptive offset enforces feasible-first selection for every finite bank.
    # Regret is defined for this disclosed penalized finite-bank objective.
    offset = 1.+float(cost.max())
    penalized = cost+(~feasible)*(offset+CONFIG["violation_penalty_scale"]*violation)
    return {"cost": cost, "penalized_cost": penalized, "violation": violation,
            "feasible": feasible, "min_separation_m": min_separation,
            "max_speed_m_s": max_speed, "domain_violation_m": domain_violation,
            "out_of_domain": sampled_outside | (domain_violation > 0),
            "solid_contact": solid_contact, "max_control_acceleration_m_s2": control_norm,
            "final_position_m": p, "final_velocity_m_s": v,
            "penalty_offset": offset, "integration_steps": steps, "integration_dt_s": step_dt}


def _as_lists(result):
    return {key: value.tolist() if isinstance(value, np.ndarray) else value for key, value in result.items()}


def evaluate_sample(prediction, truth, last_field, spacing, dt, query_seed=0, queries=2, fluid_mask=None,
                    use_start_wind=False):
    prediction, truth, last_field = (np.asarray(x, dtype=float) for x in (prediction, truth, last_field))
    if prediction.shape != truth.shape or prediction.shape[1:] != last_field.shape:
        raise ValueError("prediction/truth must match [H,C,*grid] and last_field [C,*grid]")
    if not isinstance(queries, int) or queries < 1:
        raise ValueError("queries must be a positive integer")
    # The optional probe grants only local t=0 wind measurements at p0. The
    # prediction on [0,dt] uses its own first decoded frame; no complete t=0
    # truth grid is shared with that receiver. The original probe is unchanged.
    prediction_start=prediction[:1] if use_start_wind else last_field[None]
    predicted = GridWind(np.concatenate((prediction_start, prediction)), spacing, dt, fluid_mask)
    actual = GridWind(np.concatenate((last_field[None], truth)), spacing, dt, fluid_mask)
    reasons = []
    if min(predicted.extent[:2]) < CONFIG["minimum_horizontal_extent_m"]:
        reasons.append("horizontal domain is below fixed probe's 24 m minimum")
    if predicted.ndim == 3 and predicted.extent[2] < CONFIG["minimum_vertical_extent_m"]:
        reasons.append("vertical domain is below fixed probe's 12 m minimum")
    if predicted.horizon > CONFIG["maximum_probe_horizon_s"]:
        reasons.append("forecast horizon exceeds fixed probe's 8 s supported range")
    if predicted.horizon < 0.5:
        reasons.append("forecast horizon is below fixed probe's 0.5 s minimum")
    if reasons:
        return {"applicable": False, "reason": "; ".join(reasons), "rows": [], "summary": {},
                "extent_xyz_m": predicted.extent.tolist(), "horizon_s": predicted.horizon}
    rows = []
    for order in range(queries):
        seed = int(query_seed)+order*1000003
        query = make_query(predicted.extent, predicted.horizon, seed)
        current=actual(query["p0"],0.) if use_start_wind else None
        controls = make_candidates(query,initial_wind=current)
        predicted_results = rollout(predicted, controls, query)
        true_results = rollout(actual, controls, query)
        chosen = int(np.argmin(predicted_results["penalized_cost"]))
        oracle = int(np.argmin(true_results["penalized_cost"]))
        true_feasible = bool(true_results["feasible"][chosen])
        oracle_infeasible = not bool(np.any(true_results["feasible"]))
        regret = float(true_results["penalized_cost"][chosen]-true_results["penalized_cost"][oracle])
        row = {"query_seed": seed, "candidate_count": len(controls), "chosen": chosen, "oracle": oracle,
               "reference_agreement": chosen == oracle,
               "prediction_no_feasible_candidate": not bool(np.any(predicted_results["feasible"])),
               "oracle_infeasible": oracle_infeasible, "true_feasible": true_feasible,
               "true_violation": not true_feasible, "true_violation_score": float(true_results["violation"][chosen]),
               "true_chosen_cost": float(true_results["cost"][chosen]),
               "true_oracle_cost": float(true_results["cost"][oracle]),
               "true_chosen_penalized_cost": float(true_results["penalized_cost"][chosen]),
               "true_penalized_regret": regret, "regret": regret,
               "true_feasible_cost_regret": float(true_results["cost"][chosen]-true_results["cost"][oracle]) if true_feasible and not oracle_infeasible else None,
               "true_min_separation_m": float(true_results["min_separation_m"][chosen]),
               "true_max_speed_m_s": float(true_results["max_speed_m_s"][chosen]),
               "true_domain_violation_m": float(true_results["domain_violation_m"][chosen]),
               "true_out_of_domain": bool(true_results["out_of_domain"][chosen]),
               "true_solid_contact": bool(true_results["solid_contact"][chosen]),
               "query": {k: v.tolist() if isinstance(v, np.ndarray) else v for k, v in query.items()},
               "controls": controls.tolist(), "predicted_candidates": _as_lists(predicted_results),
               "true_candidates": _as_lists(true_results)}
        if current is not None:
            row["initial_wind_at_p0_m_s"]=current.tolist()
        rows.append(row)
    summary = {"queries": len(rows), "candidate_count": CONFIG["candidate_count"],
               "mean_true_chosen_cost": float(np.mean([r["true_chosen_cost"] for r in rows])),
               "mean_true_penalized_regret": float(np.mean([r["true_penalized_regret"] for r in rows])),
               "true_violation_count": sum(r["true_violation"] for r in rows),
               "oracle_infeasible_count": sum(r["oracle_infeasible"] for r in rows),
               "true_out_of_domain_count": sum(r["true_out_of_domain"] for r in rows),
               "true_solid_contact_count": sum(r["true_solid_contact"] for r in rows),
               "reference_agreement_count": sum(r["reference_agreement"] for r in rows)}
    return {"applicable": True, "reason": None, "rows": rows, "summary": summary,
            "extent_xyz_m": predicted.extent.tolist(), "horizon_s": predicted.horizon,
            "config": CONFIG.copy(), "claim_scope": "finite-candidate grid simulation; not real flight safety",
            "truth_at_t0": ("Two local starting wind vectors for the common controls; forecast first frame repeated to t0"
                            if use_start_wind else "shared last observation; future snapshots are held-out truth"),
            "regret_definition": "true penalized chosen cost minus minimum true penalized cost over same 82 candidates"}
