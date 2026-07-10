"""
Agent3: iterative sizing. Each round quantifies action/param_change and observation impact
(result_delta, gap_delta), analyzes the current state against the target, and outputs the next (L, gm_id) action.
"""
import os
import sys
import json
import time

_agents = os.path.dirname(os.path.abspath(__file__))
_scene_dir = os.path.dirname(_agents)
_root = os.path.dirname(_scene_dir)
if _root not in sys.path:
    sys.path.insert(0, _root)

from agents.utils import read_sys_prompt, read_human_prompt, is_specs_met, compute_q, W_MAX_UM, get_best_entry, compute_S, sr_spec_enabled

# Sleeve topology: device to group map, used to detect whether the previous round changed multiple groups.
_DEVICE_GROUP = {
    "XM1": "input", "XM2": "input",
    "XM3": "load", "XM4": "load",
    "XM5": "upper_cascode", "XM6": "upper_cascode",
    "XM7": "lower_cascode", "XM8": "lower_cascode",
    "XM9": "tail",
}


def _groups_changed(param_change: dict) -> set:
    """Return the role-group set touched by param_change."""
    if not param_change:
        return set()
    return {_DEVICE_GROUP.get(dev, dev) for dev in param_change if _DEVICE_GROUP.get(dev)}


def _is_collapse(entry: dict, w_max_um: float = None) -> bool:
    """Return True when this round is a parameter collapse: all main metrics are zero or some device width is abnormally large."""
    if not entry:
        return False
    results = entry.get("results") or {}
    if (float(results.get("Gain") or 0) == 0 and float(results.get("GBW") or 0) == 0
            and float(results.get("PM") or 0) == 0):
        return True
    threshold = float(w_max_um) if w_max_um is not None else W_MAX_UM
    params = entry.get("params") or {}
    for _dev, p in params.items():
        if isinstance(p, dict):
            w = p.get("W")
            if w is not None and float(w) >= threshold:
                return True
    return False


def _collapse_between(prev_entry: dict, curr_entry: dict, sr_enabled: bool = True) -> bool:
    """Return True when the current entry is clearly a collapse relative to the previous entry."""
    if not prev_entry or not curr_entry:
        return False
    prev_gap = prev_entry.get("gap") or {}
    last_gap = curr_entry.get("gap") or {}
    try:
        metrics = ("Gain", "GBW", "PM", "SR") if sr_enabled else ("Gain", "GBW", "PM")
        for k in metrics:
            if k in last_gap and k in prev_gap:
                cur = float(last_gap.get(k) or 0)
                prev = float(prev_gap.get(k) or 0)
                if cur < prev - 30.0:
                    return True
        if "IDC" in last_gap and "IDC" in prev_gap:
            cur_idc = float(last_gap.get("IDC") or 0)
            prev_idc = float(prev_gap.get("IDC") or 0)
            if cur_idc > prev_idc + 30.0:
                return True
        worse_count = 0
        for k in ("Gain", "GBW", "PM"):
            if k in last_gap and k in prev_gap:
                cur = float(last_gap.get(k) or 0)
                prev = float(prev_gap.get(k) or 0)
                if cur < prev:
                    worse_count += 1
        if worse_count >= 3:
            return True
    except (TypeError, ValueError):
        pass
    return False

def _collect_collapse_lessons(history: list, device_names: list, w_collapse: float = None, sr_enabled: bool = True):
    """
    Summarize parameter changes in history that previously caused collapse or severe degradation into boundary lessons.
    Return the merged boundary table: {(device, param): {"lower": float or None, "upper": float or None}},
    and a display list [{"device", "param", "direction", "bound", "iter"}, ...] for each raw lesson before merging.
    """
    device_set = {str(d).lower(): d for d in device_names}
    merged = {}  # (canon_dev, param) -> {"lower": v or None, "upper": v or None}
    display_list = []  # Short prompt-facing descriptions; keep every raw lesson

    for i in range(1, len(history)):
        prev_entry = history[i - 1]
        curr_entry = history[i]
        if not _is_collapse(curr_entry, w_max_um=w_collapse) and not _collapse_between(prev_entry, curr_entry, sr_enabled=sr_enabled):
            continue
        prev_params = prev_entry.get("params") or {}
        curr_params = curr_entry.get("params") or {}
        iter_num = curr_entry.get("iter", i)

        for dev_key, curr_p in (curr_params or {}).items():
            if not isinstance(curr_p, dict):
                continue
            canon = device_set.get(str(dev_key).lower()) or dev_key
            prev_p = prev_params.get(dev_key) or prev_params.get(dev_key.upper()) or prev_params.get(dev_key.lower())
            if not isinstance(prev_p, dict):
                continue
            for param in ("L", "gm_id"):
                old_v = prev_p.get(param)
                new_v = curr_p.get(param)
                if old_v is None or new_v is None:
                    continue
                try:
                    old_f, new_f = float(old_v), float(new_v)
                except (TypeError, ValueError):
                    continue
                if abs(new_f - old_f) < 1e-9:
                    continue
                if new_f < old_f:
                    direction, bound = "decrease", new_f
                    key = (canon, param)
                    if key not in merged:
                        merged[key] = {"lower": bound, "upper": None}
                    else:
                        merged[key]["lower"] = max(merged[key]["lower"], bound) if merged[key]["lower"] is not None else bound
                    display_list.append({"device": canon, "param": param, "direction": "decrease", "bound": bound, "iter": iter_num})
                else:
                    direction, bound = "increase", new_f
                    key = (canon, param)
                    if key not in merged:
                        merged[key] = {"lower": None, "upper": bound}
                    else:
                        merged[key]["upper"] = min(merged[key]["upper"], bound) if merged[key]["upper"] is not None else bound
                    display_list.append({"device": canon, "param": param, "direction": "increase", "bound": bound, "iter": iter_num})

    return merged, display_list


def _safe_float(value, default=None):
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _history_learning_view(history: list):
    if not isinstance(history, list):
        return []
    filtered = [entry for entry in history if not entry.get("rejected_step")]
    return filtered if filtered else list(history)


def _latest_effective_entry(history: list):
    if not isinstance(history, list) or not history:
        return {}
    for entry in reversed(history):
        if not entry.get("rejected_step"):
            return entry
    return history[-1]


def _summarize_empirical_sensitivity(history: list, max_entries: int = 10, sr_enabled: bool = True):
    if not isinstance(history, list) or not history:
        return []

    single_group_entries = _recent_single_group_entries(history, max_entries=max_entries)
    if not single_group_entries:
        return []

    result_keys = ["Gain", "GBW", "PM", "i(vmeas)"] + (["SR"] if sr_enabled else [])
    gap_keys = ["Gain", "GBW", "PM", "IDC"] + (["SR"] if sr_enabled else [])
    group_stats = {}
    total_entries = len(single_group_entries)

    for idx, (group, entry) in enumerate(single_group_entries, start=1):
        weight = float(idx)
        param_change = entry.get("param_change") or {}
        result_delta = entry.get("result_delta") or {}
        gap_delta = entry.get("gap_delta") or {}
        stat = group_stats.setdefault(group, {
            "samples": 0,
            "weight_sum": 0.0,
            "recent_weight": 0.0,
            "weighted_abs_param_delta": {"L": 0.0, "gm_id": 0.0},
            "weighted_result_delta": {k: 0.0 for k in result_keys},
            "weighted_gap_delta": {k: 0.0 for k in gap_keys},
            "last_iter": entry.get("iter"),
        })
        stat["samples"] += 1
        stat["weight_sum"] += weight
        if idx == total_entries:
            stat["recent_weight"] = weight
            stat["last_iter"] = entry.get("iter")

        for _dev, changes in param_change.items():
            if not isinstance(changes, dict):
                continue
            for key in ("L", "gm_id"):
                item = changes.get(key)
                if isinstance(item, dict):
                    delta = _safe_float(item.get("delta"), 0.0) or 0.0
                    stat["weighted_abs_param_delta"][key] += weight * abs(delta)

        for key in result_keys:
            stat["weighted_result_delta"][key] += weight * (_safe_float(result_delta.get(key), 0.0) or 0.0)
        for key in gap_keys:
            stat["weighted_gap_delta"][key] += weight * (_safe_float(gap_delta.get(key), 0.0) or 0.0)

    summary = []
    for group, stat in group_stats.items():
        weight_sum = stat["weight_sum"] if stat["weight_sum"] > 0 else 1.0
        weighted_result = {k: round(v / weight_sum, 4) for k, v in stat["weighted_result_delta"].items()}
        weighted_gap = {k: round(v / weight_sum, 4) for k, v in stat["weighted_gap_delta"].items()}
        weighted_param = {k: round(v / weight_sum, 4) for k, v in stat["weighted_abs_param_delta"].items()}

        dominant_help = []
        for metric in ("Gain", "GBW", "PM") + (("SR",) if sr_enabled else ()): 
            val = weighted_gap.get(metric, 0.0)
            if val >= 0.3:
                dominant_help.append(metric)
        main_risk = []
        for metric in ("Gain", "GBW", "PM") + (("SR",) if sr_enabled else ()): 
            val = weighted_gap.get(metric, 0.0)
            if val <= -0.3:
                main_risk.append(metric)
        if weighted_gap.get("IDC", 0.0) <= -3.0:
            dominant_help.append("IDC")
        elif weighted_gap.get("IDC", 0.0) >= 3.0:
            main_risk.append("IDC")

        summary.append({
            "group": group,
            "samples": stat["samples"],
            "last_iter": stat.get("last_iter"),
            "weighted_abs_param_delta": weighted_param,
            "weighted_result_delta": weighted_result,
            "weighted_gap_delta": weighted_gap,
            "dominant_help": dominant_help[:3],
            "main_risk": main_risk[:3],
            "recency_score": round(weight_sum / max(total_entries, 1), 4),
        })

    summary.sort(key=lambda x: (-x["samples"], -x["recency_score"], x["group"]))
    return summary


def _changed_knobs(param_change: dict) -> set:
    knobs = set()
    if not isinstance(param_change, dict):
        return knobs
    for _dev, changes in param_change.items():
        if not isinstance(changes, dict):
            continue
        for key in ("L", "gm_id"):
            item = changes.get(key)
            if isinstance(item, dict):
                delta = _safe_float(item.get("delta"), 0.0) or 0.0
                if abs(delta) > 1e-12:
                    knobs.add(key)
    return knobs


def _summarize_empirical_knob_sensitivity(history: list, max_entries: int = 10, sr_enabled: bool = True):
    if not isinstance(history, list) or not history:
        return []

    single_group_entries = _recent_single_group_entries(history, max_entries=max_entries)
    if not single_group_entries:
        return []

    result_keys = ["Gain", "GBW", "PM", "i(vmeas)"] + (["SR"] if sr_enabled else [])
    gap_keys = ["Gain", "GBW", "PM", "IDC"] + (["SR"] if sr_enabled else [])
    knob_stats = {}
    total_entries = len(single_group_entries)

    for idx, (group, entry) in enumerate(single_group_entries, start=1):
        param_change = entry.get("param_change") or {}
        changed_knobs = _changed_knobs(param_change)
        if len(changed_knobs) != 1:
            continue

        knob = list(changed_knobs)[0]
        weight = float(idx)
        result_delta = entry.get("result_delta") or {}
        gap_delta = entry.get("gap_delta") or {}

        stat = knob_stats.setdefault((group, knob), {
            "samples": 0,
            "weight_sum": 0.0,
            "weighted_abs_delta": 0.0,
            "weighted_result_delta": {k: 0.0 for k in result_keys},
            "weighted_gap_delta": {k: 0.0 for k in gap_keys},
            "last_iter": entry.get("iter"),
        })
        stat["samples"] += 1
        stat["weight_sum"] += weight
        stat["last_iter"] = entry.get("iter")

        abs_delta_sum = 0.0
        abs_delta_count = 0
        for _dev, changes in param_change.items():
            if not isinstance(changes, dict):
                continue
            item = changes.get(knob)
            if isinstance(item, dict):
                delta = _safe_float(item.get("delta"), 0.0) or 0.0
                if abs(delta) > 1e-12:
                    abs_delta_sum += abs(delta)
                    abs_delta_count += 1
        if abs_delta_count > 0:
            stat["weighted_abs_delta"] += weight * (abs_delta_sum / abs_delta_count)

        for key in result_keys:
            stat["weighted_result_delta"][key] += weight * (_safe_float(result_delta.get(key), 0.0) or 0.0)
        for key in gap_keys:
            stat["weighted_gap_delta"][key] += weight * (_safe_float(gap_delta.get(key), 0.0) or 0.0)

    summary = []
    for (group, knob), stat in knob_stats.items():
        weight_sum = stat["weight_sum"] if stat["weight_sum"] > 0 else 1.0
        weighted_result = {k: round(v / weight_sum, 4) for k, v in stat["weighted_result_delta"].items()}
        weighted_gap = {k: round(v / weight_sum, 4) for k, v in stat["weighted_gap_delta"].items()}
        dominant_help = []
        main_risk = []
        for metric in ("Gain", "GBW", "PM") + (("SR",) if sr_enabled else ()):
            val = weighted_gap.get(metric, 0.0)
            if val >= 0.3:
                dominant_help.append(metric)
            elif val <= -0.3:
                main_risk.append(metric)
        if weighted_gap.get("IDC", 0.0) <= -3.0:
            dominant_help.append("IDC")
        elif weighted_gap.get("IDC", 0.0) >= 3.0:
            main_risk.append("IDC")

        summary.append({
            "group": group,
            "knob": knob,
            "samples": stat["samples"],
            "last_iter": stat.get("last_iter"),
            "weighted_abs_delta": round(stat["weighted_abs_delta"] / weight_sum, 4),
            "weighted_result_delta": weighted_result,
            "weighted_gap_delta": weighted_gap,
            "dominant_help": dominant_help[:3],
            "main_risk": main_risk[:3],
            "recency_score": round(weight_sum / max(total_entries, 1), 4),
        })

    summary.sort(key=lambda x: (-x["samples"], -x["recency_score"], x["group"], x["knob"]))
    return summary


def _is_small_result_delta(result_delta: dict, sr_enabled: bool = True) -> bool:
    if not isinstance(result_delta, dict) or not result_delta:
        return False
    checks = [
        abs(_safe_float(result_delta.get("Gain"), 0.0) or 0.0) <= 0.05,
        abs(_safe_float(result_delta.get("GBW"), 0.0) or 0.0) <= 0.50,
        abs(_safe_float(result_delta.get("PM"), 0.0) or 0.0) <= 0.20,
        abs(_safe_float(result_delta.get("i(vmeas)"), 0.0) or 0.0) <= 1.00,
    ]
    if sr_enabled and "SR" in result_delta:
        checks.append(abs(_safe_float(result_delta.get("SR"), 0.0) or 0.0) <= 1.00)
    return all(checks)



def _recent_single_group_entries(history: list, max_entries: int = 8):
    history_view = _history_learning_view(history)
    if not isinstance(history_view, list) or not history_view:
        return []
    out = []
    for entry in history_view[-max_entries:]:
        param_change = entry.get("param_change") or {}
        groups = _groups_changed(param_change)
        if len(groups) == 1:
            out.append((list(groups)[0], entry))
    return out





def _detect_saturated_groups(history: list, sr_enabled: bool = True, max_entries: int = 8):
    recent = _recent_single_group_entries(history, max_entries=max_entries)
    if not recent:
        return {}
    grouped = {}
    for group, entry in recent:
        grouped.setdefault(group, []).append(entry)

    saturated = {}
    for group, entries in grouped.items():
        if not entries:
            continue
        last_entry = entries[-1]
        last_delta = last_entry.get("result_delta") or {}
        if _is_small_result_delta(last_delta, sr_enabled=sr_enabled):
            window = entries[-2:] if len(entries) >= 2 else entries[-1:]
            n = max(len(window), 1)
            saturated[group] = {
                "reason": "no_op",
                "samples": len(entries),
                "avg_gain": round(sum((_safe_float((e.get("result_delta") or {}).get("Gain"), 0.0) or 0.0) for e in window) / n, 4),
                "avg_gbw": round(sum((_safe_float((e.get("result_delta") or {}).get("GBW"), 0.0) or 0.0) for e in window) / n, 4),
                "avg_pm": round(sum((_safe_float((e.get("result_delta") or {}).get("PM"), 0.0) or 0.0) for e in window) / n, 4),
            }
            continue

        if len(entries) >= 2:
            window = entries[-2:]
            avg_gain = sum((_safe_float((e.get("result_delta") or {}).get("Gain"), 0.0) or 0.0) for e in window) / 2.0
            avg_gbw = sum((_safe_float((e.get("result_delta") or {}).get("GBW"), 0.0) or 0.0) for e in window) / 2.0
            avg_pm = sum((_safe_float((e.get("result_delta") or {}).get("PM"), 0.0) or 0.0) for e in window) / 2.0
            if avg_gain <= 0.15 and avg_pm < -0.30:
                saturated[group] = {
                    "reason": "weak_gain",
                    "samples": len(entries),
                    "avg_gain": round(avg_gain, 4),
                    "avg_gbw": round(avg_gbw, 4),
                    "avg_pm": round(avg_pm, 4),
                }
    return saturated

def _direction_tag(avg_delta: float):
    if avg_delta > 1e-12:
        return "increase"
    if avg_delta < -1e-12:
        return "decrease"
    return "hold"


def _collect_negative_direction_lessons(history: list, sr_enabled: bool = True, max_entries: int = 6):
    if not isinstance(history, list) or not history:
        return []

    lessons = []
    recent = history[-max_entries:]
    for entry in recent:
        param_change = entry.get("param_change") or {}
        if not isinstance(param_change, dict) or not param_change:
            continue
        groups = _groups_changed(param_change)
        if len(groups) != 1:
            continue
        group = list(groups)[0]
        result_delta = entry.get("result_delta") or {}
        gap_delta = entry.get("gap_delta") or {}

        worsened = []
        improved = []
        for metric in ("Gain", "GBW", "PM") + (("SR",) if sr_enabled else ()):
            v = _safe_float(gap_delta.get(metric), 0.0) or 0.0
            if v <= -0.2:
                worsened.append(metric)
            elif v >= 0.2:
                improved.append(metric)

        broad_bad = len(worsened) >= 2 and len(improved) == 0
        rejected = bool(entry.get("rejected_step"))
        if not broad_bad and not rejected:
            continue

        knob_directions = {}
        active_knobs = []
        for knob in ("L", "gm_id"):
            deltas = []
            for _dev, changes in param_change.items():
                if not isinstance(changes, dict):
                    continue
                item = changes.get(knob)
                if isinstance(item, dict):
                    delta = _safe_float(item.get("delta"), 0.0) or 0.0
                    if abs(delta) > 1e-12:
                        deltas.append(delta)
            if deltas:
                knob_directions[knob] = _direction_tag(sum(deltas) / len(deltas))
                active_knobs.append(knob)

        lesson_type = "single_knob_negative" if len(active_knobs) == 1 else "coupled_move_harmful"
        lesson = {
            "iter": entry.get("iter"),
            "group": group,
            "lesson_type": lesson_type,
            "worsened_metrics": worsened[:4],
            "improved_metrics": improved[:2],
            "result_delta": {
                "Gain": round(_safe_float(result_delta.get("Gain"), 0.0) or 0.0, 4),
                "GBW": round(_safe_float(result_delta.get("GBW"), 0.0) or 0.0, 4),
                "PM": round(_safe_float(result_delta.get("PM"), 0.0) or 0.0, 4),
                **({"SR": round(_safe_float(result_delta.get("SR"), 0.0) or 0.0, 4)} if sr_enabled else {}),
            },
            "reason": entry.get("rejection_reason") or ("broad_degradation" if broad_bad else "negative_direction"),
        }
        if lesson_type == "single_knob_negative":
            knob = active_knobs[0]
            lesson["knob"] = knob
            lesson["direction"] = knob_directions.get(knob)
        else:
            lesson["knob_directions"] = knob_directions
            lesson["note"] = "Do not attribute this coupled harmful move to a single knob without cleaner evidence."

        lessons.append(lesson)

    return lessons[-3:]


def _last_single_group_improving_step(history: list):
    if not isinstance(history, list) or not history:
        return None
    last_entry = history[-1]
    param_change = last_entry.get("param_change") or {}
    groups = _groups_changed(param_change)
    if len(groups) != 1:
        return None
    group = list(groups)[0]
    result_delta = last_entry.get("result_delta") or {}
    gain_up = _safe_float(result_delta.get("Gain"), 0.0) or 0.0
    gbw_up = _safe_float(result_delta.get("GBW"), 0.0) or 0.0
    pm_down = _safe_float(result_delta.get("PM"), 0.0) or 0.0
    devices = []
    step = {}
    for dev, changes in param_change.items():
        if not isinstance(changes, dict):
            continue
        devices.append(dev)
        step[dev] = {}
        for key in ("L", "gm_id"):
            item = changes.get(key)
            if isinstance(item, dict) and item.get("delta") is not None:
                try:
                    step[dev][key] = float(item.get("delta"))
                except (TypeError, ValueError):
                    pass
    if not devices:
        return None
    return {
        "group": group,
        "devices": devices,
        "step": step,
        "gain_delta": gain_up,
        "gbw_delta": gbw_up,
        "pm_delta": pm_down,
    }

def _lookup_role(roles: dict, device: str) -> str:
    if not isinstance(roles, dict):
        return ""
    return roles.get(device) or roles.get(str(device).upper()) or roles.get(str(device).lower()) or ""


def _lookup_prev_param(params: dict, device: str) -> dict:
    if not isinstance(params, dict):
        return {}
    return params.get(device) or params.get(str(device).upper()) or params.get(str(device).lower()) or {}


def _constraint_for_device(constraints: dict, device: str) -> dict:
    if not isinstance(constraints, dict):
        return {}
    return constraints.get(device) or constraints.get(str(device).upper()) or constraints.get(str(device).lower()) or {}


def _clip_and_round_entry(entry: dict, device: str, constraints: dict) -> dict:
    if not isinstance(entry, dict):
        return {}
    cfg = _constraint_for_device(constraints, device)
    L = _safe_float(entry.get("L"))
    g = _safe_float(entry.get("gm_id"))
    if L is None or g is None:
        return {}
    L_min, L_max = _safe_float(cfg.get("L_min")), _safe_float(cfg.get("L_max"))
    g_min, g_max = _safe_float(cfg.get("gm_id_min")), _safe_float(cfg.get("gm_id_max"))
    if L_min is not None:
        L = max(L, L_min)
    if L_max is not None:
        L = min(L, L_max)
    if g_min is not None:
        g = max(g, g_min)
    if g_max is not None:
        g = min(g, g_max)
    return {"L": round(L, 3), "gm_id": round(g, 2)}


def _step_limits(device: str, role: str, topology_config: dict, micro_tuning_phase: bool, specs_met: bool):
    if micro_tuning_phase or specs_met:
        return 0.05, 0.30
    return 0.30, 3.00


def _changed_groups(candidate: dict, base_params: dict, device_names: list, roles: dict):
    groups = {}
    for device in device_names:
        current = candidate.get(device)
        prev = _lookup_prev_param(base_params, device)
        if not isinstance(current, dict) or not isinstance(prev, dict):
            continue
        if _safe_float(current.get("L")) == _safe_float(prev.get("L")) and _safe_float(current.get("gm_id")) == _safe_float(prev.get("gm_id")):
            continue
        group = _lookup_role(roles, device) or _DEVICE_GROUP.get(str(device).upper()) or device
        groups.setdefault(group, []).append(device)
    return groups


def _postprocess_candidate(candidate: dict, *, base_params: dict, constraints: dict,
                           device_names: list, roles: dict, topology_config: dict,
                           micro_tuning_phase: bool, specs_met: bool):
    cfg = topology_config or {}
    processed = {}
    for device in device_names:
        prev = _lookup_prev_param(base_params, device)
        proposed = candidate.get(device) if isinstance(candidate.get(device), dict) else prev
        entry = _clip_and_round_entry(proposed, device, constraints)
        if not entry:
            entry = _clip_and_round_entry(prev, device, constraints)
        if not entry:
            continue

        role = _lookup_role(roles, device)
        max_dL, max_dg = _step_limits(device, role, cfg, micro_tuning_phase, specs_met)
        prev_L = _safe_float(prev.get("L"))
        prev_g = _safe_float(prev.get("gm_id"))
        if prev_L is not None and max_dL is not None:
            entry["L"] = round(max(min(entry["L"], prev_L + max_dL), prev_L - max_dL), 3)
        if prev_g is not None and max_dg is not None:
            entry["gm_id"] = round(max(min(entry["gm_id"], prev_g + max_dg), prev_g - max_dg), 2)

        prev_W = _safe_float(prev.get("W"))
        if prev_W is not None and prev_W > 400 and "common_source_common_gate" in role:
            if prev_L is not None and entry["L"] > prev_L:
                entry["L"] = round(prev_L, 3)
            if prev_g is not None and entry["gm_id"] > prev_g:
                entry["gm_id"] = round(prev_g, 2)

        processed[device] = _clip_and_round_entry(entry, device, constraints)

    return processed


class SizingAgent:
    """Map constraints + history to the next-round (L, gm_id) proposal for each device."""

    def __init__(self):
        self.messages = []
        try:
            from dotenv import load_dotenv
            load_dotenv()
        except Exception:
            pass
        _os = __import__("os")
        self.client = None
        if _os.getenv("DASHSCOPE_API_KEY"):
            from openai import OpenAI
            self.client = OpenAI(
                api_key=_os.getenv("DASHSCOPE_API_KEY"),
                base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
            )

    def _completion(self, messages, response_format=None, max_retries=3):
        """Call the API. Use free-form text when response_format=None, otherwise request JSON. Retry with backoff on 500/502/503 errors."""
        if self.client is None:
            ref = {"XM1": (0.2, 20), "XM2": (0.2, 20), "XM3": (0.85, 14), "XM4": (0.85, 14),
                   "XM5": (0.85, 7.5), "XM6": (0.85, 7.5), "XM7": (0.85, 7.5), "XM8": (0.85, 7.5), "XM9": (0.9, 11)}
            return type("R", (), {"content": json.dumps({d: {"L": L, "gm_id": g} for d, (L, g) in ref.items()})})()
        kwargs = {"temperature": 0.0, "model": "qwen-plus", "messages": messages}
        if response_format is not None:
            kwargs["response_format"] = response_format
        last_err = None
        for attempt in range(max_retries):
            try:
                completion = self.client.chat.completions.create(**kwargs)
                msg = completion.choices[0].message
                if msg.content is None:
                    msg.content = "{}"
                return msg
            except Exception as e:
                last_err = e
                # Retry only on server-side or transient errors: 500, 502, 503, InternalServerError, STOP_ENGINE_ABORT
                retryable = False
                if hasattr(e, "response") and e.response is not None:
                    status = getattr(e.response, "status_code", None)
                    retryable = status in (500, 502, 503)
                err_str = (getattr(e, "message", None) or getattr(e, "body", None) or str(e)) or ""
                type_name = type(e).__name__
                if not retryable and (
                    "internal_server_error" in (getattr(e, "code", "") or "").lower()
                    or "500" in err_str
                    or "STOP_ENGINE_ABORT" in err_str
                    or "InternalServerError" in type_name
                ):
                    retryable = True
                if retryable and attempt < max_retries - 1:
                    wait = 5 * (attempt + 1)
                    time.sleep(wait)
                    continue
                raise
        raise last_err

    def get_response(self, messages):
        """Backward-compatible helper that forces JSON output."""
        return self._completion(messages, response_format={"type": "json_object"})

    def invoke(self, constraints: dict, history: list, device_names: list, topology: dict = None, specs: dict = None, itail: float = None, idc_max: float = None, topology_config: dict = None) -> dict:
        sys3 = read_sys_prompt("sys3_reason.txt")
        roles = (topology or {}).get("device_roles") or (topology or {}).get("roles") or {}
        specs_dict = specs or {}
        sr_enabled = sr_spec_enabled(specs_dict)
        itail = float(itail) if itail is not None else float(specs_dict.get("Itail") or specs_dict.get("I_ref") or 100)
        idc_max = float(idc_max) if idc_max is not None else float(specs_dict.get("IDC_max") or 500)
        # Build current focus text for the next reasoning step.
        raw_last_entry = history[-1] if history else {}
        learning_history = _history_learning_view(history)
        last_entry = _latest_effective_entry(history)
        last_params = last_entry.get("params") or {}
        last_gap = last_entry.get("gap") or {}
        last_results = last_entry.get("results") or {}
        specs_met = last_entry.get("specs_met", False) if last_entry else False

        current_focus = ""
        if not specs_met and last_gap:
            specs_met = is_specs_met(last_gap, specs=specs_dict)

        cfg = topology_config or {}
        main_specs_ok = all(last_gap.get(k) is None or float(last_gap.get(k)) >= 0.0 for k in ("Gain", "GBW", "PM"))
        idc_ok = last_gap.get("IDC") is None or float(last_gap.get("IDC")) <= 0.0
        sr_only_after_assist = (
            sr_enabled
            and bool(last_entry.get("auto_sr_assist"))
            and last_gap.get("SR") is not None and float(last_gap.get("SR")) < 0.0
            and main_specs_ok and idc_ok
        )

        undersatisfied = []
        for k in ("Gain", "GBW", "PM"):
            v = last_gap.get(k)
            if v is not None and v < 0:
                undersatisfied.append((k, v))
        if sr_enabled and last_gap.get("SR") is not None and last_gap["SR"] < 0 and not sr_only_after_assist:
            undersatisfied.append(("SR", last_gap["SR"]))
        if last_gap.get("IDC") is not None and last_gap["IDC"] > 0:
            undersatisfied.append(("IDC", last_gap["IDC"]))
        # Enter micro-tuning only when one primary metric has a small remaining gap and SR/IDC no longer add extra violations.
        micro_tuning_phase = False
        if not specs_met:
            g = last_gap.get("Gain")
            b = last_gap.get("GBW")
            p = last_gap.get("PM")
            n_met = sum(1 for v in (g, b, p) if v is not None and float(v) >= 0)
            neg_main = [(k, float(v)) for k, v in [("Gain", g), ("GBW", b), ("PM", p)] if v is not None and float(v) < 0]
            sr_ok_for_micro = ((not sr_enabled) or last_gap.get("SR") is None or float(last_gap.get("SR")) >= 0.0)
            idc_ok_for_micro = (last_gap.get("IDC") is None or float(last_gap.get("IDC")) <= 0.0)
            if n_met >= 2 and len(neg_main) == 1 and all(abs(v) < 0.5 for _, v in neg_main) and sr_ok_for_micro and idc_ok_for_micro:
                micro_tuning_phase = True

        if sr_only_after_assist:
            current_focus = "All metrics except SR are satisfied; the system auto-increased tail current and re-simulated in the previous round to repair SR first.\n"
            current_focus += "Do not keep treating SR shortfall as the main geometry-optimization target this round, and do not continue chasing SR through tail-current-related geometry changes.\n"
            current_focus += "Use the latest re-run results as the baseline: if the other metrics stay stable, keep structural parameters stable and avoid aggressive SR-driven edits.\n\n"
        elif specs_met:
            # All specs satisfied: switch to Q optimization.
            current_q = last_entry.get("q", 0) if history else 0
            if current_q == 0 and last_results:
                # Recompute Q if history does not carry it.
                current_q = compute_q(last_results)
            best_q = max((float(h.get("q") or 0) for h in learning_history if h.get("specs_met")), default=0)
            gap_pm = last_gap.get("PM")
            current_focus = "All target specs are currently satisfied.\n"
            current_focus += "Current Q = {:.6f}; best historical Q = {:.6f}.\n".format(current_q, best_q)
            current_focus += "This round, keep all specs satisfied while maximizing Q = Gain[dB] x GBW[MHz] / (IDC[uA] x VDD[V]).\n"
            current_focus += "Optimization strategy: adjust parameters moderately within constraints to improve Gain and GBW while reducing IDC, thereby improving Q.\n"
            current_focus += "[Post-spec Q stage] Use small steps only: |Dgm_id| <= 0.3 and |DL| <= 0.05 um. Avoid large moves, or DC may collapse and Q may drop.\n"
            # When PM margin is very small, avoid prescribing a specific device; let the model infer PM-safe moves.
            if gap_pm is not None and 0 < float(gap_pm) <= 1.0:
                current_focus += "\n[Hint] PM margin is extremely small (gap.PM = {:.4f} deg). Avoid any move that would materially reduce PM; only make PM-safe micro-adjustments or hold the current parameters.\n".format(float(gap_pm))
            current_focus += "\n"
        elif not undersatisfied:
            current_focus = "All specs appear satisfied, but the specs_met flag is not set.\n\n"
        else:
            parts = [f"{k}(gap={v})" for k, v in undersatisfied]
            current_focus = "Unsatisfied metrics to prioritize this round: " + ", ".join(parts) + ".\n"
            if micro_tuning_phase:
                current_focus += "\n[Micro-tuning phase] Only one primary metric has a slight remaining gap (|gap| < 0.5), and SR/IDC no longer add extra mismatch. Avoid aggressive multi-direction exploration. Step size: |Dgm_id| <= 0.3 and |DL| <= 0.05 um. Make only the minimum necessary single-objective move with the strongest sensitivity to the remaining gap and the smallest side effect on other metrics.\n\n"
            else:
                # PM-only violation: let the model choose the most effective parameter class from topology plus history.
                only_pm = len(undersatisfied) == 1 and undersatisfied[0][0] == "PM"
                gap_pm_val = undersatisfied[0][1] if only_pm else None
                if only_pm and gap_pm_val is not None and -2.0 <= gap_pm_val < 0:
                    current_focus += "(Only PM is unsatisfied: infer the single most PM-sensitive parameter class from topology and history. If history shows one group is effective, a decisive one-step move is acceptable.)\n"
                if any(abs(v) < 0.3 for _, v in undersatisfied):
                    current_focus += "Some unsatisfied metrics already satisfy |gap| < 0.3. Use micro-step tuning only for them: small L/gm_id adjustments with |Dgm_id| <= 0.3 and |DL| <= 0.05 um.\n\n"
                else:
                    current_focus += "\n"

        if raw_last_entry.get("rejected_step"):
            current_focus += "[Rejected step] The last attempted move was marked as rejected. Do not keep pushing the same direction from the rejected point.\n"
            reason = raw_last_entry.get("rejection_reason")
            baseline_iter = raw_last_entry.get("rollback_baseline_iter")
            if reason:
                current_focus += "Reason: {}\n".format(reason)
            if baseline_iter is not None:
                current_focus += "Anchor back to effective baseline iter = {}.\n\n".format(baseline_iter)

        negative_direction_lessons = _collect_negative_direction_lessons(history, sr_enabled=sr_enabled, max_entries=6)
        if negative_direction_lessons:
            current_focus += "[Negative direction lessons] Use recent history to identify device-group / knob directions that repeatedly worsened the design or led to rejected steps. Lower their priority this round, and do not repeat them unless a clearly different mechanism is justified.\n"
            current_focus += "Lessons: {}\n\n".format(json.dumps(negative_direction_lessons, ensure_ascii=False))

        empirical_sensitivity_summary = _summarize_empirical_sensitivity(learning_history, max_entries=10, sr_enabled=sr_enabled)
        if empirical_sensitivity_summary:
            current_focus += "[Empirical sensitivity hint] Treat param_change / result_delta / gap_delta as primary local evidence. Build a weighted empirical sensitivity matrix from recent single-group moves, with higher weight on newer observations. Use it to re-rank levers, not just to describe them.\n"
            current_focus += "Weighted response summary of recent single-group adjustments (grouped by device group, with higher weight on newer rounds): {}\n\n".format(json.dumps(empirical_sensitivity_summary[:4], ensure_ascii=False))
        empirical_knob_summary = _summarize_empirical_knob_sensitivity(learning_history, max_entries=10, sr_enabled=sr_enabled)
        if empirical_knob_summary:
            current_focus += "[Knob sensitivity] Separate group choice from knob choice. For any important group, explicitly decide whether L or gm_id is the better knob in the current region; do not keep defaulting to the same knob if recent evidence says otherwise.\n"
            current_focus += "Recent group+knob evidence: {}\n\n".format(json.dumps(empirical_knob_summary[:6], ensure_ascii=False))

        saturated_groups = _detect_saturated_groups(learning_history, sr_enabled=sr_enabled, max_entries=8)
        if saturated_groups:
            current_focus += "[Local desensitization / stagnation detection] The following parameter groups have shown clear no-op behavior or diminishing returns in recent single-group experiments. Down-weight them aggressively in the next round and avoid spending another iteration on the same direction unless you have stronger new evidence: {}\n".format(
                json.dumps(saturated_groups, ensure_ascii=False)
            )
            current_focus += "If a direction change is needed this round, switch first to a group that is not yet desensitized and is more directly tied to the dominant gap. Prefer unexplored or better-ranked levers over another low-yield repetition.\n\n"



        only_gain_short = len(undersatisfied) == 1 and undersatisfied[0][0] == "Gain"
        gain_gap_val = float(undersatisfied[0][1]) if only_gain_short else None
        gbw_gap_val = _safe_float(last_gap.get("GBW"), None)
        pm_gap_val = _safe_float(last_gap.get("PM"), None)
        if only_gain_short and gain_gap_val is not None and gbw_gap_val is not None and pm_gap_val is not None:
            if gbw_gap_val >= 20.0 and pm_gap_val >= 5.0:
                current_focus += "[Late-stage decision rule] Once GBW is already safe and only Gain remains short, do not spend another round on the input pair unless recent single-group evidence shows it is still the strongest Gain lever. Otherwise switch groups.\n"
                current_focus += "[Gain main-lever switch] Only Gain is still unsatisfied while GBW and PM retain healthy margin. Stop treating the early-stage GBW lever as the default late-stage Gain lever. Re-rank levers for Gain specifically: compare load/cascode-related groups against the input pair by gain benefit per unit side effect, and choose the strongest Gain lever rather than the most familiar one.\n"
                if "input" in saturated_groups or "tail" in saturated_groups:
                    current_focus += "Recent input-pair or tail-current-related groups already show no-op behavior or diminishing returns. Unless you can justify a materially different physical mechanism, do not make them the first choice this round.\n"
                current_focus += "If recent input-pair changes mainly improved GBW with limited Gain benefit, or consistently reduced PM, explicitly down-weight the input pair. In that case, spend the next round on a lever tied more to output resistance, load allocation, or cascode allocation rather than pushing the input pair again.\n\n"
        # If the previous round changed multiple groups, warn that result_delta is not uniquely attributable; prefer single-group evidence.
        last_param_change = last_entry.get("param_change") or {}
        groups = _groups_changed(last_param_change)
        if len(groups) >= 2:
            current_focus += "[Attribution hint] The previous round changed multiple parameter groups ({}), so its result_delta cannot be uniquely attributed to one knob. Use rounds with single-group changes for causal judgment.\n\n".format(", ".join(sorted(groups)))

        # If the previous round collapsed or broadly degraded the design, re-anchor before that point and change direction.
        collapse_by_history = False
        if len(history) >= 2:
            prev_gap = history[-2].get("gap") or {}
            try:
                # Rule 1: any gap worsening by more than 30 counts as collapse-level degradation.
                for k in (("Gain", "GBW", "PM", "SR") if sr_enabled else ("Gain", "GBW", "PM")):
                    if k in last_gap and k in prev_gap:
                        cur = float(last_gap.get(k) or 0)
                        prev = float(prev_gap.get(k) or 0)
                        if cur < prev - 30.0:
                            collapse_by_history = True
                            break
                if not collapse_by_history and "IDC" in last_gap and "IDC" in prev_gap:
                    cur_idc = float(last_gap.get("IDC") or 0)
                    prev_idc = float(prev_gap.get("IDC") or 0)
                    if cur_idc > prev_idc + 30.0:
                        collapse_by_history = True
                # Rule 2: simultaneous worsening of Gain/GBW/PM counts as broad degradation and triggers damped fallback.
                if not collapse_by_history:
                    worse_count = 0
                    for k in ("Gain", "GBW", "PM"):
                        if k in last_gap and k in prev_gap:
                            cur = float(last_gap.get(k) or 0)
                            prev = float(prev_gap.get(k) or 0)
                            if cur < prev:
                                worse_count += 1
                    if worse_count >= 3:
                        collapse_by_history = True
            except (TypeError, ValueError):
                collapse_by_history = collapse_by_history

        cfg = topology_config or {}
        # Use the global width cap to detect obvious parameter collapse.
        w_collapse = None
        # Learn historical collapse/degradation boundaries and inject them each round.
        merged_lessons = {}
        if len(history) >= 2:
            merged_lessons, _ = _collect_collapse_lessons(history, device_names, w_collapse, sr_enabled=sr_enabled)
        if len(history) >= 2 and (_is_collapse(last_entry, w_max_um=w_collapse) or collapse_by_history):
            # Fallback baseline: prefer the historical best round; otherwise use the round before collapse.
            best_entry_for_collapse = get_best_entry(history)
            baseline_entry = best_entry_for_collapse if best_entry_for_collapse is not None else history[-2]
            baseline_params = baseline_entry.get("params") or {}
            # Keep only (L, gm_id) so the model can use this directly as the baseline.
            baseline_summary = {d: {"L": p.get("L"), "gm_id": p.get("gm_id")}
                               for d, p in baseline_params.items() if isinstance(p, dict)}
            collapse_focus = "[Collapse/degradation fallback] The previous round caused a simulation collapse (Gain/GBW/PM all zero, width-limit violation, or some gap worsening by more than 30) or simultaneous degradation of Gain/GBW/PM.\n"
            collapse_focus += "This round, use the historical best round as the baseline and output a new (L, gm_id) proposal by making one fresh adjustment in a different direction from that baseline.\n"
            collapse_focus += "Do not repeat the adjustments that caused recent collapse. For example, if increasing load-device (XM3/XM4) L or pushing a device to a constraint boundary caused width explosion, do not continue in that direction this round; switch devices or reverse direction.\n"
            collapse_focus += "Historical best round used as this-round baseline: {}\n".format(
                json.dumps(baseline_summary, ensure_ascii=False, indent=2))
            if last_entry.get("param_change"):
                collapse_focus += "Devices and directions changed in the previous round: {}\n".format(
                    json.dumps(last_entry["param_change"], ensure_ascii=False, indent=2))
            current_focus = collapse_focus + "\n" + current_focus

        # Every third round (3, 6, 9, ...) inject a best-vs-current review block to trigger direction reassessment.
        next_iter = len(learning_history)
        if next_iter >= 2 and (next_iter + 1) % 3 == 0:
            best_entry = get_best_entry(learning_history)
            if best_entry is not None:
                best_iter = best_entry.get("iter", -1)
                best_res = best_entry.get("results") or {}
                best_gap = best_entry.get("gap") or {}
                best_params = best_entry.get("params") or {}
                cur = last_entry
                cur_res = cur.get("results") or {}
                cur_gap = cur.get("gap") or {}
                best_S = compute_S(best_gap)
                cur_S = compute_S(cur_gap)
                if sr_enabled:
                    block = (
                        "[Every-3-Iter Review] This is iteration {}. Compare the historical best point with the current point.\n"
                        "Best (iter={}): Gain={:.2f} dB, GBW={:.2f} MHz, PM={:.2f} deg, SR={:.2f}, IDC={:.2f} uA; S={:.4f}; specs_met={}; Q={:.6f}.\n"
                        "Current (last iter={}): Gain={:.2f} dB, GBW={:.2f} MHz, PM={:.2f} deg, SR={:.2f}, IDC={:.2f} uA; S={:.4f}; specs_met={}; Q={:.6f}.\n"
                        "Explain whether the current point is approaching or moving away from the best point, which metrics/devices differ most, and what direction should be tried next.\n"
                    ).format(
                        next_iter + 1,
                        best_iter,
                        best_res.get("Gain", 0), best_res.get("GBW", 0), best_res.get("PM", 0),
                        best_res.get("SR", 0), best_res.get("i(vmeas)", 0),
                        best_S, best_entry.get("specs_met", False), float(best_entry.get("q") or 0),
                        cur.get("iter", -1),
                        cur_res.get("Gain", 0), cur_res.get("GBW", 0), cur_res.get("PM", 0),
                        cur_res.get("SR", 0), cur_res.get("i(vmeas)", 0),
                        cur_S, cur.get("specs_met", False), float(cur.get("q") or 0),
                    )
                else:
                    block = (
                        "[Every-3-Iter Review] This is iteration {}. Compare the historical best point with the current point.\n"
                        "Best (iter={}): Gain={:.2f} dB, GBW={:.2f} MHz, PM={:.2f} deg, IDC={:.2f} uA; S={:.4f}; specs_met={}; Q={:.6f}.\n"
                        "Current (last iter={}): Gain={:.2f} dB, GBW={:.2f} MHz, PM={:.2f} deg, IDC={:.2f} uA; S={:.4f}; specs_met={}; Q={:.6f}.\n"
                        "Explain whether the current point is approaching or moving away from the best point, which metrics/devices differ most, and what direction should be tried next.\n"
                    ).format(
                        next_iter + 1,
                        best_iter,
                        best_res.get("Gain", 0), best_res.get("GBW", 0), best_res.get("PM", 0),
                        best_res.get("i(vmeas)", 0),
                        best_S, best_entry.get("specs_met", False), float(best_entry.get("q") or 0),
                        cur.get("iter", -1),
                        cur_res.get("Gain", 0), cur_res.get("GBW", 0), cur_res.get("PM", 0),
                        cur_res.get("i(vmeas)", 0),
                        cur_S, cur.get("specs_met", False), float(cur.get("q") or 0),
                    )
                current_focus = block + "\n" + current_focus

        # Historical lessons: inject previously learned forbidden directions to avoid repeated collapse.
        if merged_lessons:
            lesson_lines = []
            for (dev, param), bounds in merged_lessons.items():
                if bounds.get("lower") is not None:
                    lesson_lines.append("Do not allow {} {} < {} (previously caused collapse/degradation)".format(dev, param, bounds["lower"]))
                if bounds.get("upper") is not None:
                    lesson_lines.append("Do not allow {} {} > {} (previously caused collapse/degradation)".format(dev, param, bounds["upper"]))
            if lesson_lines:
                lessons_block = "[Historical lessons] The following changes previously caused simulation collapse or severe degradation. Do not repeat them or cross the learned boundary this round:\n" + "\n".join("  - " + s for s in lesson_lines) + "\n\n"
                current_focus = lessons_block + current_focus

        human3 = read_human_prompt(
            "human3.txt",
            roles_json=json.dumps(roles, indent=2, ensure_ascii=False),
            specs_json=json.dumps(specs_dict, indent=2, ensure_ascii=False),
            constraints_json=json.dumps(constraints, indent=2),
            history_json=json.dumps(history, indent=2, ensure_ascii=False),
            current_focus=current_focus,
            itail=itail,
            idc_max=idc_max,
        )
        messages_reason = [sys3, human3]
        if self.client is None:
            # If no API is available, generate the default action from device_names and constraint midpoints.
            dev_c = (constraints.get("devices") or constraints) if isinstance(constraints.get("devices"), dict) else {}
            out = {"think": "(No API available; using constraint midpoints)"}
            for d in device_names:
                r = dev_c.get(d) if isinstance(dev_c, dict) else {}
                if isinstance(r, dict) and (r.get("L_min") is not None or r.get("L_max") is not None):
                    L = (float(r.get("L_min", 0.3)) + float(r.get("L_max", 0.8))) / 2
                    g = (float(r.get("gm_id_min", 8)) + float(r.get("gm_id_max", 18))) / 2
                    out[d] = {"L": round(L, 3), "gm_id": round(g, 2)}
                else:
                    out[d] = {"L": 0.4, "gm_id": 12}
            return out

        # Stage 1: expert reasoning in structured JSON.
        msg_reason = self._completion(messages_reason, response_format={"type": "json_object"})
        reasoning_text = (msg_reason.content or "").strip()
        try:
            stage1_json = json.loads(reasoning_text)
        except json.JSONDecodeError:
            stage1_json = {}
        # The reasoning log keeps the full structured reasoning, including the sensitivity matrix.
        think_for_log = json.dumps(stage1_json, ensure_ascii=False, indent=2)

        # Stage 2: extract (L, gm_id) from incremental_calculation and clip to constraints.
        sys3_format = read_sys_prompt("sys3_format.txt")
        constraints_dev = constraints.get("devices") if isinstance(constraints.get("devices"), dict) else constraints
        format_input = {
            "stage1_reasoning_json": stage1_json,
            "device_list": device_names,
            "constraints": constraints_dev if isinstance(constraints_dev, dict) else constraints,
        }
        msg_format = self._completion(
            [sys3_format, {"role": "user", "content": json.dumps(format_input, ensure_ascii=False, indent=2)}],
            response_format={"type": "json_object"},
        )
        format_text = (msg_format.content or "").strip()
        try:
            sizing_dict = json.loads(format_text or "{}")
        except json.JSONDecodeError:
            sizing_dict = {}

        # If stage 2 does not return a full device table, fall back to stage-1 incremental_calculation.
        inc = (stage1_json.get("incremental_calculation") or {}) if isinstance(stage1_json, dict) else {}
        inc_lower = {str(k).lower(): v for k, v in inc.items()} if isinstance(inc, dict) else {}
        # Build role -> [devices] so role-keyed LLM outputs can be expanded back to per-device updates.
        role_to_devices = {}
        if isinstance(roles, dict):
            for dev, role in roles.items():
                if dev in device_names and role:
                    role_to_devices.setdefault(role, []).append(dev)
        elif isinstance(roles, (list, tuple)):
            for item in roles:
                if isinstance(item, (list, tuple)) and len(item) >= 2:
                    dev, role = item[0], item[1]
                    if dev in device_names and role:
                        role_to_devices.setdefault(role, []).append(dev)
        devices_filled_from_inc = set()
        for d in device_names:
            if d in sizing_dict and isinstance(sizing_dict.get(d), dict):
                continue
            d_low = str(d).lower()
            L_val, g_val = None, None
            if d_low in inc_lower and isinstance(inc_lower[d_low], dict):
                sub = inc_lower[d_low]
                L_val = sub.get("L") or sub.get("L_new")
                g_val = sub.get("gm_id") or sub.get("gm_id_new")
            if L_val is None:
                L_val = inc.get("{}_L".format(d))
            if g_val is None:
                g_val = inc.get("{}_gm_id".format(d))
            if L_val is not None and g_val is not None:
                try:
                    sizing_dict[d] = {"L": float(L_val), "gm_id": float(g_val)}
                    devices_filled_from_inc.add(d)
                except (TypeError, ValueError):
                    pass

        # For sleeve-like topologies, the LLM often emits target_group + L_new + gm_id_new for one shared group move.
        tg = inc.get("target_group") if isinstance(inc.get("target_group"), list) else []
        # Support target_group as a string role name together with applied_to device names.
        applied_to = inc.get("applied_to") if isinstance(inc.get("applied_to"), list) else []
        if not tg and applied_to:
            _dev_lower = {str(d).lower(): d for d in device_names}
            for d in applied_to:
                key = _dev_lower.get(str(d).strip().lower()) or (d if d in device_names else None)
                if key:
                    tg.append(key)
        grid = inc.get("grid_compliance") if isinstance(inc.get("grid_compliance"), dict) else {}
        L_tg = inc.get("L_new") or inc.get("L_new_trunc") or grid.get("L_truncated") or inc.get("L")
        g_tg = inc.get("gm_id_new") or inc.get("gm_id_new_trunc") or grid.get("gm_id_truncated") or inc.get("gm_id")
        if g_tg is None:
            g_tg = inc.get("new_gm_id")
        if L_tg is None:
            L_tg = inc.get("new_L")
        if tg and L_tg is not None and g_tg is not None:
            try:
                L_f, g_f = float(L_tg), float(g_tg)
                dev_lower = {str(d).lower(): d for d in device_names}
                for dev in tg:
                    key = dev_lower.get(str(dev).strip().lower()) or (dev if dev in device_names else None)
                    if key:
                        sizing_dict[key] = {"L": L_f, "gm_id": g_f}
            except (TypeError, ValueError):
                pass

        # Merge params_updated from incremental_calculation; some responses misspell it as params_update.
        dev_lower = {str(d).lower(): d for d in device_names}
        params_updated = inc.get("params_updated") or inc.get("params_update")
        if not isinstance(params_updated, dict):
            params_updated = {}
        for k, v in params_updated.items():
            if not isinstance(v, dict):
                continue
            key = dev_lower.get(str(k).strip().lower()) or (k if k in device_names else None)
            if key is None:
                continue
            L_val = v.get("L") or v.get("L_new")
            g_val = v.get("gm_id") or v.get("gm_id_new")
            if L_val is not None and g_val is not None:
                try:
                    sizing_dict[key] = {"L": float(L_val), "gm_id": float(g_val)}
                except (TypeError, ValueError):
                    pass
        # Merge device edits from secondary_update / secondary_adjustment as well.
        for sec_key in ("secondary_update", "secondary_adjustment"):
            sec = inc.get(sec_key)
            if not isinstance(sec, dict):
                continue
            sec_pu = sec.get("params_updated") or sec.get("params_update")
            if not isinstance(sec_pu, dict):
                continue
            for k, v in sec_pu.items():
                if not isinstance(v, dict):
                    continue
                key = dev_lower.get(str(k).strip().lower()) or (k if k in device_names else None)
                if key is None:
                    continue
                L_val = v.get("L") or v.get("L_new")
                g_val = v.get("gm_id") or v.get("gm_id_new")
                if L_val is not None and g_val is not None:
                    try:
                        sizing_dict[key] = {"L": float(L_val), "gm_id": float(g_val)}
                        devices_filled_from_inc.add(key)
                    except (TypeError, ValueError):
                        pass

        # Also support role-name keys in incremental_calculation and expand them via role_to_devices.
        _meta = {"target_group", "applied_to", "params_updated", "params_update", "secondary_update", "secondary_adjustment",
                 "L_new", "gm_id_new", "new_L", "new_gm_id",
                 "L_new_trunc", "gm_id_new_trunc", "grid_compliance", "justification", "reasoning_summary"}
        for k, v in inc.items():
            if k in _meta or not isinstance(v, dict):
                continue
            if dev_lower.get(str(k).strip().lower()) or (k in device_names):
                continue
            L_val = v.get("L") or v.get("L_new")
            g_val = v.get("gm_id") or v.get("gm_id_new")
            if L_val is None or g_val is None:
                continue
            try:
                L_f, g_f = float(L_val), float(g_val)
            except (TypeError, ValueError):
                continue
            devices = role_to_devices.get(k) or role_to_devices.get(str(k).strip())
            if not devices:
                continue
            for dev in devices:
                if dev in device_names:
                    sizing_dict[dev] = {"L": L_f, "gm_id": g_f}
                    devices_filled_from_inc.add(dev)

        # Only devices explicitly referenced by incremental_calculation should take new values from sizing_dict.
        explicit_set = {d for d in device_names if str(d).lower() in inc_lower} | devices_filled_from_inc
        for k in params_updated:
            key = dev_lower.get(str(k).strip().lower()) or (k if k in device_names else None)
            if key:
                explicit_set.add(key)
        if tg:
            dev_lower = {str(d).lower(): d for d in device_names}
            for dev in tg:
                key = dev_lower.get(str(dev).strip().lower()) or (dev if dev in device_names else None)
                if key:
                    explicit_set.add(key)
        base_entry = last_entry
        if len(history) >= 2 and (_is_collapse(last_entry, w_max_um=w_collapse) or collapse_by_history):
            base_entry = history[-2]
        base_params = base_entry.get("params") or {}
        sizing_lower = {str(k).lower(): k for k in sizing_dict.keys()}
        out = {"think": think_for_log}
        for d in device_names:
            key = d if d in sizing_dict else sizing_lower.get(str(d).lower())
            from_sizing = key and isinstance(sizing_dict.get(key), dict)
            if d in explicit_set and from_sizing:
                out[d] = {k: sizing_dict[key][k] for k in ("L", "gm_id") if k in sizing_dict[key]}
            elif d not in explicit_set:
                prev = base_params.get(d) or base_params.get(str(d).upper()) or base_params.get(str(d).lower())
                if isinstance(prev, dict) and (prev.get("L") is not None or prev.get("gm_id") is not None):
                    out[d] = {"L": float(prev.get("L", 0.5)), "gm_id": float(prev.get("gm_id", 10))}
            if d not in out:
                if from_sizing:
                    out[d] = {k: sizing_dict[key][k] for k in ("L", "gm_id") if k in sizing_dict[key]}
                else:
                    prev = base_params.get(d) or base_params.get(str(d).upper()) or base_params.get(str(d).lower())
                    if isinstance(prev, dict):
                        out[d] = {"L": float(prev.get("L", 0.5)), "gm_id": float(prev.get("gm_id", 10))}
        # Historical lessons are prompt-side guidance only; do not hard-clip nearby values that may still be safe.

        # Allow lowering input-pair gm_id only when the previous-round GBW margin is at least 15 MHz.
        GBW_MARGIN_MHZ_FOR_INPUT_GMID_LOWER = 15.0  # allow lowering input_pair gm_id only when gap_GBW >= 15 MHz
        roles = (topology or {}).get("device_roles") or (topology or {}).get("roles") or {}
        input_pair = [d for d in device_names if (roles.get(d) or "").strip() == "input_pair"]
        if not input_pair and "XM1" in device_names and "XM2" in device_names:
            input_pair = ["XM1", "XM2"]
        last_params = last_entry.get("params") or {}
        last_gap = last_entry.get("gap") or {}
        try:
            gbw_gap_mhz = float(last_gap.get("GBW") if last_gap.get("GBW") is not None else -1)
        except (TypeError, ValueError):
            gbw_gap_mhz = -1
        for d in input_pair:
            prev = last_params.get(d) or last_params.get(str(d).upper()) or last_params.get(str(d).lower())
            if not isinstance(prev, dict) or prev.get("gm_id") is None or d not in out or not isinstance(out.get(d), dict):
                continue
            new_g = out[d].get("gm_id")
            if new_g is None:
                continue
            prev_g = float(prev["gm_id"])
            if float(new_g) < prev_g and gbw_gap_mhz < GBW_MARGIN_MHZ_FOR_INPUT_GMID_LOWER:
                out[d] = {"L": float(prev.get("L", 0.325)), "gm_id": prev_g}
                print(f"  [Agent3 rollback] GBW margin below {GBW_MARGIN_MHZ_FOR_INPUT_GMID_LOWER} MHz (current gap_GBW={gbw_gap_mhz}); keep input-pair device {d} at gm_id={prev_g} and ignore proposed gm_id={new_g}")
        # Near-target hard rule: if only Gain is slightly short and the previous single-group micro-adjustment helped Gain,
        # continue one more step along that effective group instead of switching groups without evidence.
        only_gain_short_now = (
            len(undersatisfied) == 1 and undersatisfied[0][0] == "Gain"
            and abs(float(undersatisfied[0][1])) <= 0.5
        )
        last_good_single = _last_single_group_improving_step(history)
        if only_gain_short_now and last_good_single:
            current_pm_gap = _safe_float(last_gap.get("PM"), None)
            current_gbw_gap = _safe_float(last_gap.get("GBW"), None)
            if (
                current_pm_gap is not None and current_pm_gap >= 4.5
                and current_gbw_gap is not None and current_gbw_gap >= 15.0
                and last_good_single.get("gain_delta", 0.0) >= 0.05
                and last_good_single.get("pm_delta", 0.0) > -0.8
            ):
                proposed_groups = _changed_groups(out, base_params, device_names, roles)
                if proposed_groups and set(proposed_groups.keys()) != {last_good_single["group"]}:
                    step_info = last_good_single.get("step") or {}
                    for dev in last_good_single.get("devices", []):
                        prev = _lookup_prev_param(base_params, dev)
                        if not isinstance(prev, dict):
                            continue
                        prev_L = _safe_float(prev.get("L"), None)
                        prev_g = _safe_float(prev.get("gm_id"), None)
                        dev_step = step_info.get(dev) or {}
                        next_L = prev_L if prev_L is not None else 0.5
                        next_g = prev_g if prev_g is not None else 10.0
                        if prev_L is not None and dev_step.get("L") is not None:
                            next_L = prev_L + float(dev_step.get("L"))
                        if prev_g is not None and dev_step.get("gm_id") is not None:
                            next_g = prev_g + float(dev_step.get("gm_id"))
                        out[dev] = {"L": next_L, "gm_id": next_g}
                    for group_name, devices in proposed_groups.items():
                        if group_name == last_good_single["group"]:
                            continue
                        for dev in devices:
                            prev = _lookup_prev_param(base_params, dev)
                            if isinstance(prev, dict):
                                out[dev] = {
                                    "L": float(prev.get("L", 0.5)),
                                    "gm_id": float(prev.get("gm_id", 10.0)),
                                }
        dual_deficit_now = (
            last_gap.get("Gain") is not None and float(last_gap.get("Gain")) < 0.0
            and last_gap.get("GBW") is not None and float(last_gap.get("GBW")) < 0.0
            and (last_gap.get("PM") is None or float(last_gap.get("PM")) >= 5.0)
            and (last_gap.get("IDC") is None or float(last_gap.get("IDC")) <= 0.0)
        )
        if dual_deficit_now:
            proposed_groups = _changed_groups(out, base_params, device_names, roles)
            gm_first_groups = {"input", "tail"}
            last_single = _last_single_group_improving_step(history)
            gbw_deficit_now = abs(min(float(last_gap.get("GBW") or 0.0), 0.0))
            gain_deficit_now = abs(min(float(last_gap.get("Gain") or 0.0), 0.0))
            preferred_group = None
            if any(g in gm_first_groups for g in proposed_groups):
                preferred_group = "input" if "input" in proposed_groups else "tail"
            else:
                preferred_group = "input"
                input_devs = [d for d in device_names if _DEVICE_GROUP.get(str(d).upper()) == "input"]
                if input_devs:
                    gm_margins = []
                    for dev in input_devs:
                        prev = _lookup_prev_param(base_params, dev)
                        cfd = _constraint_for_device(constraints_dev if isinstance(constraints_dev, dict) else {}, dev)
                        prev_g = _safe_float((prev or {}).get("gm_id"), None)
                        g_max = _safe_float((cfd or {}).get("gm_id_max"), None)
                        if prev_g is not None and g_max is not None:
                            gm_margins.append(g_max - prev_g)
                    if gm_margins and min(gm_margins) <= 0.35:
                        preferred_group = "tail"
                if last_single and last_single.get("group") == "input" and last_single.get("gain_delta", 0.0) <= 0.0 and last_single.get("gbw_delta", 0.0) <= 0.0:
                    preferred_group = "tail"
                if last_single and last_single.get("group") == "tail" and last_single.get("gain_delta", 0.0) <= 0.0 and last_single.get("gbw_delta", 0.0) <= 0.0:
                    preferred_group = "input"

            if preferred_group in gm_first_groups:
                for dev in device_names:
                    prev = _lookup_prev_param(base_params, dev)
                    if not isinstance(prev, dict):
                        continue
                    group_name = _DEVICE_GROUP.get(str(dev).upper())
                    if group_name != preferred_group:
                        out[dev] = {
                            "L": float(prev.get("L", 0.5)),
                            "gm_id": float(prev.get("gm_id", 10.0)),
                        }
                        continue
                    prev_L = _safe_float(prev.get("L"), 0.5)
                    prev_g = _safe_float(prev.get("gm_id"), 10.0)
                    role = _lookup_role(roles, dev)
                    _max_dL, max_dg = _step_limits(dev, role, cfg, micro_tuning_phase, specs_met)
                    max_dg_f = float(max_dg) if max_dg is not None else 0.5
                    if preferred_group == "input":
                        if gbw_deficit_now >= 10.0 and gain_deficit_now >= 1.5:
                            step_g = min(2.0, max_dg_f)
                        elif gbw_deficit_now >= 5.0:
                            step_g = min(1.0, max_dg_f)
                        else:
                            step_g = min(0.5, max_dg_f)
                    else:
                        if gbw_deficit_now >= 10.0 and gain_deficit_now >= 1.5:
                            step_g = min(1.0, max_dg_f)
                        else:
                            step_g = min(0.5, max_dg_f)
                    cfd = _constraint_for_device(constraints_dev if isinstance(constraints_dev, dict) else {}, dev)
                    g_max = _safe_float((cfd or {}).get("gm_id_max"), None)
                    next_g = prev_g + step_g
                    if g_max is not None:
                        next_g = min(next_g, g_max)
                    out[dev] = {"L": prev_L, "gm_id": next_g}
        out = _postprocess_candidate(
            out,
            base_params=base_params,
            constraints=constraints_dev if isinstance(constraints_dev, dict) else {},
            device_names=device_names,
            roles=roles,
            topology_config=cfg,
            micro_tuning_phase=micro_tuning_phase,
            specs_met=specs_met,
        )
        return out

if __name__ == "__main__":
    a = SizingAgent()
    constraints = {"devices": {"M_tail": {"L_min": 0.2, "L_max": 0.6, "gm_id_min": 8, "gm_id_max": 18}}}
    history = [{"params": {}, "results": {"Gain": 55, "GBW": 40}, "gap": {"Gain": -5, "GBW": -10}}]
    out = a.invoke(constraints, history, ["M_tail", "M_in_p"])
    print(json.dumps(out, indent=2))



































