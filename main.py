import os
import sys
import json
from datetime import datetime

_current_dir = os.path.dirname(os.path.abspath(__file__))
_project_root = os.path.dirname(_current_dir)

if _current_dir not in sys.path:
    sys.path.insert(0, _current_dir)
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

import state as _state

from data import (
    mosfet_dict, voltage_source_dict, 
    sl_mosfet_dict, sl_voltage_source_dict
)
from topology_config import get_topology_config, normalize_role_views

from agents.agent0 import CircuitAgent
from agents.agent1 import SpecAgent
from agents.agent2 import ConstraintAgent
from agents.agent3 import SizingAgent
from agents.calc_params import compute_design_params
from agents.utils import *

RESULTS_DIR = os.path.join(_current_dir, "results")
VDD, VSS, VCM = 1.8, 0.0, 0.9

class _Tee:
    def __init__(self, stream, file_handle):
        self._stream, self._file = stream, file_handle
    def write(self, data):
        self._stream.write(data)
        if self._file and not self._file.closed:
            self._file.write(data); self._file.flush()
    def flush(self):
        self._stream.flush()

def _safe_float(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return None

def _compute_param_change(prev_params, curr_params):
    if not isinstance(prev_params, dict) or not isinstance(curr_params, dict):
        return {}
    changed = {}
    for dev, curr in curr_params.items():
        if not isinstance(curr, dict):
            continue
        prev = prev_params.get(dev) or prev_params.get(str(dev).upper()) or prev_params.get(str(dev).lower()) or {}
        if not isinstance(prev, dict):
            prev = {}
        dev_change = {}
        for key in ("L", "gm_id", "W", "ids", "idW"):
            cur_v = _safe_float(curr.get(key))
            prev_v = _safe_float(prev.get(key))
            if cur_v is None or prev_v is None:
                continue
            if abs(cur_v - prev_v) > 1e-12:
                dev_change[key] = {"before": prev_v, "after": cur_v, "delta": cur_v - prev_v}
        if dev_change:
            changed[dev] = dev_change
    return changed

def _compute_metric_delta(prev_map, curr_map, keys):
    if not isinstance(prev_map, dict) or not isinstance(curr_map, dict):
        return {}
    delta = {}
    for key in keys:
        prev_v = _safe_float(prev_map.get(key))
        cur_v = _safe_float(curr_map.get(key))
        if prev_v is None or cur_v is None:
            continue
        delta[key] = cur_v - prev_v
    return delta

def _unsatisfied_main_metrics(gap: dict, sr_enabled: bool):
    if not isinstance(gap, dict):
        return []
    metrics = ["Gain", "GBW", "PM"] + (["SR"] if sr_enabled else [])
    out = []
    for key in metrics:
        value = _safe_float(gap.get(key))
        if value is not None and value < 0:
            out.append(key)
    return out

def _detect_rejected_step(prev_gap: dict, curr_gap: dict, sr_enabled: bool):
    """
    # Q-related runtime bookkeeping.
    # Q-related runtime bookkeeping.
    """
    if not isinstance(prev_gap, dict) or not isinstance(curr_gap, dict):
        return False, ""

    prev_unsat = _unsatisfied_main_metrics(prev_gap, sr_enabled=sr_enabled)
    if len(prev_unsat) != 1:
        return False, ""

    target = prev_unsat[0]
    prev_target = _safe_float(prev_gap.get(target))
    curr_target = _safe_float(curr_gap.get(target))
    if prev_target is None or curr_target is None:
        return False, ""

    other_metrics = [m for m in (["Gain", "GBW", "PM"] + (["SR"] if sr_enabled else [])) if m != target]
    if not all((_safe_float(prev_gap.get(m)) or 0.0) >= 0.0 for m in other_metrics):
        return False, ""
    if not all((_safe_float(curr_gap.get(m)) or 0.0) >= 0.0 for m in other_metrics):
        return False, ""

    if curr_target < prev_target - 0.2:
        return True, f"single_unsat_{target}_regressed"
    return False, ""

def _latest_effective_history_entry(history):
    if not isinstance(history, list) or not history:
        return None
    for entry in reversed(history):
        if not entry.get("rejected_step"):
            return entry
    return history[-1]

def _sizing_from_params(params: dict):
    if not isinstance(params, dict):
        return {}
    out = {}
    for dev, p in params.items():
        if isinstance(p, dict) and p.get("L") is not None and p.get("gm_id") is not None:
            out[dev] = {"L": float(p.get("L")), "gm_id": float(p.get("gm_id"))}
    return out

def run(user_input, netlist_prompt: str = "sys0_sleeve.txt", iter_max: int = 15):
    _state.specs = {}; _state.constraints = {}; _state.history = []
    _state.best_q = -1.0; _state.best_params = {}; _state.best_results = {}; _state.best_iter = -1
    
    os.makedirs(RESULTS_DIR, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path = os.path.join(RESULTS_DIR, f"run_{ts}.txt")
    
    _orig_stdout = sys.stdout
    try:
        with open(log_path, "w", encoding="utf-8") as f:
            sys.stdout = _Tee(_orig_stdout, f)
            print(f"GRASP run started at {datetime.now().isoformat()}")
            return _run_impl(user_input, netlist_prompt, iter_max)
    finally:
        sys.stdout = _orig_stdout

def _run_impl(user_input, netlist_prompt: str, iter_max: int):
    topology_config = get_topology_config(netlist_prompt)
    _state.topology_config = topology_config
    _state.SIM_DIR = os.path.join(_current_dir, topology_config.get("sim_subdir", "sim"))
    _state.LOOKUP_DIR = os.path.join(_current_dir, "lookup_tables")

    agent0 = CircuitAgent()
    topology = agent0.invoke(netlist_prompt)
    content = read_sys_prompt(netlist_prompt).get("content", "")
    normalized_roles = normalize_role_views(
        netlist_prompt,
        topology.get("devices") or [],
        topology.get("physical_role") or topology.get("physical_roles") or topology.get("device_roles") or {},
    )
    topology.update(normalized_roles)
    pr = topology.get("physical_role") or topology.get("physical_roles") or {}
    if not pr or all(v == "unknown" for v in pr.values()):
        if topology_config.get("fallback_physical_roles") or topology_config.get("fallback_sizing_buckets"):
            print("  Agent0 applied fallback role normalization")

    
    mosfet_dict.clear(); voltage_source_dict.clear(); sl_mosfet_dict.clear(); sl_voltage_source_dict.clear()
    parse_netlist(mosfet_dict, voltage_source_dict, content)

    if "sleeve" in netlist_prompt.lower():
        try:
            content_sl = read_sys_prompt("sys0_1_sl.txt").get("content", "")
            if content_sl.strip(): parse_netlist_sl(sl_mosfet_dict, sl_voltage_source_dict, content_sl)
        except: pass

    agent1 = SpecAgent()
    specs = agent1.invoke(user_input, netlist_content=content)
    if topology.get("physical_roles"):
        specs["physical_role"] = dict(topology["physical_role"]); specs["physical_roles"] = dict(topology["physical_role"])
        specs["device_roles"] = dict(topology["physical_role"])
    if topology.get("sizing_bucket"):
        specs["sizing_bucket"] = dict(topology["sizing_bucket"])
    if isinstance(user_input, dict):
        for k in ("CL", "SR_min", "GBW_min", "PM_min", "I_ref", "Gain_min", "IDC_max"):
            if k in user_input and user_input[k] is not None:
                specs[k] = user_input[k]
        if "CL" not in user_input:
            specs["CL"] = 2.0
        if "SR_min" not in user_input or user_input.get("SR_min") is None:
            specs.pop("SR_min", None)
    sr_enabled = sr_spec_enabled(specs)
    _state.specs = specs
    _state.topology_config["sr_enabled"] = sr_enabled

    topology_type = topology_config.get("bias_type", "sleeve_ota5")
    design_params = compute_design_params(specs, topology_type=topology_type)

    _state.I_ref = float(design_params.get("I_ref", 100.0))
    _state.scale1 = float(design_params.get("scale1", 1.0))
    _state.Itail = float(design_params.get("Itail", _state.scale1 * _state.I_ref))
    _state.scale2_min = design_params.get("scale2_min")
    _state.scale2 = design_params.get("scale2", 0.0)
    _state.scale3 = design_params.get("scale3", 0.0)

    _state.topology_config["physical_role"] = _state.specs.get("physical_role") or _state.specs.get("physical_roles") or _state.specs.get("device_roles") or {}
    _state.topology_config["physical_roles"] = _state.topology_config["physical_role"]
    _state.topology_config["device_roles"] = _state.topology_config["physical_role"]
    _state.topology_config["sizing_bucket"] = _state.specs.get("sizing_bucket") or {}
    _state.topology_config["scale1"] = _state.scale1
    _state.topology_config["scale2"] = _state.scale2
    _state.topology_config["scale3"] = _state.scale3
    _state.topology_config["I_ref"] = _state.I_ref

    sim_files = topology_config.get("sim_files_pdk" if os.environ.get("SCENE1_USE_PDK", "1")=="1" else "sim_files_compact")
    if not sr_enabled:
        sim_files = [f for f in (sim_files or []) if "_SR" not in f.upper()]
        print("  SR target disabled: skip SR optimization and SR transient benches")

    def simulate_fn(sizing):
        cfg = {**_state.topology_config, "device_names": list(mosfet_dict.keys()), 
               "scale1": _state.scale1, "I_ref": _state.I_ref}
        return run_sizing_and_get_op(mosfet_dict, voltage_source_dict, sizing, _state.Itail, _state.LOOKUP_DIR, _state.SIM_DIR, sim_files, VDD, VSS, VCM, topology_config=cfg)

    agent2 = ConstraintAgent()
    constraints_res = agent2.invoke(specs, topology, simulate_fn=simulate_fn, topology_config=_state.topology_config)
    _state.constraints = {"devices": constraints_res.get("devices", {})}
    
    current_sizing = constraints_res.get("_initial_sizing")
    device_names = list(mosfet_dict.keys())

    for k in range(iter_max):
        print(f"\n--- Iteration {k + 1}/{iter_max} ---")
        
        if k > 0:
            agent3 = SizingAgent()
            raw = agent3.invoke(_state.constraints["devices"], _state.history, device_names=device_names, 
                                topology=topology, specs=_state.specs, itail=_state.Itail,
                                topology_config=_state.topology_config)
            if "think" in raw: print("  Reasoning trace:\n", raw.pop("think"))
            device_canonical = {str(d).lower(): d for d in device_names}
            current_sizing = {}
            for key, v in raw.items():
                if not isinstance(v, dict):
                    continue
                canon_key = device_canonical.get(str(key).lower())
                if canon_key is not None:
                    current_sizing[canon_key] = v

        if not current_sizing:
            if k > 0:
                print("  [Skip] Agent3 returned no valid sizing for this iteration.")
            continue

    # Q-related runtime bookkeeping.
        effective_prev_entry = _latest_effective_history_entry(_state.history)
        baseline_params_for_iter = (effective_prev_entry or {}).get("params") or {}
        baseline_sizing = _sizing_from_params(baseline_params_for_iter)
        if baseline_sizing:
            merged_sizing = dict(baseline_sizing)
            merged_sizing.update(current_sizing)
            current_sizing = merged_sizing
            if _state.history and _state.history[-1].get("rejected_step"):
                print(
                    "  [Rollback apply] restore effective baseline iter={} before applying current step".format(
                        effective_prev_entry.get("iter")
                    )
                )

        apply_sizing_to_mosfet_dict(mosfet_dict, current_sizing)
        update_ids_result(mosfet_dict, _state.Itail, tail_device=_state.topology_config.get("tail_device"), topology_config=_state.topology_config)
        
        lookup_res = lookup_gmid_for_mosfet_dict(
            mosfet_dict, _state.LOOKUP_DIR,
            use_2d_lookup_only=(_state.topology_config.get("bias_type") == "sleeve_ota5"),
        )
        apply_lookup_to_mosfet_dict(mosfet_dict, lookup_res)  # Write idW back to the device state.
        
        update_vb_result(mosfet_dict, voltage_source_dict, VDD, VSS, VCM, bias_type=topology_config.get("bias_type"), topology_config=_state.topology_config)
        update_W_result(mosfet_dict)
        
        params = snapshot_params(mosfet_dict)
        print(f"  params ({len(mosfet_dict)} devices): {json.dumps(params, indent=2)}")

        netlist = generate_netlist_ota5(mosfet_dict, voltage_source_dict, sl_mosfet_dict, sl_voltage_source_dict)
        cir_name = "AMP"
        run_simulation(netlist, cir_name, sim_files, _state.SIM_DIR)
        results = read_simulation_results(_state.SIM_DIR)
        if not sr_enabled:
            results.pop("SR", None)
        
        gap = compute_gap(results, _state.specs)
        specs_met = is_specs_met(gap, specs=_state.specs)
        q = compute_q(results, VDD) if specs_met else 0.0

        g = results.get("Gain", 0)
        gbw = results.get("GBW", 0)
        pm = results.get("PM", 0)
        sr = results.get("SR", 0)
        idc = results.get("i(vmeas)", 0)
        if sr_enabled:
            print(f"  >>> result: Gain={g:.2f} dB, GBW={gbw:.2f} MHz, PM={pm:.2f} deg, SR={sr:.2f} V/us, IDC={idc:.2f} uA")
        else:
            print(f"  >>> result: Gain={g:.2f} dB, GBW={gbw:.2f} MHz, PM={pm:.2f} deg, IDC={idc:.2f} uA")
        print(f"  >>> gap: {gap}")
        try:
            sys.stdout.flush()
        except Exception:
            pass

        auto_sr_assist = False
        sr_assist_meta = {}
        only_sr_short = (
            sr_enabled
            and _state.topology_config.get("bias_type") == "sleeve_ota5"
            and gap.get("SR") is not None and float(gap.get("SR") or 0.0) < 0.0
            and all(float(gap.get(k) or -1e9) >= 0.0 for k in ("Gain", "GBW", "PM") if k in gap)
            and ("IDC" not in gap or float(gap.get("IDC") or 0.0) <= 0.0)
        )
        if only_sr_short:
            prev_itail = float(_state.Itail)
            _state.Itail = prev_itail + 20.0
            auto_sr_assist = True
            sr_assist_meta = {
                "itail_before": prev_itail,
                "itail_after": float(_state.Itail),
                "sr_assist_delta_ua": 20.0,
            }
            print(f"  [SR assist] Only SR is below target; increase Itail from {prev_itail:.2f} uA to {_state.Itail:.2f} uA and re-sim current iteration")

            apply_sizing_to_mosfet_dict(mosfet_dict, current_sizing)
            update_ids_result(mosfet_dict, _state.Itail, tail_device=_state.topology_config.get("tail_device"), topology_config=_state.topology_config)
            lookup_res = lookup_gmid_for_mosfet_dict(
                mosfet_dict, _state.LOOKUP_DIR,
                    use_2d_lookup_only=(_state.topology_config.get("bias_type") == "sleeve_ota5"),
            )
            apply_lookup_to_mosfet_dict(mosfet_dict, lookup_res)
            update_vb_result(mosfet_dict, voltage_source_dict, VDD, VSS, VCM, bias_type=topology_config.get("bias_type"), topology_config=_state.topology_config)
            update_W_result(mosfet_dict)
            params = snapshot_params(mosfet_dict)
            print(f"  [SR assist] resim params ({len(mosfet_dict)} devices): {json.dumps(params, indent=2)}")
            netlist = generate_netlist_ota5(mosfet_dict, voltage_source_dict, sl_mosfet_dict, sl_voltage_source_dict)
            run_simulation(netlist, "AMP", sim_files, _state.SIM_DIR)
            results = read_simulation_results(_state.SIM_DIR)
            if not sr_enabled:
                results.pop("SR", None)
            gap = compute_gap(results, _state.specs)
            specs_met = is_specs_met(gap, specs=_state.specs)
            q = compute_q(results, VDD) if specs_met else 0.0
            g = results.get("Gain", 0)
            gbw = results.get("GBW", 0)
            pm = results.get("PM", 0)
            sr = results.get("SR", 0)
            idc = results.get("i(vmeas)", 0)
            print(f"  [SR assist] updated result: Gain={g:.2f} dB, GBW={gbw:.2f} MHz, PM={pm:.2f} deg, SR={sr:.2f} V/us, IDC={idc:.2f} uA")
            print(f"  [SR assist] updated gap: {gap}")

        if specs_met and q > _state.best_q:
            _state.best_q, _state.best_params, _state.best_results, _state.best_iter = q, params, results, k
            print(f"  [Specs met] Q = {q:.6f}")

        prev_entry = effective_prev_entry if effective_prev_entry is not None else (_state.history[-1] if _state.history else None)
        prev_params = (prev_entry or {}).get("params") or {}
        prev_results = (prev_entry or {}).get("results") or {}
        prev_gap = (prev_entry or {}).get("gap") or {}
        param_change = _compute_param_change(prev_params, params) if prev_entry else {}
        result_keys = ("Gain", "GBW", "PM", "SR", "i(vmeas)") if sr_enabled else ("Gain", "GBW", "PM", "i(vmeas)")
        gap_keys = ("Gain", "GBW", "PM", "SR", "IDC") if sr_enabled else ("Gain", "GBW", "PM", "IDC")
        result_delta = _compute_metric_delta(prev_results, results, result_keys) if prev_entry else {}
        gap_delta = _compute_metric_delta(prev_gap, gap, gap_keys) if prev_entry else {}

        rejected_step = False
        rejection_reason = ""
        rollback_baseline_iter = None
        if prev_entry:
            rejected_step, rejection_reason = _detect_rejected_step(prev_gap, gap, sr_enabled=sr_enabled)
            if rejected_step:
                rollback_baseline_iter = prev_entry.get("iter")
                print(f"  [Reject step] current step is marked rejected: {rejection_reason}; next iteration should fall back to iter {rollback_baseline_iter}")

    # Q-related runtime bookkeeping.
        _state.history.append({
            "iter": k,
            "params": params,
            "results": results,
            "gap": gap,
            "specs_met": specs_met,
            "q": q,
            "param_change": param_change,
            "result_delta": result_delta,
            "gap_delta": gap_delta,
            "auto_sr_assist": auto_sr_assist,
            "rejected_step": rejected_step,
            "rejection_reason": rejection_reason,
            "rollback_baseline_iter": rollback_baseline_iter,
            **sr_assist_meta,
        })
        if param_change:
            print(f"  param_change: {json.dumps(param_change, ensure_ascii=False)}")
        if result_delta:
            print(f"  result_delta: {result_delta}")
        if gap_delta:
            print(f"  gap_delta: {gap_delta}")
        
        print(f"  results: {results}")
        print(f"  gap: {gap}")
        current_sizing = None

    if _state.best_iter >= 0:
        print("\n--- Best Q Result ---")
        print(f"  iter = {_state.best_iter}, Q = {_state.best_q:.6f}")
        b = _state.best_results or {}
        if sr_enabled:
            print(f"  Gain = {b.get('Gain', 0):.2f} dB, GBW = {b.get('GBW', 0):.2f} MHz, PM = {b.get('PM', 0):.2f} deg, SR = {b.get('SR', 0):.2f} V/us, IDC = {b.get('i(vmeas)', 0):.2f} uA")
        else:
            print(f"  Gain = {b.get('Gain', 0):.2f} dB, GBW = {b.get('GBW', 0):.2f} MHz, PM = {b.get('PM', 0):.2f} deg, IDC = {b.get('i(vmeas)', 0):.2f} uA")
        print(f"  params: {json.dumps(_state.best_params, indent=2, ensure_ascii=False)}")
    else:
        print("\n--- No feasible Q result ---")

    return _state.history

if __name__ == "__main__":
    user_args = {"GBW_min": 100, "PM_min": 60, "Gain_min": 60, "SR_min": 80, "CL": 2, "IDC_max": 600}
    prompt_file = "sys0_sleeve.txt"
    if len(sys.argv) > 1:
        try:
            if sys.argv[1].startswith('{'): user_args = json.loads(sys.argv[1])
            else: prompt_file = sys.argv[1]
        except Exception:
            pass
    if len(sys.argv) > 2: prompt_file = sys.argv[2]
    run(user_args, netlist_prompt=prompt_file)
