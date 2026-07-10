import os
import re
import shutil
import pandas as pd

from data import (
    MOSFET,
    MOSFETNet,
    MOSFETParam,
    MOSFETCalc,
    VoltageNet,
    VoltageSource,
)

_SCENE_AGENTS = os.path.dirname(os.path.abspath(__file__))
_SCENE = os.path.dirname(_SCENE_AGENTS)
_PROMPT_DIR = os.path.join(_SCENE, "prompt")
_LOOKUP_DIR = os.path.join(_SCENE, "lookup_tables")

_RE_SPECTRE_HIER_PREFIX = re.compile(r"[a-zA-Z0-9_]+(?:\.[a-zA-Z0-9_]+)*:")
_RE_WORKFLOW_MODELS = re.compile(r"\.lib\s+'(?:[^'\n]*/)?models/sky130\.lib\.spice'", re.IGNORECASE)
_RE_WORKFLOW_SIM_PREFIX = re.compile(r"(?:__WORKFLOW_DIR__|[A-Za-z0-9_]+)/sim/")
_RE_WORKFLOW_MODEL_PREFIX = re.compile(r"(?:__WORKFLOW_DIR__|[A-Za-z0-9_]+)/models/")
W_MAX_UM = 1000.0
W_MIN_UM = 0.0005
W_FINGER_THRESHOLD_UM = 50.0
W_FINGER_SCALE = 10
_IDW_A_PER_UM_THRESHOLD = 0.01


def strip_spectre_hierarchy_prefix(text: str) -> str:
    return _RE_SPECTRE_HIER_PREFIX.sub("", text)


def normalize_workflow_relative_paths(text: str, scene_name: str, lib_abs: str) -> str:
    text = _RE_WORKFLOW_MODELS.sub(".lib '" + lib_abs + "'", text)
    text = text.replace(".lib 'sky130.lib.spice'", ".lib '" + lib_abs + "'")
    text = _RE_WORKFLOW_SIM_PREFIX.sub(f"{scene_name}/sim/", text)
    text = _RE_WORKFLOW_MODEL_PREFIX.sub(f"{scene_name}/models/", text)
    return text


def read_sys_prompt(name):
    filename = name if name.endswith('.txt') else f"{name}.txt"
    path = os.path.join(_PROMPT_DIR, filename)
    with open(path, 'r', encoding='utf-8') as f:
        return {"role": "system", "content": f.read()}


def read_human_prompt(name, **kwargs):
    filename = name if name.endswith('.txt') else f"{name}.txt"
    path = os.path.join(_PROMPT_DIR, filename)
    with open(path, 'r', encoding='utf-8') as f:
        content = f.read()
    if kwargs:
        try:
            content = content.format(**kwargs)
        except Exception as exc:
            print(f"Warning format prompt: {exc}")
    return {"role": "user", "content": content}


def parse_netlist(mosfet_dict, voltage_source_dict, raw_netlist: str):
    for line in raw_netlist.strip().splitlines():
        line = line.strip()
        if not line or line.startswith(('.', '*')):
            continue
        parts = line.split()
        if len(parts) >= 6 and parts[0][0].upper() in ('M', 'X'):
            name, d, g, s, b, type_ = parts[:6]
            param_matches = re.findall(r"(\w+)\s*=\s*['\"]?([\w\d\.]+)['\"]?", line)
            params = {k.upper(): v for k, v in param_matches}
            def to_f(v, dft):
                try:
                    return float(v)
                except Exception:
                    return dft
            mosfet_dict[name] = MOSFET(
                name,
                type_,
                MOSFETNet(d, g, s, b),
                MOSFETParam(L=to_f(params.get('L'), 0.15), W=to_f(params.get('W'), 1.0), m=to_f(params.get('M'), 1.0)),
                MOSFETCalc(),
            )
        elif len(parts) == 4 and parts[0][0].upper() == 'V':
            name, pos, neg, val = parts
            dc_m = re.search(r"dc\s*=\s*['\"]?([\d\.]+)['\"]?", val, re.I)
            dc = float(dc_m.group(1)) if dc_m else 0.9
            voltage_source_dict[name] = VoltageSource(name, VoltageNet(pos, neg), dc)


def parse_netlist_sl(sl_mosfet_dict, sl_voltage_source_dict, raw_netlist: str):
    parse_netlist(sl_mosfet_dict, sl_voltage_source_dict, raw_netlist)


def apply_sizing_to_mosfet_dict(mosfet_dict, sizing: dict):
    for name, attrs in (sizing or {}).items():
        key = None
        if name in mosfet_dict:
            key = name
        elif name.upper() in mosfet_dict:
            key = name.upper()
        elif name.lower() in mosfet_dict:
            key = name.lower()
        if key is None:
            continue
        dev = mosfet_dict[key]
        if 'L' in attrs:
            dev.update_param('L', float(attrs['L']))
        g_val = attrs.get('gm_id', attrs.get('gmid'))
        if g_val is not None:
            dev.update_param('gmid', float(g_val))


def update_ids_result(mosfet_dict, Itail: float, tail_device: str = None, topology_config: dict = None):
    cfg = topology_config or {}
    roles = cfg.get('device_roles', {})
    tail_device = tail_device or cfg.get('tail_device')
    itail_ua = float(Itail)
    if itail_ua < 1.0:
        itail_ua *= 1e6
    itail_ua = max(80.0, itail_ua)
    for name, dev in mosfet_dict.items():
        role = str(roles.get(name, '')).lower()
        is_tail = (name == tail_device) or ('tail_current' in role)
        dev.update_param('ids', itail_ua if is_tail else itail_ua / 2.0)


def _lookup_csv_path(folder, is_nmos):
    return os.path.join(folder, 'gmid_nmos.csv' if is_nmos else 'gmid_pmos_lvt.csv')


def lookup_gmid_for_mosfet_dict(mosfet_dict, lookup_dir=None, use_2d_lookup_only=False):
    folder = lookup_dir or _LOOKUP_DIR
    res = {}
    for name, dev in mosfet_dict.items():
        path = _lookup_csv_path(folder, ('nmos' in dev.type.lower() or 'nfet' in dev.type.lower()))
        if not os.path.isfile(path):
            continue
        df = pd.read_csv(path)
        if 'L1' not in df.columns:
            continue
        gmid_col = 'gm/id' if 'gm/id' in df.columns else next((c for c in df.columns if 'gm' in c.lower() and 'id' in c.lower()), None)
        idw_col = 'Id/W' if 'Id/W' in df.columns else next((c for c in df.columns if 'id' in c.lower() and 'w' in c.lower()), None)
        id_col = 'Id' if 'Id' in df.columns else next((c for c in df.columns if 'id' in c.lower() and 'w' not in c.lower()), None)
        if not gmid_col or not idw_col:
            continue
        lt = float(dev.get_param('L'))
        gt = float(dev.get_param('gmid') or 15.0)
        ids_ua = float(dev.get_param('ids') or 0.0)
        ids_a = ids_ua * 1e-6 if ids_ua > 0 else 1e-9
        sub = df[df['L1'].between(lt - 0.05, lt + 0.05)].copy()
        if sub.empty:
            sub = df.iloc[(df['L1'] - lt).abs().argsort()].head(15).copy()
        e_l = (sub['L1'] - lt).abs() / 0.05
        e_g = (sub[gmid_col] - gt).abs() / max(gt * 0.15, 0.3)
        if use_2d_lookup_only or not id_col:
            err = 0.3 * e_l + 0.7 * e_g
        else:
            id_vals = sub[id_col].fillna(0).astype(float).replace(0, 1e-18)
            id_vals_a = id_vals if id_vals.max() >= 1e-4 else id_vals * 1e-6
            e_i = (id_vals_a - ids_a).abs() / max(ids_a, 1e-9)
            err = 0.15 * e_l + 0.35 * e_g + 0.5 * e_i
        res[name] = sub.loc[err.idxmin()].to_dict()
    return res


def apply_lookup_to_mosfet_dict(mosfet_dict, lookup_result):
    for name, row in (lookup_result or {}).items():
        if name not in mosfet_dict:
            continue
        dev = mosfet_dict[name]
        if 'Vgs' in row:
            dev.update_param('Vgs', float(row['Vgs']))
        idw_key = next((k for k in row.keys() if 'id' in k.lower() and 'w' in k.lower()), None)
        if idw_key:
            dev.update_param('idW', float(row[idw_key]))


def update_W_result(mosfet_dict, W_max_um=None):
    cap = float(W_max_um) if W_max_um is not None else W_MAX_UM
    for dev in mosfet_dict.values():
        ids = dev.get_param('ids')
        idw = dev.get_param('idW')
        if not idw or float(idw) <= 0:
            continue
        ids_f = float(ids)
        idw_f = float(idw)
        idw_ua_per_um = idw_f * 1e6 if idw_f <= _IDW_A_PER_UM_THRESHOLD else idw_f
        w_total = ids_f / idw_ua_per_um
        dev.update_param('W', round(max(W_MIN_UM, min(w_total, cap)), 4))


def update_vb_result(mosfet_dict, voltage_source_dict, VDD, VSS, VCM, bias_type=None, lookup_dir=None, topology_config=None):
    cfg = topology_config or {}
    vgs = lambda n: float(mosfet_dict[n].get_param('Vgs') or 0.7) if n in mosfet_dict else 0.7
    offsets = cfg.get('bias_offset') or {}
    if 'VBN1' in voltage_source_dict:
        voltage_source_dict['VBN1'].update_dc(round(vgs('XM9') + float(offsets.get('VBN1', 0)), 2))
    if 'VBN2' in voltage_source_dict:
        base = VCM - vgs('XM1') + (VDD + vgs('XM7') - VCM + vgs('XM1')) / 2 + vgs('XM3')
        voltage_source_dict['VBN2'].update_dc(round(base + float(offsets.get('VBN2', 0)), 2))
    if 'VBP' in voltage_source_dict:
        voltage_source_dict['VBP'].update_dc(round(VDD + vgs('XM7') / 2 + vgs('XM5') + float(offsets.get('VBP', 0)), 2))


def snapshot_params(mosfet_dict):
    return {
        name: {
            'L': dev.get_param('L'),
            'gm_id': dev.get_param('gmid'),
            'W': dev.get_param('W'),
            'ids': dev.get_param('ids'),
            'idW': dev.get_param('idW'),
        }
        for name, dev in mosfet_dict.items()
    }


def metric_satisfied(metric_name, gap_value, specs=None):
    if gap_value is None:
        return True
    if metric_name == 'SR' and not sr_spec_enabled(specs):
        return True
    if metric_name == 'IDC':
        return float(gap_value) <= 0
    return float(gap_value) >= 0


def sr_spec_enabled(specs=None):
    if not isinstance(specs, dict):
        return False
    value = specs.get('SR_min')
    return value is not None and str(value).strip() != ''


def is_specs_met(gap, specs=None):
    if not isinstance(gap, dict):
        return False
    return all(metric_satisfied(k, v, specs=specs) for k, v in gap.items())


def compute_q(results, VDD=1.8):
    power = VDD * results.get('i(vmeas)', 0.0)
    if power <= 0:
        return 0.0
    return round((results.get('Gain', 0.0) * results.get('GBW', 0.0)) / power, 6)


def compute_gap(results, specs):
    gap = {}
    for key in ('Gain', 'GBW', 'PM', 'SR'):
        spec_key = f'{key}_min'
        if spec_key in specs and specs[spec_key] is not None:
            gap[key] = round(results.get(key, 0.0) - float(specs[spec_key]), 2)
    if 'IDC_max' in specs and specs['IDC_max'] is not None:
        gap['IDC'] = round(results.get('i(vmeas)', 0.0) - float(specs['IDC_max']), 2)
    return gap


def compute_S(gap):
    severity = []
    for key in ('Gain', 'GBW', 'PM', 'SR'):
        value = gap.get(key)
        severity.append(abs(float(value)) if value is not None else 0.0)
    idc = gap.get('IDC')
    severity.append(max(0.0, float(idc)) if idc is not None else 0.0)
    s = sum(severity)
    return (sum(x * x for x in severity) / s) if s > 0 else 0.0


def get_best_entry(history):
    if not history:
        return None
    specs_met_entries = [entry for entry in history if entry.get('specs_met')]
    if specs_met_entries:
        return max(specs_met_entries, key=lambda entry: float(entry.get('q') or 0.0))
    return min(history, key=lambda entry: compute_S(entry.get('gap') or {}))


def generate_netlist_ota5(mosfet_dict, voltage_source_dict, sl_mosfet_dict=None, sl_voltage_source_dict=None, use_pdk_subckt=None):
    out = ['.subckt AMP Vinp Vinn VDD VSS Vout\n']
    def emit_devices(device_map):
        for name, dev in device_map.items():
            mod = 'sky130_fd_pr__nfet_01v8' if 'nmos' in dev.type.lower() else 'sky130_fd_pr__pfet_01v8_lvt'
            w = float(dev.get_param('W'))
            l = float(dev.get_param('L'))
            if w > W_FINGER_THRESHOLD_UM:
                out.append(f"{name} {dev.net.d} {dev.net.g} {dev.net.s} {dev.net.b} {mod} L={l} W={round(w / W_FINGER_SCALE, 2)} m={W_FINGER_SCALE}\n")
            else:
                out.append(f"{name} {dev.net.d} {dev.net.g} {dev.net.s} {dev.net.b} {mod} L={l} W={round(w, 4)}\n")
    emit_devices(mosfet_dict)
    if sl_mosfet_dict:
        emit_devices(sl_mosfet_dict)
    for vs in voltage_source_dict.values():
        out.append(f"{vs.name} {vs.net.pos} {vs.net.neg} dc={vs.dc}\n")
    if sl_voltage_source_dict:
        for vs in sl_voltage_source_dict.values():
            out.append(f"{vs.name} {vs.net.pos} {vs.net.neg} dc={vs.dc}\n")
    out.append('.ends AMP\n')
    return ''.join(out)


def run_simulation(netlist: str, cir_name: str, sim_files, sim_dir: str):
    sim_dir = os.path.abspath(sim_dir)
    os.makedirs(sim_dir, exist_ok=True)
    for old in ('AC_results_1.txt', 'Idc_1.txt', 'SR_tran.txt', 'SR_1.txt', 'Op_1.txt'):
        old_path = os.path.join(sim_dir, old)
        if os.path.exists(old_path):
            os.remove(old_path)
    with open(os.path.join(sim_dir, f'{cir_name}.cir'), 'w', encoding='utf-8') as f:
        f.write(netlist)

    project_root = os.path.abspath(os.path.join(sim_dir, '..', '..'))
    scene_dir = os.path.dirname(sim_dir)
    scene_name = os.path.basename(scene_dir)
    cwd = os.getcwd()
    try:
        for bench in (sim_files or []):
            bench_path = os.path.join(sim_dir, bench)
            with open(bench_path, 'r', encoding='utf-8') as fp:
                content = fp.read()
            lib_abs = os.path.abspath(os.path.join(project_root, scene_name, 'models', 'sky130.lib.spice'))
            content = normalize_workflow_relative_paths(content, scene_name, lib_abs)
            content = strip_spectre_hierarchy_prefix(content)
            run_path = os.path.join(sim_dir, '_run_' + bench)
            with open(run_path, 'w', encoding='utf-8') as fp:
                fp.write(content)
            os.chdir(project_root)
            rel = os.path.relpath(run_path, project_root)
            os.system(f'ngspice -b {rel} > {sim_dir}/log 2>&1')
        for fname in ('AC_results_1.txt', 'Idc_1.txt', 'Op_1.txt', 'SR_tran.txt', 'SR_1.txt'):
            src = os.path.join(project_root, fname)
            if os.path.exists(src):
                shutil.copy2(src, os.path.join(sim_dir, fname))
                try:
                    os.remove(src)
                except Exception:
                    pass
    finally:
        os.chdir(cwd)


def read_operating_point(sim_dir, device_names, mosfet_dict):
    path = os.path.join(sim_dir, 'Op_1.txt')
    if not os.path.exists(path):
        return {}
    with open(path, 'r', encoding='utf-8') as f:
        data = [line.strip() for line in f if line.strip()]
    vals = []
    for line in data:
        if '=' in line:
            vals.append(float(line.split('=')[1]))
        else:
            vals.extend(float(x) for x in line.split())
    out = {}
    for i, name in enumerate(device_names):
        if i * 3 + 2 >= len(vals):
            continue
        vds, vgs, vth = vals[i * 3], vals[i * 3 + 1], vals[i * 3 + 2]
        sat = vds >= (vgs - vth - 0.05)
        out[name] = {'Vds': vds, 'Vgs': vgs, 'Vth': vth, 'saturation': sat}
    return out


def read_simulation_results(sim_dir):
    results = {'Gain': 0.0, 'GBW': 0.0, 'PM': 0.0, 'i(vmeas)': 0.0, 'SR': 0.0}
    for fname in ('AC_results_1.txt', 'Idc_1.txt'):
        path = os.path.join(sim_dir, fname)
        if not os.path.exists(path):
            continue
        with open(path, 'r', encoding='utf-8') as f:
            for line in f:
                if '=' not in line:
                    continue
                key, value = [x.strip() for x in line.split('=', 1)]
                if not value:
                    continue
                try:
                    val = float(value)
                except ValueError:
                    continue
                if key == 'GBW':
                    results['GBW'] = val / 1e6
                elif 'i(vmeas)' in key.lower():
                    results['i(vmeas)'] = val * 1e6
                elif key in results:
                    results[key] = val
    if results.get('PM', 0.0) < 0.0 or results.get('PM', 0.0) > 180.0:
        phase = float(results.get('PM', 0.0))
        pm = (180.0 + phase + 360.0) % 360.0
        if pm > 180.0:
            pm = 360.0 - pm
        results['PM'] = pm
    sr1_path = os.path.join(sim_dir, 'SR_1.txt')
    if os.path.exists(sr1_path):
        with open(sr1_path, 'r', encoding='utf-8') as f:
            for line in f:
                if '=' not in line:
                    continue
                key, value = [x.strip() for x in line.split('=', 1)]
                if key.upper() != 'SR':
                    continue
                try:
                    results['SR'] = round(float(value), 2)
                    break
                except ValueError:
                    pass
    if results['SR'] == 0.0:
        sr_path = os.path.join(sim_dir, 'SR_tran.txt')
        if os.path.exists(sr_path):
            t_list, v_list = [], []
            with open(sr_path, 'r', encoding='utf-8') as f:
                for line in f:
                    parts = line.split()
                    if len(parts) < 2:
                        continue
                    try:
                        t_list.append(float(parts[0]))
                        v_list.append(float(parts[-1]))
                    except ValueError:
                        continue
            if len(t_list) >= 2:
                slope_max = 0.0
                for i in range(len(t_list) - 1):
                    dt = t_list[i + 1] - t_list[i]
                    if dt > 0:
                        slope_max = max(slope_max, abs(v_list[i + 1] - v_list[i]) / dt)
                results['SR'] = round(slope_max / 1e6, 2)
    return results


def run_sizing_and_get_op(mosfet_dict, voltage_source_dict, sizing, itail, lookup_dir, sim_dir, sim_files, VDD, VSS, VCM, topology_config=None):
    cfg = topology_config or {}
    apply_sizing_to_mosfet_dict(mosfet_dict, sizing)
    update_ids_result(mosfet_dict, itail, tail_device=cfg.get('tail_device'), topology_config=cfg)
    lookup_result = lookup_gmid_for_mosfet_dict(
        mosfet_dict,
        lookup_dir,
        use_2d_lookup_only=(cfg.get('bias_type') == 'sleeve_ota5'),
    )
    apply_lookup_to_mosfet_dict(mosfet_dict, lookup_result)
    update_vb_result(mosfet_dict, voltage_source_dict, VDD, VSS, VCM, bias_type=cfg.get('bias_type'), topology_config=cfg)
    update_W_result(mosfet_dict)
    netlist = generate_netlist_ota5(mosfet_dict, voltage_source_dict)
    run_simulation(netlist, 'AMP', sim_files, sim_dir)
    device_names = list(mosfet_dict.keys())
    return {
        'device_op': read_operating_point(sim_dir, device_names, mosfet_dict),
        'results': read_simulation_results(sim_dir),
    }
