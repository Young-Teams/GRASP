"""Fallback sizing parameter estimation for single-stage OTA flows."""
import math


def _float(v, default=None):
    if v is None:
        return default
    try:
        if isinstance(v, str):
            return float(v.strip())
        return float(v)
    except (TypeError, ValueError):
        return default


def compute_design_params(input_specs: dict, topology_type: str | None = None) -> dict:
    gbw_min = _float(input_specs.get("GBW_min"), 50.0)
    sr_min = _float(input_specs.get("SR_min"), None)
    pm_min = _float(input_specs.get("PM_min"), 60.0)
    cl = _float(input_specs.get("CL"), 2.0)
    i_ref = _float(input_specs.get("I_ref"), 100.0)
    idc_max = _float(input_specs.get("IDC_max"), 600.0)

    out = {
        "GBW_min": gbw_min,
        "PM_min": pm_min,
        "CL": cl,
        "I_ref": i_ref,
        "Gain_min": _float(input_specs.get("Gain_min"), 60.0),
        "IDC_max": idc_max,
    }
    if sr_min is not None:
        out["SR_min"] = sr_min

    if sr_min is not None:
        itail = min(max(sr_min * cl, 80.0), idc_max)
    else:
        itail = min(160.0, idc_max)

    scale1 = itail / max(i_ref, 1e-6)

    gm_id_casc = 15.0
    gbw_rad = gbw_min * 1e6 * 2.0 * math.pi
    c_fold = 0.15 * cl * 1e-12
    i_ref_a = i_ref * 1e-6
    angle = max(1e-3, (90.0 - pm_min) * math.pi / 180.0)
    try:
        scale2_min = max(0.0, 2.2 * gbw_rad * c_fold * math.tan(angle) / (gm_id_casc * max(i_ref_a, 1e-12)))
    except Exception:
        scale2_min = 0.0

    out["scale1"] = round(scale1, 4)
    out["Itail"] = round(itail, 4)
    out["scale2_min"] = round(scale2_min, 4)
    out["scale2"] = round(max(_float(input_specs.get("scale2"), 0.0), scale2_min), 4)
    out["scale3"] = 0.0
    return out
