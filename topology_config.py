"""
Topology configuration for the GRASP sizing flow.

Only single-stage topologies are kept here.
All role labels are normalized into English names
for consistent interaction between Agent0 / Agent2.
"""

# ============================================================
# Unified English role labels
# ============================================================

VALID_ROLE_LABELS = {
    "input_pair",
    "tail_current_device",
    "load_device",
    "common_source_common_gate_upper",
    "common_source_common_gate_lower",
}

# ============================================================
# Sleeve OTA5 fallback roles
# ============================================================

SLEEVE_OTA5_PHYSICAL_FALLBACK_ROLES = {

    "XM1": "input_pair",
    "XM2": "input_pair",

    "XM3": "common_source_common_gate_lower",
    "XM4": "common_source_common_gate_lower",

    "XM5": "load_device",
    "XM6": "load_device",

    "XM7": "common_source_common_gate_upper",
    "XM8": "common_source_common_gate_upper",

    "XM9": "tail_current_device",
}

SLEEVE_OTA5_SIZING_BUCKETS = {

    "XM1": "input_pair",
    "XM2": "input_pair",

    "XM3": "load_device",
    "XM4": "load_device",

    "XM5": "common_source_common_gate_upper",
    "XM6": "common_source_common_gate_upper",

    "XM7": "common_source_common_gate_lower",
    "XM8": "common_source_common_gate_lower",

    "XM9": "tail_current_device",
}

# ============================================================
# Simulation files
# ============================================================

SLEEVE_SIM_FILES_PDK = [
    "AMP_AC_pdk.cir",
    "AMP_IDC_pdk.cir",
    "AMP_SR_pdk.cir",
]

SLEEVE_SIM_FILES_COMPACT = [
    "AMP_AC.cir",
    "AMP_IDC.cir",
    "AMP_SR.cir",
]

# ============================================================
# Topology configuration
# ============================================================

TOPOLOGY_CONFIG = {

    "sys0_sleeve.txt": {

        "label": "Sleeve OTA5",

        "tail_device": "XM9",

        "bias_type": "sleeve_ota5",

        "fallback_physical_roles":
            SLEEVE_OTA5_PHYSICAL_FALLBACK_ROLES,

        "fallback_sizing_buckets":
            SLEEVE_OTA5_SIZING_BUCKETS,

        "fallback_roles":
            SLEEVE_OTA5_SIZING_BUCKETS,

        "sim_subdir": "sim",

        "sim_files_pdk":
            SLEEVE_SIM_FILES_PDK,

        "sim_files_compact":
            SLEEVE_SIM_FILES_COMPACT,

        "bias_offset": {
            "VBN2": 0.0,
            "VBP": 0.0,
        },

        "bias_offset_saturation": {
            "VBP": 0.0,
        },
    },
}

DEFAULT_CONFIG = {

    "label": "Unknown Topology",

    "tail_device": None,

    "bias_type": "generic",

    "fallback_physical_roles": {},

    "fallback_sizing_buckets": {},

    "fallback_roles": {},

    "sim_subdir": "sim",

    "sim_files_pdk":
        SLEEVE_SIM_FILES_PDK,

    "sim_files_compact":
        SLEEVE_SIM_FILES_COMPACT,

    "bias_offset": {},

    "bias_offset_saturation": {},
}

def get_topology_config(netlist_prompt_name: str) -> dict:

    key = netlist_prompt_name or "sys0_sleeve.txt"

    if not key.endswith(".txt"):
        key += ".txt"

    cfg = TOPOLOGY_CONFIG.get(
        key,
        DEFAULT_CONFIG
    )

    return {
        **DEFAULT_CONFIG,
        **cfg
    }

def _normalize_role_value(value):

    if isinstance(value, str):

        value = value.strip()

        if value in VALID_ROLE_LABELS:
            return value

    return None

def normalize_role_views(
        netlist_prompt_name: str,
        devices,
        physical_roles=None):

    cfg = get_topology_config(
        netlist_prompt_name
    )

    physical_in = physical_roles or {}

    fallback_physical = (
        cfg.get("fallback_physical_roles")
        or cfg.get("fallback_roles")
        or {}
    )

    fallback_bucket = (
        cfg.get("fallback_sizing_buckets")
        or fallback_physical
    )

    norm_physical = {}

    norm_bucket = {}

    for dev in devices or []:

        inferred = _normalize_role_value(
            physical_in.get(dev)
            or physical_in.get(str(dev).upper())
            or physical_in.get(str(dev).lower())
        )

        physical = (
            inferred
            or fallback_physical.get(dev)
            or fallback_physical.get(str(dev).upper())
            or fallback_physical.get(str(dev).lower())
            or "unknown"
        )

        bucket = (
            fallback_bucket.get(dev)
            or fallback_bucket.get(str(dev).upper())
            or fallback_bucket.get(str(dev).lower())
            or physical
        )

        norm_physical[dev] = physical

        norm_bucket[dev] = bucket

    return {

        "physical_role": norm_physical,

        "physical_roles": norm_physical,

        "sizing_bucket": norm_bucket,

        "device_roles": norm_physical,

    }
