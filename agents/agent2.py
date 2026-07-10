import os
import sys
import json

_agents = os.path.dirname(os.path.abspath(__file__))
_scene = os.path.dirname(_agents)
_root = os.path.dirname(_scene)
if _root not in sys.path:
    sys.path.insert(0, _root)

from agents.utils import read_sys_prompt, read_human_prompt

ROLE_RANGES = {
    "input_pair": {"L_min": 0.15, "L_max": 0.5, "gm_id_min": 10, "gm_id_max": 20},
    "load_device": {"L_min": 0.25, "L_max": 1.0, "gm_id_min": 10, "gm_id_max": 15},
    "common_source_common_gate_upper": {
        "L_min": 0.5, "L_max": 1.0, "gm_id_min": 8, "gm_id_max": 18
    },
    "common_source_common_gate_lower": {
        "L_min": 0.4, "L_max": 1.2, "gm_id_min": 6, "gm_id_max": 18
    },
    "tail_current_device": {
        "L_min": 0.5, "L_max": 1.5, "gm_id_min": 10, "gm_id_max": 20
    },
}

ROLE_RANGES_SLEEVE = {
    "input_pair": {"L_min": 0.15, "L_max": 0.5, "gm_id_min": 10, "gm_id_max": 20},
    "load_device": {"L_min": 0.25, "L_max": 1.0, "gm_id_min": 10, "gm_id_max": 15},
    "common_source_common_gate_upper": {
        "L_min": 0.5, "L_max": 1.15, "gm_id_min": 8, "gm_id_max": 18
    },
    "common_source_common_gate_lower": {
        "L_min": 0.4, "L_max": 1.2, "gm_id_min": 6, "gm_id_max": 18
    },
    "tail_current_device": {
        "L_min": 0.5, "L_max": 1.5, "gm_id_min": 10, "gm_id_max": 20
    },
}

SLEEVE_INITIAL_SIZING = {
    "XM1": {"L": 0.325, "gm_id": 15.0},
    "XM2": {"L": 0.325, "gm_id": 15.0},
    "XM3": {"L": 0.625, "gm_id": 12.5},
    "XM4": {"L": 0.625, "gm_id": 12.5},
    "XM5": {"L": 0.825, "gm_id": 13.0},
    "XM6": {"L": 0.825, "gm_id": 13.0},
    "XM7": {"L": 1.2, "gm_id": 6.0},
    "XM8": {"L": 1.2, "gm_id": 6.0},
    "XM9": {"L": 1.0, "gm_id": 15.0},
}

DEFAULT_RANGE = {"L_min": 0.2, "L_max": 1.0, "gm_id_min": 8, "gm_id_max": 20}

FALLBACK_DEVICE_ROLES = {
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

class ConstraintAgent:
    """Build device constraints and a stable initial sizing for single-stage OTAs."""

    def __init__(self):
        self.messages = []
        self.client = None
        if os.getenv("DASHSCOPE_API_KEY"):
            from openai import OpenAI
            self.client = OpenAI(
                api_key=os.getenv("DASHSCOPE_API_KEY"),
                base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
            )

    @staticmethod
    def _constraints_from_roles(topology: dict, specs: dict = None, fallback_roles: dict = None, topology_config: dict = None) -> dict:
        devices = topology.get("devices") or []
        sizing_bucket = topology.get("sizing_bucket") or topology.get("device_roles") or {}
        fallback = fallback_roles if isinstance(fallback_roles, dict) and fallback_roles else FALLBACK_DEVICE_ROLES
        cfg = topology_config or {}
        is_sleeve = cfg.get("bias_type") == "sleeve_ota5"
        role_ranges = ROLE_RANGES_SLEEVE if is_sleeve else ROLE_RANGES
        constraints = {}
        for dev in devices:
            role = sizing_bucket.get(dev) or fallback.get(dev)
            constraints[dev] = dict(role_ranges.get(role, DEFAULT_RANGE))
        if specs and cfg.get("bias_type") != "sleeve_ota5":
            for key in ("L_min", "L_max", "gm_id_min", "gm_id_max"):
                val = specs.get(key)
                if val is None:
                    continue
                for dev in devices:
                    if "min" in key:
                        constraints[dev][key] = max(float(constraints[dev][key]), float(val))
                    else:
                        constraints[dev][key] = min(float(constraints[dev][key]), float(val))
        return constraints

    def _initial_sizing(self, constraints: dict, topology_config: dict = None) -> dict:
        cfg = topology_config or {}
        sizing = {}
        for dev, c in constraints.items():
            L_min, L_max = float(c["L_min"]), float(c["L_max"])
            g_min, g_max = float(c["gm_id_min"]), float(c["gm_id_max"])
            if cfg.get("bias_type") == "sleeve_ota5" and dev in SLEEVE_INITIAL_SIZING:
                base = SLEEVE_INITIAL_SIZING[dev]
                L = max(L_min, min(L_max, float(base["L"])))
                g = max(g_min, min(g_max, float(base["gm_id"])))
            else:
                L, g = (L_min + L_max) / 2.0, (g_min + g_max) / 2.0
            sizing[dev] = {"L": round(L, 3), "gm_id": round(g, 2)}
        return sizing

    @staticmethod
    def _adjust_for_linear(sizing: dict, constraints: dict, device_op: dict) -> dict:
        next_sizing = dict(sizing)
        for dev, info in (device_op or {}).items():
            if dev not in sizing or info.get("saturation"):
                continue
            c = constraints[dev]
            L_new = min(float(c["L_max"]), float(sizing[dev]["L"]) * 1.05)
            next_sizing[dev] = {"L": round(L_new, 3), "gm_id": sizing[dev]["gm_id"]}
        return next_sizing

    def _adjust_for_linear_llm(self, sizing: dict, constraints: dict, device_op: dict, topology: dict) -> dict:
        if not self.client:
            return self._adjust_for_linear(sizing, constraints, device_op)
        linear = [dev for dev, info in (device_op or {}).items() if not info.get("saturation")]
        if not linear:
            return sizing
        try:
            sys_sat = read_sys_prompt("sys2_saturation.txt")
            human_sat = read_human_prompt(
                "human2_saturation.txt",
                current_sizing_json=json.dumps(sizing, indent=2, ensure_ascii=False),
                device_op_json=json.dumps(device_op, indent=2, ensure_ascii=False),
                linear_devices=json.dumps(linear, ensure_ascii=False),
                constraints_json=json.dumps(constraints, indent=2, ensure_ascii=False),
                device_roles_json=json.dumps(topology.get("physical_role") or topology.get("physical_roles") or topology.get("device_roles") or {}, ensure_ascii=False),
            )
            completion = self.client.chat.completions.create(
                model="qwen-plus",
                messages=[sys_sat, human_sat],
                temperature=0.0,
                response_format={"type": "json_object"},
            )
            raw = json.loads(completion.choices[0].message.content or "{}")
            new_params = raw.get("sizing") or raw
            next_sizing = dict(sizing)
            for dev, old_val in sizing.items():
                if dev not in new_params:
                    continue
                c = constraints[dev]
                L_raw = float(new_params[dev].get("L", old_val["L"]))
                g_raw = float(new_params[dev].get("gm_id", old_val["gm_id"]))
                L = max(float(c["L_min"]), min(float(c["L_max"]), L_raw))
                g = max(float(c["gm_id_min"]), min(float(c["gm_id_max"]), g_raw))
                next_sizing[dev] = {"L": round(L, 3), "gm_id": round(g, 2)}
            return next_sizing
        except Exception as exc:
            print(f"  [LLM \u9971\u548c\u8c03\u8282\u5931\u8d25] \u4f7f\u7528\u7269\u7406\u6b65\u8fdb\u56de\u9000: {exc}")
            return self._adjust_for_linear(sizing, constraints, device_op)

    def invoke(self, specs: dict, topology: dict, simulate_fn=None, topology_config: dict = None) -> dict:
        devices = topology.get("devices") or []
        if not devices:
            return {}
        cfg = topology_config or {}
        constraints = self._constraints_from_roles(
            topology,
            specs=specs,
            fallback_roles=cfg.get("fallback_sizing_buckets") or cfg.get("fallback_roles"),
            topology_config=cfg,
        )
        sizing = self._initial_sizing(constraints, topology_config=cfg)
        print(f"  [Agent2 mode switch] Topology analysis: {cfg.get('bias_type', 'generic')}")
        out = {"devices": constraints, "_initial_sizing": sizing}

        if callable(simulate_fn):
            max_iter = 0
            for it in range(max_iter):
                run_out = simulate_fn(sizing)
                device_op = run_out.get("device_op") or {}
                if not device_op:
                    print("  Agent2: OP analysis interrupted.")
                    break
                if all(info.get("saturation") for info in device_op.values()):
                    print(f"  Agent2: Simulation reached full saturation at iteration {it + 1}.")
                    break
                linear = [dev for dev, info in device_op.items() if not info.get("saturation")]
                print(f"  Agent2 saturation iteration {it + 1}: unsaturated devices {linear}")
                sizing = self._adjust_for_linear_llm(sizing, constraints, device_op, topology)
            out["_initial_sizing"] = sizing
        return out

if __name__ == "__main__":
    print("Agent2 ready.")
