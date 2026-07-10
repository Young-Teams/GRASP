"""Agent0: parse the netlist and infer role views for single-stage OTA flows."""

import os
import sys
import json

_agents = os.path.dirname(os.path.abspath(__file__))
_scene_dir = os.path.dirname(_agents)
_root = os.path.dirname(_scene_dir)

if _root not in sys.path:
    sys.path.insert(0, _root)

from agents.utils import read_sys_prompt, parse_netlist
from data import mosfet_dict, voltage_source_dict
from topology_config import normalize_role_views, VALID_ROLE_LABELS


ROLE_ALIAS = {
    # Chinese role aliases kept for backward compatibility
    "????": "input_pair",
    "???": "load_device",
    "????_??": "common_source_common_gate_upper",
    "????_??": "common_source_common_gate_lower",
    "????": "tail_current_device",

    # English role names
    "input_pair": "input_pair",
    "load_device": "load_device",
    "common_source_common_gate_upper": "common_source_common_gate_upper",
    "common_source_common_gate_lower": "common_source_common_gate_lower",
    "tail_current_device": "tail_current_device",

    # Additional aliases
    "load": "load_device",
    "cascode_upper": "common_source_common_gate_upper",
    "cascode_lower": "common_source_common_gate_lower",
    "tail_current": "tail_current_device",
}


def normalize_role_name(role):
    """Convert role names into unified English labels."""
    if not isinstance(role, str):
        return role
    role = role.strip()
    return ROLE_ALIAS.get(role, role)


class CircuitAgent:
    """Read topology and produce physical_role plus sizing_bucket views."""

    def __init__(self):
        self.messages = []
        try:
            from dotenv import load_dotenv
            load_dotenv()
        except Exception:
            pass

        self.client = None
        if os.getenv("DASHSCOPE_API_KEY"):
            from openai import OpenAI
            self.client = OpenAI(
                api_key=os.getenv("DASHSCOPE_API_KEY"),
                base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
            )

    def get_response(self, messages):
        if self.client is None:
            return type("R", (), {"content": json.dumps({"devices": list(mosfet_dict.keys())})})()

        completion = self.client.chat.completions.create(
            temperature=0.0,
            model="qwen-plus",
            messages=messages,
            response_format={"type": "json_object"},
        )

        msg = completion.choices[0].message
        if msg.content is None:
            msg.content = "{}"
        return msg

    def invoke(self, netlist_prompt_name: str = "sys0_sleeve.txt"):
        sys0 = read_sys_prompt(netlist_prompt_name)
        content = sys0.get("content", "")

        mosfet_dict.clear()
        voltage_source_dict.clear()
        parse_netlist(mosfet_dict, voltage_source_dict, content)

        devices = list(mosfet_dict.keys())
        topology = {"devices": devices}
        physical_roles = {}

        for line in content.splitlines():
            line = line.strip()
            if "Device roles" in line or "device roles" in line.lower():
                rest = line.split(":", 1)[1] if ":" in line else line
                rest = rest.strip().lstrip("*").strip()
                for part in rest.split(";"):
                    tokens = part.strip().split()
                    if not tokens:
                        continue
                    role = "".join(tokens[1:]) if len(tokens) > 1 else ""
                    role = normalize_role_name(role)
                    for dev in tokens[0].replace("?", ",").split(","):
                        dev = dev.strip()
                        if dev and role in VALID_ROLE_LABELS:
                            physical_roles[dev] = role
                break

        if not physical_roles and self.client is not None:
            try:
                sys_analyze = read_sys_prompt("sys0_analyze_roles.txt")
                msg = self.get_response([
                    {"role": "system", "content": sys_analyze.get("content", "")},
                    {"role": "user", "content": content},
                ])
                out = json.loads(msg.content or "{}")
                raw_roles = out.get("device_roles", {})
                normalized_roles = {dev: normalize_role_name(role) for dev, role in raw_roles.items()}
                normalized = normalize_role_views(netlist_prompt_name, devices, normalized_roles)
                topology.update(normalized)
                physical_roles = normalized["physical_role"]

                print(
                    "  Agent0 LLM role inference ok (prompt=sys0_analyze_roles.txt):",
                    list(physical_roles.items())[:5],
                    "..." if len(physical_roles) > 5 else "",
                )

                if out.get("thinking"):
                    preview = (out["thinking"] or "")[:300]
                    print(
                        "  Agent0 topology reasoning:",
                        preview,
                        "..." if len(out.get("thinking", "")) > 300 else "",
                    )
                return topology
            except Exception as exc:
                print(f"  Agent0 LLM failed ({type(exc).__name__}: {exc}); use normalized fallback roles")

        normalized = normalize_role_views(netlist_prompt_name, devices, physical_roles)
        topology.update(normalized)
        if not physical_roles:
            print("  Agent0 applied fallback role normalization")
        return topology


if __name__ == "__main__":
    print(json.dumps(CircuitAgent().invoke(), indent=2, ensure_ascii=False))
