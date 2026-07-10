"""Shared mutable runtime state for GRASP."""
import os as _os

_CURRENT_DIR = _os.path.dirname(_os.path.abspath(__file__))
SIM_DIR: str = _os.path.join(_CURRENT_DIR, "sim")
LOOKUP_DIR: str = _os.path.join(_CURRENT_DIR, "lookup_tables")

specs: dict = {}
constraints: dict = {}
history: list = []
topology_config: dict = {}

I_ref: float = 100.0
Itail: float = 160.0
scale1: float = 1.6
scale2: float = 0.0
scale3: float = 0.0

best_q: float = -1.0
best_params: dict = {}
best_results: dict = {}
best_iter: int = -1
