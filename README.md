# GRASP

GRASP (**G**m/id **R**easoning **A**gent **S**izing **P**arameters) is a multi-agent analog circuit sizing framework built around the `gm/Id` methodology and ngspice-based closed-loop verification. It targets interpretable iterative sizing rather than direct black-box parameter search: topology understanding, specification reasoning, parameter initialization, simulation, and revision are handled in a structured loop so that each round remains physically explainable.

This release focuses on the **single-stage sleeve-type five-transistor OTA** workflow used in our experiments. The repository contains the agent pipeline, prompt templates, `gm/Id` lookup tables, and simulation templates needed to run GRASP on this topology.

## Feature Overview

- **Multi-agent workflow**: `CircuitAgent` parses topology, `SpecAgent` parses target specs, `ConstraintAgent` generates the initialization region, and `SizingAgent` performs iterative `(L, gm_id)` revision.
- **gm/Id-based sizing**: Pre-generated lookup tables map `(L, gm_id)` to `Id/W`, after which ngspice closes the loop with AC/DC/transient verification.
- **Supported topology**: Sleeve-type five-transistor OTA via `sys0_sleeve.txt`.

## Directory Structure

```text
GRASP/
|-- agents/
|-- cells/
|-- lookup_tables/
|-- models/
|-- prompt/
|-- results/
|-- sim/
|-- data.py
|-- main.py
|-- README.md
|-- requirements.txt
|-- state.py
|-- topology_config.py
```

## Requirements

### Python packages

Install the Python dependencies with:

```bash
pip install -r requirements.txt
```

Current pinned dependencies:

- `openai==2.30.0`
- `pandas==2.2.3`
- `python-dotenv==1.0.1`

### External tools

- Python 3.10+
- `ngspice` available in `PATH`

### Data / model assets

- Valid lookup tables under `lookup_tables/`
- Valid model files under `models/` for the target environment
- SKY130 cell/model assets under `cells/` and `models/`

## Tested Environment

GRASP was tested in the following environment:

- Python 3.10.16
- ngspice 44
- openai 2.30.0
- pandas 2.2.3
- python-dotenv 1.0.1

If you use a different Python, package, or ngspice version, minor runtime or simulation differences may appear.

## Environment Variables

- `DASHSCOPE_API_KEY`: API key used for LLM-backed agent calls

You may place it in a local `.env` file:

```text
DASHSCOPE_API_KEY=your_key
```

## Running GRASP

Run from the repository root:

```bash
python main.py
```

Explicitly choose the supported prompt:

```bash
python main.py sys0_sleeve.txt
```

Pass custom specs as JSON:

```bash
python main.py '{"GBW_min":100,"PM_min":60,"Gain_min":60,"CL":2,"IDC_max":600}' sys0_sleeve.txt
```

## Outputs

- Iteration logs are written to `results/`
- Simulation templates and intermediate simulation outputs are under `sim/`

## Notes

- `SR` is optional. If `SR_min` is not provided, GRASP skips SR optimization and the SR transient bench.
- The repository root is the working directory assumed by the current scripts.
- Runtime artifacts such as `results/`, `sim/log`, and generated `_run_*.cir` files should not be treated as source files.

## License

This project is released under the MIT License. See [LICENSE](LICENSE).
