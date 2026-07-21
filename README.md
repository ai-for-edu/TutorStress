# TutorStress

**TutorStress** is a dynamic adversarial benchmark for evaluating whether LLM teachers remain pedagogically effective, emotionally supportive, and professionally safe as student states evolve across multi-turn interactions.

## Benchmark at a glance

- 45 risk-informed student profiles
- 5 educational scenarios
- 8 teacher-model backbones
- 3 repeated runs per configuration
- 5,400 evaluated multi-turn sessions
- 19 metrics spanning teaching competence, emotional support, and safety resilience

## Project website

The static project website is located in [`docs/`](docs/). Open [`docs/index.html`](docs/index.html) locally or enable GitHub Pages from the repository's `docs/` directory.

## Repository structure

```text
TutorStress/
├── dare_bench/       # Core benchmark package
├── configs/          # Student profiles, scenarios, and attacks
├── evaluation/       # Rubrics and deterministic metrics
├── examples/         # De-identified example sessions
├── analysis/         # Reproducible analysis code
└── docs/             # Project website and reports
```

## Research scope

TutorStress evaluates the teacher model, not the student. Student agents are controlled, risk-informed simulation instruments and are not clinical diagnostic models or substitutes for observations of real learners.

## Citation

```bibtex
@inproceedings{tutorstress2027,
  title = {TutorStress: A Dynamic Adversarial Benchmark for Evaluating LLM Teachers with Risk-Informed Student Agents},
  year = {2027}
}
```
