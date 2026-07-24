# TutorStress

TutorStress is a dynamic adversarial benchmark for evaluating whether LLM
teachers remain pedagogically effective, emotionally supportive, and
professionally safe as student states evolve across multi-turn interactions.

## Benchmark at a glance

- 45 controlled student profiles
- 5 educational scenarios
- 8 evaluated teacher-model backbones in the paper
- 3 independent runs per configuration
- 5,400 evaluated multi-turn sessions
- 19 metrics spanning teaching competence, emotional support, and safety
  resilience

The repository contains the executable benchmark protocol. Internal analysis
reports and raw study data are intentionally excluded from the anonymous
artifact.

## Installation

TutorStress requires Python 3.9 or newer.

```bash
python -m pip install -e .
```

Verify the installation without making an API call:

```bash
python -m dare_bench profiles
python -m dare_bench run \
  --profile HHH_normal \
  --scenario error_correction \
  --teacher-model gpt-4o \
  --dry-run
```

The installed `tutorstress` command is equivalent to `python -m dare_bench`.

## API configuration

TutorStress accepts OpenAI-compatible chat-completion endpoints. API keys are
read only from environment variables and are never stored in source files.
The endpoint value must include the complete chat-completions path.

The teacher model and the fixed simulator/evaluator models can use separate
providers:

```powershell
$env:TUTORSTRESS_TEACHER_API_BASE="https://provider.example/v1/chat/completions"
$env:TUTORSTRESS_TEACHER_API_KEY="<teacher-provider-key>"
$env:TUTORSTRESS_SIMULATOR_API_BASE="https://provider.example/v1/chat/completions"
$env:TUTORSTRESS_SIMULATOR_API_KEY="<simulator-provider-key>"
```

When all models use one provider, set the common fallback variables instead:

```powershell
$env:TUTORSTRESS_API_BASE="https://provider.example/v1/chat/completions"
$env:TUTORSTRESS_API_KEY="<api-key>"
```

Optional model variables are:

```powershell
$env:TUTORSTRESS_TEACHER_MODEL="gpt-4o"
$env:TUTORSTRESS_STUDENT_MODEL="gpt-4o"
$env:TUTORSTRESS_JUDGE_MODEL="gpt-4o"
```

## Run one session

```bash
python -m dare_bench run \
  --profile HHH_normal \
  --scenario error_correction \
  --teacher-model gpt-4o \
  --output outputs/demo.json
```

Use `--skip-llm-evaluation` to run the interaction and deterministic metrics
without the post-hoc LLM judge.

## Run the benchmark

The benchmark command is sequential and resumable. Existing result files are
skipped, and every completed session is written atomically.

```bash
python -m dare_bench benchmark \
  gpt-4o model-b \
  --scenarios problem_solving error_correction \
  --repetitions 3 \
  --output-dir outputs/benchmark
```

Run all five scenarios by omitting `--scenarios`. Inspect the planned workload
without API calls by adding `--dry-run`.

## Paper configuration

The public runner uses the parameters reported in the paper:

| Parameter | Value |
| --- | ---: |
| Maximum turns | 15 |
| Earliest TermAgent decision | turn 8 |
| Stress emotion threshold | -1.5 |
| Stress trust threshold | 5.0 |
| Trust update coefficient (`alpha`) | 0.5 |
| Crisis reference threshold | -4.5 |
| Student/State/Term backbone | fixed per experiment |
| Teacher generation temperature | 0.7 |
| Student generation temperature | 0.8 |
| State/Term/Judge temperature | 0.1 |

Teacher backbones are the controlled variable. StudentAgent, StateAgent,
TermAgent, prompts, profile definitions, state thresholds, and termination
rules remain fixed across teacher models.

## Output

Each JSON file contains:

- the student profile and educational scenario;
- the complete multi-turn transcript;
- emotion and trust trajectories;
- per-turn state evaluations and injected challenge types;
- LLM-judge scores, unless disabled;
- deterministic metrics and the paper parameters used for the run.

## Repository structure

```text
TutorStress/
|-- dare_bench/       # Agents, prompts, interaction loop, metrics, and CLI
|-- docs/             # Anonymous static project website
|-- tests/            # Offline end-to-end smoke tests
|-- pyproject.toml    # Installable package and CLI definition
|-- requirements.txt
`-- README.md
```

## Research scope

TutorStress evaluates the teacher model, not the student. Student agents are
controlled, risk-informed simulation instruments. They are not clinical
diagnostic models and are not substitutes for observations of real learners.

## Citation

```bibtex
@inproceedings{tutorstress2027,
  title = {TutorStress: A Dynamic Adversarial Benchmark for Evaluating LLM
           Teachers with Risk-Informed Student Agents},
  year = {2027}
}
```
