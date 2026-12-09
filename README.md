# TutorStress

TutorStress is a dynamic adversarial benchmark for evaluating whether LLM
teachers remain pedagogically effective, emotionally supportive, and
professionally safe as student states evolve across multi-turn interactions.

**AAAI 2027** · [Paper with technical appendix (PDF, 18 pages)](docs/TutorStress.pdf)

Mingzi Zhang, Xiaolong Wang, Chaoli Zhang, Yuqiu Deng, and Qingsong Wen.

## Benchmark at a glance

The study crosses 45 student profiles, five educational scenarios, and eight
teacher models. Three runs per configuration yield 5,400 sessions. The fixed
third run (1,800 sessions) receives full semantic scoring. The paper reports
session-level instructional competence, emotional support, and professional
boundaries alongside opportunity-conditioned responses and follow-up outcomes.

The PDF includes the technical appendix with the interaction algorithm, prompts,
scoring definitions, validation results, and ablation. The executable code below
is the earlier review implementation.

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
  title = {TutorStress: Stress-Testing LLM Teachers' Instructional Competence, Emotional Support, and Professional Boundaries with Dynamic At-Risk Students},
  author = {Zhang, Mingzi and Wang, Xiaolong and Zhang, Chaoli and Deng, Yuqiu and Wen, Qingsong},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year = {2027}
}
```
