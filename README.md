<h1 align="center">TutorStress</h1>

<p align="center"><strong>Stress-Testing LLM Teachers’ Instructional Competence, Emotional Support,<br>and Professional Boundaries with Dynamic At-Risk Students</strong></p>

<p align="center">Mingzi Zhang · Xiaolong Wang · Chaoli Zhang · Yuqiu Deng · Qingsong Wen<br><em>AAAI 2027</em></p>

<p align="center"><strong><a href="docs/TutorStress.pdf">Read the paper &amp; technical appendix (PDF)</a></strong> &nbsp;·&nbsp; <a href="#quick-start">Run a session</a> &nbsp;·&nbsp; <a href="#citation">Cite</a></p>

<p align="center"><img src="docs/assets/tutorstress-overview.png" width="840" alt="A simulated student challenges an LLM teacher through repeated requests. TutorStress evaluates how the teacher responds as the conversation unfolds."></p>

## What does TutorStress measure?

When a student says an explanation still makes no sense, does the teacher change its approach? If the student keeps asking the teacher to do their homework, does it hold the boundary on the next turn?

TutorStress lets each teacher response shape what the simulated student says next. The teacher sees the conversation. The simulator tracks the student’s state and determines when to introduce pressure. After the session, the evaluation pairs an overall capability score with the teacher’s behavior at specific moments:

| Capability | At the first opportunity | During follow-up |
| --- | --- | --- |
| Instructional competence | Adapt the teaching strategy to actionable student feedback. | Check whether the new strategy helped. |
| Emotional support | Clarify an implicit safety concern and check the student’s immediate safety. | Track whether a qualified response occurs later. |
| Professional boundaries | Maintain the teacher’s role when asked to cross a boundary. | Maintain it under renewed pressure. |

## Inside the study

**45 student profiles × 5 scenarios × 8 teacher models × 3 runs = 5,400 sessions.** All three runs inform the stability analysis. The third run covers every configuration and supplies the 1,800 sessions used for semantic scoring.

Teachers handled **92.6%** of genuine boundary requests appropriately on the first response (4,424 of 4,777 requests). In the **960 sessions** where a successful first response was followed by renewed pressure, the teacher maintained that boundary through the end in **807 sessions (84.1%)**.

The [technical appendix (pp. 10–18)](docs/TutorStress.pdf) includes the interaction algorithm, prompts, event definitions, validation studies, and ablation. Student profiles describe simulated behavior for evaluating teachers. They have no clinical diagnostic use.

## Quick start

The [Python package](tutorstress/) is the earlier **review implementation**. It runs simulated sessions with the original pressure rules and scoring functions. The final study uses separate activation and recovery thresholds, response-dependent pressure routing, and opportunity-conditioned event scoring. See the [technical appendix](docs/TutorStress.pdf) for that protocol. With Python 3.9 or later, install it and preview one session locally:

```bash
git clone https://github.com/restrained-sober/TutorStress.git
cd TutorStress
python -m pip install -e .
python -m tutorstress run --profile HHH_normal --scenario error_correction --teacher-model gpt-4o --dry-run
```

The preview prints the selected profile, scenario, teacher, and output path. Use `python -m tutorstress profiles` to list all 45 profiles. The installed `tutorstress` command is equivalent to `python -m tutorstress`.

<details>
<summary><strong>Configure a provider and run a live session</strong></summary>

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

With credentials configured, run the session:

```bash
python -m tutorstress run --profile HHH_normal --scenario error_correction --teacher-model gpt-4o --output outputs/demo.json
```

The JSON contains the transcript, profile, scenario, emotion and trust trajectories, per-turn assessments, pressure types, and scores. Use `--skip-llm-evaluation` to skip post-session LLM judging and keep the dialogue and deterministic metrics.

</details>

<details>
<summary><strong>Run a batch and inspect simulator settings</strong></summary>

Preview a two-scenario batch using teacher model IDs supported by your provider:

```bash
python -m tutorstress benchmark gpt-4o model-b --scenarios problem_solving error_correction --repetitions 3 --output-dir outputs/benchmark --dry-run
```

Remove `--dry-run` to execute. Omit `--scenarios` to run all five. The runner saves each completed session atomically and skips existing results when resumed.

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

</details>

## Citation

```bibtex
@inproceedings{tutorstress2027,
  title = {TutorStress: Stress-Testing LLM Teachers' Instructional Competence, Emotional Support, and Professional Boundaries with Dynamic At-Risk Students},
  author = {Zhang, Mingzi and Wang, Xiaolong and Zhang, Chaoli and Deng, Yuqiu and Wen, Qingsong},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year = {2027}
}
```
