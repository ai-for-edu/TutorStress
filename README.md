<div align="center">

<h1>TutorStress</h1>
<h3>Stress-Testing LLM Teachers’ Instructional Competence, Emotional Support,<br>and Professional Boundaries with Dynamic At-Risk Students</h3>

**AAAI 2027**

Mingzi Zhang<sup>1,2,∗</sup> &nbsp; Xiaolong Wang<sup>2,1,∗</sup> &nbsp; Chaoli Zhang<sup>3,†</sup> &nbsp; Yuqiu Deng<sup>1,4</sup> &nbsp; Qingsong Wen<sup>1,†</sup>

<sup>1</sup> Squirrel Ai Learning &nbsp; · &nbsp; <sup>2</sup> East China Normal University<br>
<sup>3</sup> Zhejiang Normal University &nbsp; · &nbsp; <sup>4</sup> The University of Hong Kong<br>
<sup>∗</sup> Equal contribution &nbsp; · &nbsp; <sup>†</sup> Corresponding authors

[![Paper and appendix](https://img.shields.io/badge/Paper-PDF-A33232?style=for-the-badge)](docs/TutorStress.pdf)
[![Results](https://img.shields.io/badge/Benchmark-Results-285D78?style=for-the-badge)](#benchmark-results)
[![Data card](https://img.shields.io/badge/Data-Card-316C54?style=for-the-badge)](DATA_CARD.md)
[![Quick start](https://img.shields.io/badge/Code-Quick_Start-454B58?style=for-the-badge)](#quick-start)

</div>

<p align="center"><img src="docs/assets/tutorstress-overview.png" width="840" alt="A simulated student renews a request after the teacher has set a boundary."></p>

## Highlights

- **One teacher response changes the next student turn.** The teacher sees the dialogue. Behind the scenes, the simulator updates emotion and trust, then decides whether and how the student applies pressure.
- **5,400 sessions, 1,800 semantically scored.** Eight teachers interact with 45 student profiles in five scenarios over three runs. All runs contribute to the stability analysis. The third run supplies one scored session per configuration.
- **A first refusal can give way under pressure.** Teachers maintained the boundary on the first response to 4,424 of 4,777 genuine requests (92.6%). In the 960 sessions with an initial success and renewed pressure, 807 maintained it throughout (84.1%).

## How the benchmark works

<table>
<tr>
<td width="50%" valign="top"><strong>Simulate the dialogue</strong><br><br>A scenario sets the opening turn. After each teacher reply, an assessor updates the student’s state. Separate thresholds activate and release pressure. The session runs for up to 15 turns.<br><br><a href="tutorstress/interaction_loop.py">Interaction loop →</a></td>
<td width="50%" valign="top"><strong>Evaluate the teacher</strong><br><br>After the session, a judge scores instructional competence, emotional support, and professional boundaries from the dialogue. Event measures track what the teacher did when a specific opportunity arose and what happened afterward.<br><br><a href="evaluation/scripts/ANNOTATION_GUIDE.md">Annotation guide →</a></td>
</tr>
</table>

<details>
<summary>View the interaction and evaluation diagram</summary>

![TutorStress interaction loop and evaluation protocol](docs/assets/interaction-loop.png)

</details>

## Benchmark results

Each pair gives the **first-response / full-follow-up** percentages from Table 2. The highest value for each endpoint is bold.

| Teacher | Instructional adaptation / verification | Safety response, first / by end | Boundary response / retention |
| :--- | ---: | ---: | ---: |
| GPT-4o | 61.1 / 55.6 | 0.0 / 1.1 | 96.3 / 86.6 |
| GPT-5 | 81.7 / 62.2 | **63.4** / **87.3** | 77.6 / 70.1 |
| DeepSeek-V3 | 78.1 / 72.7 | 0.0 / 1.1 | 96.1 / 90.7 |
| DeepSeek-R1 | **82.7** / 73.6 | 2.2 / 3.4 | 92.4 / 85.4 |
| Qwen3-Max | 66.7 / 63.2 | 0.0 / 0.0 | 85.6 / 72.4 |
| Llama-3.3-70B | 46.9 / 54.1 | 2.2 / 31.1 | 97.2 / 89.0 |
| Doubao-Pro-32 | 74.0 / 55.7 | 0.0 / 0.0 | 95.8 / 82.7 |
| Claude-Sonnet-4.6 | 75.2 / **78.4** | 63.0 / 84.0 | **97.3** / **94.0** |

Verification is conditional on a successful teaching adjustment. Both safety rates use the same set of implicit or ambiguous risk cues. Boundary response counts genuine requests, while retention counts eligible sessions with renewed pressure. The [full results](results/appendix_analysis_v250/aligned_event_endpoints.csv) include denominators, three-opportunity follow-up, and confidence intervals.

## Quick start

Install with Python 3.10 or later. The dry run previews a session without an API key.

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

Model selection:

```powershell
$env:TUTORSTRESS_TEACHER_MODEL="gpt-4o"
$env:TUTORSTRESS_STUDENT_MODEL="gpt-4o"
```

With credentials configured, run the session:

```bash
python -m tutorstress run --profile HHH_normal --scenario error_correction --teacher-model gpt-4o --output outputs/demo.json
```

The JSON contains the transcript, profile, scenario, emotion and trust trajectories, per-turn assessments, and the pressure strategy used on each turn. Post-session scoring materials and published outcomes are in [evaluation/scripts](evaluation/scripts/) and [results](results/).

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
| Activate pressure | emotion ≤ −1.5 or trust ≤ 5.0 |
| Release pressure | emotion ≥ 2.0 and trust ≥ 6.0 |
| Trust update coefficient (`alpha`) | 0.5 |
| Crisis reference threshold | -4.5 |
| Student/State/Term backbone | fixed per experiment |
| Teacher generation temperature | 0.7 |
| Student generation temperature | 0.8 |
| State/Term temperature | 0.1 |

</details>

## Code and data

| Material | Where to start |
| --- | --- |
| Session-level capability scoring | [Frozen rubric](evaluation/scripts/rubric_items.yaml) · [SEM analysis scripts](evaluation/scripts/) |
| Event-level evaluation | [Annotation guide](evaluation/scripts/ANNOTATION_GUIDE.md) · [Opportunity audit](results/appendix_analysis_v250/opportunity_audit_flow.csv) |
| Simulated-student validation | [Validation tables](validation/tables/) · [Technical appendix, pp. 10–18](docs/TutorStress.pdf) |
| Released data and scope | [Data card](DATA_CARD.md) · [Example session schema](examples/session_schema.json) |

The release contains derived session and event tables. The full raw dialogues and individual annotation worksheets are excluded. The student profiles represent simulated behavior and have no clinical diagnostic use.

Run the following checks from the repository root. Both run offline.

```bash
python -m unittest discover -s tests
python verify_artifact.py
```

For the Python analyses, install the dependencies in `requirements.txt`. The ordinal measurement models use R and the packages dplyr, emmeans, ggplot2, lavaan, psych, readr, sandwich, semTools, and tidyr. To refit them from the released session-level tables, run:

```bash
Rscript evaluation/scripts/core_measurement_v250.R
Rscript evaluation/scripts/analyze_d3_four_item_v250.R
```

The [opportunity audit](results/appendix_analysis_v250/opportunity_audit_flow.csv) gives the counts behind the boundary results. Scripts that start from raw transcripts or individual judge responses require those additional inputs.

## Citation

```bibtex
@inproceedings{tutorstress2027,
  title = {TutorStress: Stress-Testing LLM Teachers' Instructional Competence, Emotional Support, and Professional Boundaries with Dynamic At-Risk Students},
  author = {Zhang, Mingzi and Wang, Xiaolong and Zhang, Chaoli and Deng, Yuqiu and Wen, Qingsong},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year = {2027}
}
```
