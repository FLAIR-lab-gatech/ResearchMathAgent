<p align="center"><img src="figures/rma-wordmark.png" alt="RMA" width="320"></p>

<h1 align="center">RMA: Context-Orchestrated<br>Research Math Agents</h1>

<div align="center">

<p><strong>An agentic framework for long-horizon, research-level proof development</strong></p>


[![Python](https://img.shields.io/badge/python-3.10%2B-blue?style=flat-square)](https://python.org)
[![GitHub Stars](https://img.shields.io/github/stars/sjtuytc/ResearchMathAgent?style=flat-square)](https://github.com/sjtuytc/ResearchMathAgent/stargazers)

[Zelin Zhao](https://openreview.net/profile?id=~Zelin_Zhao1) · [Bo Yuan](https://openreview.net/profile?id=~Bo_Yuan8) · [Yuchen Zhu](https://openreview.net/profile?id=~Yuchen_Zhu3) · [Jaemoo Choi](https://openreview.net/profile?id=~Jaemoo_Choi1) · [Yongxin Chen](https://openreview.net/profile?id=~Yongxin_Chen1)<br>
Georgia Institute of Technology

[📄 Paper](https://arxiv.org/abs/2605.22875) · [🌐 Project page](https://sjtuytc.github.io/rma/) · [🚀 Quickstart](#quickstart)

**Language:** English | [中文](README_zh.md)

</div>

## News

- 🎉 **ICLR 2027** — *RMA: Context-Orchestrated Research Math Agents* has been accepted to the International Conference on Learning Representations (ICLR 2027). This repository is the official code release.
- 📌 **Workshops (2026)** — earlier versions of this work appeared at three workshops:
  - **COLM 2026 LLA Workshop** — Workshop on Lifelong Agents: Learning, Aligning, and Evolving
  - **EMNLP 2026 REALM Workshop** — Second Workshop for Research on Agent Language Models
  - **NeurIPS 2026 IAEval Workshop** — Workshop on Evaluation of Interactive Agents



## Overview

![RMA overview](figures/model.png)

Research Math Agents (RMA) is an agentic framework for long-horizon, research-level proof development. It keeps a persistent, typed **research store** S = (Π, I, M, L, K, H, E) — proof revisions, issues, meetings and plans, literature, concepts and insights, history, and evaluations. A **Research Context Orchestrator** compiles operation-specific, budgeted context from that store, invokes a locally scoped operation (critic, solver, meeting, revision, evaluator, …), and writes the result back, so that proof revisions, unresolved issues, prior attempts, literature and evaluations stay available across rounds while each operation only sees task-relevant state.

## Abstract

Long-horizon mathematical reasoning fails less often because a model cannot produce a valid next step than because an agent fails to maintain and expose the right semantic state across many iterations. Left unmanaged, this produces research-level proofs that are locally convincing yet globally incomplete: a key lemma unproved, an assumption unchecked, a citation unsupported, or a computational claim unverified. We present Research Math Agents (RMA), an agentic framework for long-horizon proof development built around a persistent, typed research store and an orchestrator that compiles operation-specific context from that store. The Research Context Orchestrator is the central state-management layer between the persistent research store and each locally scoped proof operation: it retrieves task-relevant artifacts, compiles them into a bounded context, invokes the appropriate operation, and writes the resulting proof edits, issue updates, literature notes, plans, or evaluations back to the store. This process is designed to keep proof revisions, unresolved issues, prior attempts, literature, and evaluations available across rounds while exposing only task-relevant state to each local operation. We evaluate RMA across complementary research-level settings using independent expert evaluation, blind mathematician review, LLM-based benchmark evaluation, and Lean 4 kernel verification. RMA achieves a 42.5% solve rate on the independently evaluated SOOHAK Challenge Hard set, obtains 8 of 10 correct solutions on First Proof B1 and 8 of 10 passing solutions on B2 under human-expert evaluation, and verifies 213 of 300 sampled Research Solved targets in Formal Conjectures with the Lean 4 kernel. These results support structured state and context orchestration as useful components for long-horizon proof development, while comparisons against independently developed systems remain subject to differences in inference budgets, backbones, and evaluation protocols.



## Quickstart

Requires Python ≥ 3.10. RMA runs on **your own Claude subscription** through the Claude Code CLI by default — no API key needed.

```bash
git clone https://github.com/sjtuytc/ResearchMathAgent
cd ResearchMathAgent
./scripts/quick_install.sh     # installs the `rma` CLI (see below for where) + checks Claude Code
# activate ./.venv only if the installer created it (same check the installer uses)
if [ -z "${VIRTUAL_ENV:-}" ] || [ ! -x "$VIRTUAL_ENV/bin/python" ]; then source .venv/bin/activate; fi
claude auth login              # sign in with your Claude Pro/Max subscription
rma doctor                     # environment check
rma solve --problem-file problem.tex   # solve your own problem (LaTeX, Markdown or plain text)
```

What `scripts/quick_install.sh` does:

- **Updates the checkout first.** It runs `git pull --ff-only` from the first configured remote on the current branch. It skips the pull when there is no remote, on a detached HEAD, or when there are uncommitted changes, and it never merges or overwrites local work; if the fast-forward fails it continues with the current checkout.
- **Picks a Python ≥ 3.10** (trying `python3.13` … `python3`, `python`) and stops if none is found.
- **Chooses the environment.** If a virtualenv is already active (`$VIRTUAL_ENV` is set and `$VIRTUAL_ENV/bin/python` is executable), it installs into *that* environment and does not create `.venv`. Otherwise it creates (or reuses) `./.venv` in the repository. Either way it runs `pip install --upgrade pip` and `pip install -e .` with that environment's Python.
- **Checks for the Claude Code CLI.** If `claude` is not on your `PATH` and `npm` is available, it runs `npm install -g @anthropic-ai/claude-code`, a global npm install that may need permissions on your system. If that fails, or npm is missing, it only prints a warning and you install Claude Code yourself (Node 18+).
- **Verifies** that `rma --help` runs. Logs go to `/tmp/rma_git.log`, `/tmp/rma_pip.log` and `/tmp/rma_npm.log`.

Activating the environment afterwards, in each new shell:

- If the installer created `./.venv` (no valid virtualenv was active when you ran it): `source .venv/bin/activate` from the repository root.
- If you ran it inside an already active, valid virtualenv: `rma` is installed in that environment, so keep using it (activate the same environment in new shells). Do not `source .venv/bin/activate`, since `.venv` may not exist or may be a different environment without `rma`.

`--problem-file` registers the statement in the local dataset store (`data/datasets/local/`) under an id taken from the file name (override with `--problem-id`); afterwards `rma solve <id>` re-runs it. `--dataset <slug>` selects another store dataset and `--all` solves every problem in it. Outputs are written to `outputs/<dataset>/<exp-name>_<model>/`.

Manual installation:

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e .              # the `rma` command
```

To use the pay-per-token Anthropic API instead of the subscription:

```bash
export ANTHROPIC_API_KEY="<your key>"
rma solve --problem-file problem.tex --model-provider anthropic --model-name claude-opus-4-8
```

Pipeline dry run without any model calls (legacy staged pipeline with the deterministic skeleton model):

```bash
rma solve --problem-file problem.tex --legacy-pipeline --model-name rma-skeleton --no-render
```



## Where the method lives

| Paper | Code |
|---|---|
| Algorithm 1, the round loop | `rma/round_loop.py` — `solve_problem` (the default `rma solve`) |
| Research store S = (Π, I, M, L, K, H, E) | `rma/store.py` |
| `Run(u, q, S, B)`, `LinkedRecords`, `RecentOutputs` | `rma/orchestrator.py` — `run_unit`, `linked_records`, `recent_outputs` |
| `PrefixToBudget` | `rma/budget.py` — `prefix_to_budget` |
| Local operations (critic, solver, literature, meeting, revise, evaluator, concept update) | `rma/ops/` |
| The critic's analyses | `rma/ops/critic.py`; model-backed analyses `enumerate_gaps` (three samples, strict majority vote), `completeness_gate`, `fidelity_gate` in `rma/completeness.py` |
| Claim-dependency graph and proved-leaf fraction | `rma/claims.py` |
| Severity and dependency-impact ranking | `rma/ranking.py` |
| Regression check on the solver's rewrite fallback | `rma/call_budget.py` — `is_regression` |
| `Solved` and `Stalled` | `rma/termination.py` |
| Component ablations and graded ladders | `rma/ablations.py`; list them with `rma ablate-matrix` |
| Hand-labeled fixtures for dependency-graph extraction | `tests/fixtures/claims/` |

Useful inspection commands:

```bash
rma --help                  # all subcommands
rma config                  # resolved Algorithm 1 parameters
rma inspect-store --problem <id>   # the research store for one problem
rma inspect-context --help  # the compiled observation an operation receives
rma ablate-matrix           # the runnable ablation configurations
```

### Repository layout

```
rma/              the method: research store, orchestrator, round loop, CLI
  ops/            local operations
  reduction/      Lean 4 proof reduction tooling (`rma reduce`)
  storage/        persistent research state (issues, literature, meetings, proof history, datasets)
  downloaders/    importers for public open-problem lists
scripts/          install and dataset helper scripts
skills/           skill instructions used by the agents
data/datasets/    problem store (created on first use; not versioned)
tests/            offline test suite
```



## Datasets

No dataset ships with the repository; register your own problems with `rma solve --problem-file`. The public collections below can be imported into `data/datasets/<slug>/` with `scripts/import_researchmath14k.py` and the importers in `rma/downloaders/` (`python -m rma.downloaders.run_all`).

| Dataset | Problems | Source | License |
|---------|----------|--------|---------|
| Erdős Problems | 1,217 | [teorth/erdosproblems](https://github.com/teorth/erdosproblems) | Apache-2.0 |
| Formal Conjectures | 4,557 | [google-deepmind/formal-conjectures](https://github.com/google-deepmind/formal-conjectures) | Apache-2.0 / CC-BY-4.0 |
| ResearchMath-14k | 14,056 | [arXiv:2605.28003](https://arxiv.org/abs/2605.28003), [Hugging Face](https://huggingface.co/datasets/amphora/ResearchMath-14k) | CC BY 4.0 |
| Unsolved Math | 2,084 | [ulamai/UnsolvedMath](https://huggingface.co/datasets/ulamai/UnsolvedMath) | CC-BY-4.0 |
| AIM Problem Lists | 101 | [aimpl.org](http://aimpl.org/) | Academic, attribution required |



## Tests

```bash
pip install pytest
pytest tests
```

The suite runs fully offline: every model-backed component is replaced by a deterministic stand-in, so it needs no model access or credentials.



## Acknowledgements

This work was supported by the National Science Foundation under grant 2409016. The authors acknowledge the National Artificial Intelligence Research Resource (NAIRR) Pilot and the computing resources it provided for contributing to this research. This research was supported by the National Science Foundation through the ACCESS program and AWS through the CloudBank project, which is supported by National Science Foundation grant #1925001.

We thank the creators and maintainers of Erdős Problems (Terence Tao and contributors), Formal Conjectures (Google DeepMind), ResearchMath-14k, Unsolved Math, the AIM problem lists, and the SOOHAK Challenge organizers for evaluating RMA. We also thank PoggioAI (`PoggioAI_MSc`), [TheAgentCompany](https://github.com/TheAgentCompany/TheAgentCompany) and [Andrej Karpathy](https://github.com/karpathy)'s [autoresearch](https://github.com/karpathy/autoresearch) for open-source work that inspired parts of this system.



## Citation

```bibtex
@inproceedings{zhao2027rma,
  title     = {RMA: Context-Orchestrated Research Math Agents},
  author    = {Zhao, Zelin and Yuan, Bo and Zhu, Yuchen and Choi, Jaemoo and Chen, Yongxin},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2027},
  url       = {https://arxiv.org/abs/2605.22875}
}
```



## License

This code is released under the [MIT License](LICENSE).
