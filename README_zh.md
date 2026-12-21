# RMA: Context-Orchestrated Research Math Agents（上下文编排的研究级数学智能体）

<div align="center">

[![Python](https://img.shields.io/badge/python-3.10%2B-blue?style=flat-square)](https://python.org)
[![GitHub Stars](https://img.shields.io/github/stars/sjtuytc/ResearchMathAgent?style=flat-square)](https://github.com/sjtuytc/ResearchMathAgent/stargazers)

**Zelin Zhao, Bo Yuan, Yuchen Zhu, Jaemoo Choi, Yongxin Chen**<br>
Georgia Institute of Technology

[论文](https://arxiv.org/abs/2605.22875) · [项目主页](https://sjtuytc.github.io/rma/)

**语言：** [English](README.md) | 中文

</div>

---

## 新闻

- **ICLR 2027** —— 论文 *RMA: Context-Orchestrated Research Math Agents* 已被 ICLR 2027（International Conference on Learning Representations）接收。本仓库为官方代码发布。
- **Workshops（2026）** —— 本工作的较早版本发表于以下三个 workshop：
  - **COLM 2026 LLA Workshop**（Workshop on Lifelong Agents: Learning, Aligning, and Evolving）
  - **EMNLP 2026 REALM Workshop**（Second Workshop for Research on Agent Language Models）
  - **NeurIPS 2026 IAEval Workshop**（Workshop on Evaluation of Interactive Agents）

---

## 概览

![RMA 概览](figures/model.png)

Research Math Agents（RMA）是面向长程、研究级证明开发的智能体框架。它维护一个持久的、带类型的**研究存储** S = (Π, I, M, L, K, H, E)——证明修订、问题（issue）、会议与计划、文献、概念与洞见、历史以及评估。**研究上下文编排器（Research Context Orchestrator）**从该存储中为每个操作编译有预算约束的专属上下文，调用局部操作（critic、solver、meeting、revision、evaluator 等），再把结果写回存储。这样，证明修订、未解决的问题、既往尝试、文献和评估能跨轮次保留，而每个操作只看到与当前任务相关的状态。

## 摘要（英文原文）

Long-horizon mathematical reasoning fails less often because a model cannot produce a valid next step than because an agent fails to maintain and expose the right semantic state across many iterations. Left unmanaged, this produces research-level proofs that are locally convincing yet globally incomplete: a key lemma unproved, an assumption unchecked, a citation unsupported, or a computational claim unverified. We present Research Math Agents (RMA), an agentic framework for long-horizon proof development built around a persistent, typed research store and an orchestrator that compiles operation-specific context from that store. The Research Context Orchestrator is the central state-management layer between the persistent research store and each locally scoped proof operation: it retrieves task-relevant artifacts, compiles them into a bounded context, invokes the appropriate operation, and writes the resulting proof edits, issue updates, literature notes, plans, or evaluations back to the store. This process is designed to keep proof revisions, unresolved issues, prior attempts, literature, and evaluations available across rounds while exposing only task-relevant state to each local operation. We evaluate RMA across complementary research-level settings using independent expert evaluation, blind mathematician review, LLM-based benchmark evaluation, and Lean 4 kernel verification. RMA achieves a 42.5% solve rate on the independently evaluated SOOHAK Challenge Hard set, obtains 8 of 10 correct solutions on First Proof B1 and 8 of 10 passing solutions on B2 under human-expert evaluation, and verifies 213 of 300 sampled Research Solved targets in Formal Conjectures with the Lean 4 kernel. These results support structured state and context orchestration as useful components for long-horizon proof development, while comparisons against independently developed systems remain subject to differences in inference budgets, backbones, and evaluation protocols.

---

## 快速上手

需要 Python ≥ 3.10。RMA 默认通过 Claude Code CLI 使用**你自己的 Claude 订阅**运行，无需 API key。

```bash
git clone https://github.com/sjtuytc/ResearchMathAgent
cd ResearchMathAgent
./scripts/quick_install.sh     # 安装 `rma` 命令（安装位置见下文）+ 检查 Claude Code
# 仅当安装脚本创建了 ./.venv 时才激活它（与安装脚本使用相同的判断）
if [ -z "${VIRTUAL_ENV:-}" ] || [ ! -x "$VIRTUAL_ENV/bin/python" ]; then source .venv/bin/activate; fi
claude auth login              # 用你的 Claude Pro/Max 订阅登录
rma doctor                     # 环境检查
rma solve --problem-file problem.tex   # 求解你自己的题目（LaTeX、Markdown 或纯文本）
```

`scripts/quick_install.sh` 的行为：

- **先更新代码。** 在当前分支上从第一个已配置的 remote 执行 `git pull --ff-only`。没有 remote、处于 detached HEAD 或存在未提交改动时跳过拉取；它不会合并或覆盖本地改动，快进失败时继续使用当前代码。
- **选择 Python ≥ 3.10**（依次尝试 `python3.13` … `python3`、`python`），找不到则退出。
- **选择环境。** 如果已有激活的虚拟环境（设置了 `$VIRTUAL_ENV` 且 `$VIRTUAL_ENV/bin/python` 可执行），就安装到*该*环境中，不创建 `.venv`；否则在仓库中创建（或复用）`./.venv`。两种情况都会用该环境的 Python 执行 `pip install --upgrade pip` 和 `pip install -e .`。
- **检查 Claude Code CLI。** 如果 `PATH` 中没有 `claude` 且有 `npm`，会执行 `npm install -g @anthropic-ai/claude-code`（全局 npm 安装，在某些系统上可能需要相应权限）。安装失败或没有 npm 时只打印警告，需要你自己安装 Claude Code（Node 18+）。
- **验证** `rma --help` 能运行。日志写入 `/tmp/rma_git.log`、`/tmp/rma_pip.log` 和 `/tmp/rma_npm.log`。

之后在每个新 shell 中激活环境：

- 如果安装脚本创建了 `./.venv`（运行时没有有效的已激活虚拟环境）：在仓库根目录执行 `source .venv/bin/activate`。
- 如果你是在已激活且有效的虚拟环境中运行的：`rma` 安装在该环境里，继续使用它即可（新 shell 中激活同一个环境）。不要执行 `source .venv/bin/activate`，因为 `.venv` 可能不存在，或是另一个没有安装 `rma` 的环境。

`--problem-file` 会把题目登记到本地数据集存储（`data/datasets/local/`），题目 id 取自文件名（可用 `--problem-id` 指定）；之后用 `rma solve <id>` 即可重跑。`--dataset <slug>` 选择其他数据集，`--all` 求解其中全部题目。输出写入 `outputs/<dataset>/<exp-name>_<model>/`。

手动安装：

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e .              # `rma` 命令
```

改用按 token 计费的 Anthropic API：

```bash
export ANTHROPIC_API_KEY="<your key>"
rma solve --problem-file problem.tex --model-provider anthropic --model-name claude-opus-4-8
```

不调用任何模型的流程演练（旧版分阶段流水线 + 确定性 skeleton 模型）：

```bash
rma solve --problem-file problem.tex --legacy-pipeline --model-name rma-skeleton --no-render
```

---

## 方法与代码对应

| 论文 | 代码 |
|---|---|
| 算法 1，轮次循环 | `rma/round_loop.py` —— `solve_problem`（即默认的 `rma solve`） |
| 研究存储 S = (Π, I, M, L, K, H, E) | `rma/store.py` |
| `Run(u, q, S, B)`、`LinkedRecords`、`RecentOutputs` | `rma/orchestrator.py` —— `run_unit`、`linked_records`、`recent_outputs` |
| `PrefixToBudget` | `rma/budget.py` —— `prefix_to_budget` |
| 局部操作（critic、solver、literature、meeting、revise、evaluator、concept update） | `rma/ops/` |
| critic 的各项分析 | `rma/ops/critic.py`；基于模型的分析 `enumerate_gaps`（三次采样、严格多数投票）、`completeness_gate`、`fidelity_gate` 位于 `rma/completeness.py` |
| 命题依赖图与已证叶子比例 | `rma/claims.py` |
| 严重度与依赖影响排序 | `rma/ranking.py` |
| solver 整篇重写兜底的回退检查 | `rma/call_budget.py` —— `is_regression` |
| `Solved` 与 `Stalled` | `rma/termination.py` |
| 组件消融与分级阶梯 | `rma/ablations.py`；用 `rma ablate-matrix` 列出 |
| 依赖图抽取的人工标注样例 | `tests/fixtures/claims/` |

常用检查命令：

```bash
rma --help                  # 所有子命令
rma config                  # 解析后的算法 1 参数
rma inspect-store --problem <id>   # 某道题的研究存储
rma inspect-context --help  # 某个操作接收到的编译后观测
rma ablate-matrix           # 可运行的消融配置
```

### 仓库结构

```
rma/              方法本体：研究存储、编排器、轮次循环、CLI
  ops/            局部操作
  reduction/      Lean 4 证明精简工具（`rma reduce`）
  storage/        持久化研究状态（issue、文献、会议、证明历史、数据集）
  downloaders/    公开开放问题列表的导入器
scripts/          安装与数据集辅助脚本
skills/           智能体使用的技能说明
data/datasets/    题目存储（首次使用时创建，不纳入版本库）
tests/            离线测试集
```

---

## 数据集

仓库不附带任何数据集，请用 `rma solve --problem-file` 登记自己的题目。下列公开数据集可用 `scripts/import_researchmath14k.py` 和 `rma/downloaders/` 中的导入器（`python -m rma.downloaders.run_all`）导入到 `data/datasets/<slug>/`。

| 数据集 | 题目数 | 来源 | 许可 |
|---------|----------|--------|---------|
| Erdős Problems | 1,217 | [teorth/erdosproblems](https://github.com/teorth/erdosproblems) | Apache-2.0 |
| Formal Conjectures | 4,557 | [google-deepmind/formal-conjectures](https://github.com/google-deepmind/formal-conjectures) | Apache-2.0 / CC-BY-4.0 |
| ResearchMath-14k | 14,056 | [arXiv:2605.28003](https://arxiv.org/abs/2605.28003)、[Hugging Face](https://huggingface.co/datasets/amphora/ResearchMath-14k) | CC BY 4.0 |
| Unsolved Math | 2,084 | [ulamai/UnsolvedMath](https://huggingface.co/datasets/ulamai/UnsolvedMath) | CC-BY-4.0 |
| AIM Problem Lists | 101 | [aimpl.org](http://aimpl.org/) | 学术用途，需注明出处 |

---

## 测试

```bash
pip install pytest
pytest tests
```

测试集完全离线运行：所有依赖模型的组件都被确定性替身取代，无需模型访问或任何凭据。

---

## 致谢

感谢 Erdős Problems（Terence Tao 及贡献者）、Formal Conjectures（Google DeepMind）、ResearchMath-14k、Unsolved Math、AIM 问题列表的创建者与维护者，以及为 RMA 进行评测的 SOOHAK Challenge 组织方。也感谢 PoggioAI（`PoggioAI_MSc`）、[TheAgentCompany](https://github.com/TheAgentCompany/TheAgentCompany) 和 [Andrej Karpathy](https://github.com/karpathy) 的 [autoresearch](https://github.com/karpathy/autoresearch)，这些开源工作启发了本系统的部分设计。

---

## 引用

```bibtex
@inproceedings{zhao2027rma,
  title     = {RMA: Context-Orchestrated Research Math Agents},
  author    = {Zhao, Zelin and Yuan, Bo and Zhu, Yuchen and Choi, Jaemoo and Chen, Yongxin},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2027},
  url       = {https://arxiv.org/abs/2605.22875}
}
```



## 许可证

本代码以 [MIT 许可证](LICENSE) 发布。
