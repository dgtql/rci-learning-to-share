# Learning to Share, Not to Reason

### What Recursive Collective Intelligence Teaches LLM Agent Groups

**Di Zhu**<sup>1</sup>, **Zihan Chen**<sup>1</sup>, **Lei Nico Zheng**<sup>2</sup>

<sup>1</sup> Stevens Institute of Technology &nbsp;·&nbsp; <sup>2</sup> University of Massachusetts Boston

[![arXiv](https://img.shields.io/badge/arXiv-2612.15369-b31b1b.svg)](https://arxiv.org/abs/2612.15369)
[![Code: MIT](https://img.shields.io/badge/code-MIT-blue.svg)](LICENSE)
[![Data: CC BY 4.0](https://img.shields.io/badge/data-CC%20BY%204.0-lightgrey.svg)](#license)
![Hardware](https://img.shields.io/badge/hardware-one%2016%20GB%20GPU-green.svg)

**Paper:** <https://arxiv.org/abs/2612.15369> &nbsp;|&nbsp; **Data:** [paper/data/](paper/data/) &nbsp;|&nbsp;
**Reproduce:** [four minutes, no GPU](#reproduce-every-number-no-gpu-about-four-minutes)

> **When a group of LLM agents trains on its own discussions, generation after generation, what does it learn?**
> **It learns to share. It does not learn to reason.**
> The recursion compounds the behaviour that its check rewards, and the base model's reasoning caps accuracy.

Recursive collective intelligence (RCI) is the collective counterpart of **recursive self-improvement**: a group of
LLM agents is trained on its own verified discussions, with no answer labels, and its accuracy rises on tasks where
the deciding facts are split over the members. This repository holds the code, data and results of a study that
opens that loop and measures what moves inside it. We rebuild the RCI chain of
[He et al. (2026)](https://arxiv.org/abs/2611.32606) with **Qwen3.5-4B and LoRA on one 16 GB consumer GPU**, run
four generations in two independent lineages, and track every private fact in **7,326 saved runs**.

![What RCI changes: sharing keeps improving, accuracy levels off, and training substitutes for redundancy](paper/figs/mechanism.png)

## Key findings

1. **Sharing improves in every generation, and accuracy levels off.** The share of runs in which every private fact
   is stated rises from 0 to 0.87 and 0.85. Accuracy jumps from 0.21 to about 0.80 in one generation and gains only
   0.03 in the next three.
2. **Reasoning does not move: one accuracy curve per lineage reproduces every generation within 0.03.** On
   HiddenBench an agent that has every fact available is right 0.84 to 0.89 of the time in every generation. RCI
   moves agents along that curve. With the curve fixed, accuracy is bounded by 0.86 to 0.87, below the 0.92 of one
   agent that is handed every fact (both on the 58 questions with four private facts), because a fact read in a
   discussion is worth less than a fact handed over.
3. **One generation of RCI is worth two extra copies of every fact.** Trained agents with one holder per fact match
   untrained agents with three. A two-step model of transmission and integration predicts accuracy at each level
   of redundancy: training makes facts arrive, and an arrived fact is used about four times in five.
4. **Recursion needs the group's latest output.** Continuing on the untrained model's output loses sharing and
   costs 0.10 to 0.14 in accuracy at the third generation.

For practitioners this suggests a division of labour: RCI for the communication failure, and a stronger base model,
a better presentation of shared facts, or a training signal that verifies their use for what remains.

### Results at a glance

Per-agent accuracy on HiddenBench (65 hidden-profile tasks written by other authors and never trained on). The two
values are the two lineages.

| | Untrained | Gen. 1 | Gen. 2 | Gen. 3 | Gen. 4 |
| --- | --- | --- | --- | --- | --- |
| Accuracy | .210 | .784 / .808 | .764 / .786 | .828 / .824 | .818 / .838 |
| Runs in which every private fact is stated | .000 | .619 / .592 | .677 / .704 | .788 / .785 | .873 / .850 |
| Accuracy of agents that have every fact available<sup>†</sup> | – | .856 / .889 | .845 / .851 | .890 / .866 | .861 / .877 |
| Tokens per run (thousands) | 31.9 | 50.5 / 66.3 | 26.4 / 27.1 | 25.4 / 26.1 | 24.2 / 24.2 |

<sup>†</sup> On the 58 questions with four private facts.

Over all 65 questions, one agent that is handed every fact scores .911, and one agent with only its own facts
scores .162.

He et al. show that accuracy rises over generations and that the rise belongs to the group. This study shows what
the rise consists of and where it stops.

## What is in this repository

| Path | Contents |
| --- | --- |
| [paper/data/](paper/data/) | Every number behind the paper as plain CSV: one row per run (7,326), per agent (29,304) and per set of training rows, plus text dumps of every statistic. See [docs/DATA.md](docs/DATA.md). |
| [paper/tables/](paper/tables/), [paper/figs/](paper/figs/) | All generated tables (indexed in [paper/tables/README.md](paper/tables/README.md)) and the five figures, with the figure scripts. |
| [analysis/](analysis/) | Scripts that turn the CSV files into every table and number, and the exporters that built the CSV files from the raw runs. |
| [training/](training/) | Single-GPU LoRA trainer, and the one patch to the official RCI code (the redundancy dial). |
| [setup/](setup/) | The commands of every experimental step: environments, task generation, harvest, training, evaluation. |
| [data/](data/) | The training and held-out tasks (SplitBench, written by Qwen3.5-4B), with admission records. |
| [huggingface/](huggingface/) | Model and dataset cards and a staging script for the Hugging Face Hub. The adapters and transcripts themselves are not in this repository. |

## Reproduce every number (no GPU, about four minutes)

```bash
git clone https://github.com/dgtql/rci-sharing.git
cd rci-sharing
pip install -r requirements.txt

python analysis/paper_tables.py     # accuracy and sharing by generation, stale-output control, redundancy dial
python analysis/paper_analysis.py   # decompositions, accuracy by available facts, the one-curve test
python analysis/paper_records.py    # every question, every generation step, held-out SplitBench
python analysis/paper_math.py       # agent-level split, integration rate, two-step model of the dial
python paper/figs/make_figure.py
python paper/figs/make_figures_more.py
```

This rewrites every file in `paper/tables/`, the `numbers*.txt` files in `paper/data/` and the figures from the
CSV files. Bootstrap intervals use a fixed seed, so tables and numbers are identical from run to run. The
`numbers*.txt` files hold the statistics behind the paper with four decimals (.828 appears as 0.8279), so search
them by model name, for example `qwen3.5-4b-g3-l0`.

Tested with Python 3.9, pandas 2.3, numpy 2.0 and matplotlib 3.9.

## Rerun the experiments (one 16 GB GPU, about 2.5 hours per generation)

The experiments run on the official RCI implementation, which is not copied here.

1. Clone the official code into `RCI-official/` at the repository root
   (<https://github.com/lixuan27/RCI-official>) and apply the patch:
   `git -C RCI-official apply ../training/redundant_profile.patch`.
2. Run the scripts in `setup/` in the order below, each as `bash setup/<script> [arguments]`. `setup/env.sh` holds
   the shared paths, relative to the repository root. The two Python environments are created under `/opt`, so run
   the scripts as root or give your user write access to `/opt/rci-venv` and `/opt/rci-train`.

| Step | Script | What it does |
| --- | --- | --- |
| Environment | `01_base_env.sh`, `02_serving_env.sh`, `03_train_env.sh` | system packages, the serving environment (vLLM) and the training environment |
| Downloads | `04_download.sh` | Qwen3.5-4B and HiddenBench |
| Baselines | `05_baselines.sh` | the untrained model: one agent with every fact, one agent with its own facts, the fact-forwarding tool |
| Tasks (optional) | `06_generate_tasks.sh` | generates new training tasks (with `FORCE=1`); the ones used in the paper are already in `data/` |
| Generation 1 | `07_gen1_rows.sh`, `08_gen1.sh` | the untrained group plays the training tasks; rows are built; generation 1 is trained and evaluated |
| Generation 2 | `09_gen2.sh` | harvest from generation 1, training, evaluation |
| Stale-output control | `10_gen2_control.sh`, `12_gen2_matched.sh` | generation 2's control, and generation 2 on a matched number of rows |
| Redundancy dial | `11_redundancy_dial.sh qwen3.5-4b qwen3.5-4b-g1-l0 qwen3.5-4b-g2-l0` | each private fact held by 2, 3 or 4 agents |
| Second lineage | `13_lineage.sh l1 1`, `14_lineage_control.sh l1 1` | generations 1 and 2 and the control, with new rows and training seed 1 |
| Generations 3 and 4 | `15_gen_n.sh LINEAGE SEED N` | for example `15_gen_n.sh l0 0 3`, then `15_gen_n.sh l0 0 4` |
| Control of generation 3 | `16_gen_n_control.sh LINEAGE SEED 3` | for example `16_gen_n_control.sh l0 0 3` |

`train_lora.sh` and `eval_free3.sh` are helpers called by the generation scripts, and `stop_all.sh` stops running
experiments and model servers. The generation scripts skip row building and training when their output exists.

The scripts were run on WSL2 (Ubuntu 24.04) with an RTX 4080 and vLLM 0.32, with two Python environments
(`/opt/rci-venv` for serving, `/opt/rci-train` for training). They document the commands behind the results and
are not a one-command pipeline: expect to adjust environment details on another machine.

The raw run records with full transcripts (about 2 GB) and the model weights are not part of this repository.
`analysis/export_runs.py` and `analysis/export_details.py` rebuild the CSV files from the raw records.

## Build on it

- **Measure sharing your own way.** `agents.csv` records, for each of 29,304 agent answers, how many private facts
  the agent held, how many were available to it before its last turn, and whether its answer at each turn was
  correct.
- **Test the ceiling on another model.** The decomposition needs only run records: accuracy is a sum over the number
  of facts available to an agent, so the sharing term and the reasoning term can be computed for any group.
- **Turn the redundancy dial.** The patch in `training/` adds a task profile that gives each private fact to *c* of
  the *n* agents, so the effect of any intervention can be stated as a number of extra copies of each fact.
- **Extend the chain.** `setup/15_gen_n.sh` trains generation N from generation N-1, for any N of 3 or more.

## Scope

The study covers one model family at one size, one discussion protocol, groups of four and hidden-profile tasks
(65 HiddenBench tasks and 31 held-out tasks). Contrasts between trained generations resolve differences of about
0.05. The paper's appendix lists the limits of the evidence and the experiments that would extend it.

## Citation

If you use this code or data, please cite:

```bibtex
@article{zhu2026learning,
  title   = {Learning to Share, Not to Reason: What Recursive Collective Intelligence Teaches {LLM} Agent Groups},
  author  = {Zhu, Di and Chen, Zihan and Zheng, Lei Nico},
  journal = {arXiv preprint arXiv:2612.15369},
  year    = {2026}
}
```

Please also cite the work this study builds on: He et al., *Recursive Collective Intelligence: Emergence on an
Equal-Budget Ladder in Multi-Agent LLM Systems* ([arXiv:2611.32606](https://arxiv.org/abs/2611.32606)), and
HiddenBench: Li, Naito and Shirado, *Systematic Failures in Collective Reasoning under Distributed Information in
Multi-Agent LLMs* (ICML 2026).

## License

Code: MIT (see [LICENSE](LICENSE)). Data files, generated tasks, tables and figures: CC BY 4.0. The official RCI
code and HiddenBench are separate MIT-licensed projects and are not redistributed here; Qwen3.5-4B is Apache-2.0.

**Keywords:** recursive collective intelligence, recursive self-improvement, multi-agent LLM systems, LLM agents,
collective intelligence, hidden profile, information sharing, multi-agent debate, self-training, LoRA.
