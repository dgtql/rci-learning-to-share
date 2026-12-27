# Data files

Everything in `paper/data/` is plain CSV or text. The unit of the paper's statistics is the question, unless a
table is pooled over runs or agents: a question is averaged over its seeds first, standard errors are over
questions, and differences are paired by question.

| File | Rows | What a row is |
| --- | --- | --- |
| `runs.csv` | 7,326 | one evaluation run (one question, one seed, one model) |
| `agents.csv` | 29,304 | one agent in one run (four per run) |
| `rounds.csv` | 7,326 | one run: private facts stated after each round |
| `training.csv` | 10 | one set of training rows: where its turns came from and how many passed the check |
| `train_loss.csv` | 377 | one logged training step (13 trained models, 29 logged steps each) |
| `harvest.csv` | 18 | one set of group runs on the training tasks |
| `numbers.txt`, `numbers_analysis.txt`, `numbers_records.txt`, `numbers_math.txt` | – | the statistics behind the paper, with standard errors where they apply |

The four `numbers*.txt` files are written by `analysis/paper_tables.py`, `paper_analysis.py`, `paper_records.py` and
`paper_math.py`, in that order. [paper/tables/README.md](../paper/tables/README.md) lists the generated tables.

## Model names

`qwen3.5-4b` is the untrained model. `-g{N}-l{0,1}` is generation N of lineage 1 or 2. `-ctrl-l*` is the
stale-output control of generation 2, `-ctrl3-l*` that of generation 3. `-g2m-l0` is generation 2 trained on 669
rows (the number the control has). That makes 14 models: the untrained one and 13 trained ones.

## `runs.csv`

| Column | Meaning |
| --- | --- |
| `source` | `chain` (generations and controls), `dial` (redundancy dial, 2-4 holders per fact), `baseline_full_info` (independent agents given every fact), `baseline_pool` (independent agents with their own facts), `baseline_ff` (untrained group with the fact-forwarding tool, 2 rounds) |
| `model` | served name, see above |
| `system` | `base` (untrained), `self` (trained on its parent's turns), `stale` (stale-output control), `self-matched` (`-g2m-l0`) |
| `generation` | 0 to 4; a control carries the generation it is a control of (2 or 3) |
| `lineage` | 1 or 2; empty for the untrained model |
| `benchmark` | `hiddenbench` or `splitbench_heldout` |
| `protocol` | `debate_r3` (free three-round discussion; `chain` and `dial`), `independent` (no discussion; `baseline_full_info` and `baseline_pool`), `debate_r2_forward_facts` (`baseline_ff`) |
| `profile` | how the private facts are allocated: `hidden` (one holder per fact), `redundant` (the dial), `full` (every agent holds every fact) |
| `copies` | agents holding each private fact: 1 for `hidden`, 2-4 for the dial, 4 for `full` |
| `seed` | 6-9 for `chain`, 6-7 for `dial`, 0-3 for the three baselines |
| `question` | task id: `hb_01` to `hb_65` on HiddenBench, `hb_1006` to `hb_1195` on held-out SplitBench |
| `n_facts` | number of private facts of the task |
| `acc` | mean over the four agents of final-answer correctness (the paper's accuracy) |
| `n_right`, `any`, `majority` | number of correct agents; any agent correct; the most frequent answer is correct (a tie counts as wrong) |
| `herd_wrong` | 1 if all four agents give the same wrong answer |
| `facts_stated`, `all_stated` | share of private facts written word for word by some agent; 1 if all of them |
| `facts_stated_soft`, `all_stated_soft` | the same when one agent turn holds at least 80% of the fact's words of four or more letters |
| `acc_step1`, `acc_step2` | per-agent accuracy of the answer submitted at the second and third turn (no answer counts as wrong); empty for the `independent` runs; 0 for a `baseline_ff` run that has no third turn |
| `prompt_tokens`, `completion_tokens`, `total_tokens` | per run, all agents |
| `per_agent`, `preds` | the four agents' scores and normalised answers, separated by `\|` |

An answer is scored by exact match with the task's `correct_answer` after lower-casing and removal of punctuation.

## `agents.csv`

The key columns `source`, `model`, `system`, `generation`, `lineage`, `benchmark`, `copies`, `seed`, `question` and
`n_facts` are as in `runs.csv`. Then:

| Column | Meaning |
| --- | --- |
| `seat` | 0-3 |
| `correct`, `pred` | final answer correct; the final answer. The final answer is the last one the agent submitted |
| `confidence` | the confidence submitted with the final answer: 0, 0.2, 0.4, 0.6 or 0.8 |
| `own` | private facts given to this agent |
| `avail`, `avail_soft` | private facts available before the agent's last turn: its own plus those written by other agents in earlier rounds (word for word; tolerant) |
| `own_stated_turn1`, `own_stated_any` | the agent wrote every one of its private facts in its first turn / in any turn (empty if it holds none) |
| `answer_turn1` | the first turn already submits an answer |
| `correct_turn1..3` | the answer submitted at that turn is correct; 0 if the agent submitted no answer at that turn; empty if the run did not reach that turn |
| `completion_tokens_turn1..3` | completion tokens of the agent's first, second and third model call; empty if there was none. Run totals also count further calls |

## `rounds.csv`

Key columns as in `agents.csv`, then `facts_after_round{1,2,3}` and `..._soft` (share of private facts written by
some agent up to that round; empty if the run did not reach that round), `facts_missing` (number never written) and
`acc`.

## `training.csv`

One row per set of training rows. The 13 trained models use 10 sets: the stale-output controls of generations 2 and
3 share the set `control_l*` of their lineage, and `-g2m-l0` is trained on 669 rows drawn from `G2_l0`.

| Column | Meaning |
| --- | --- |
| `rows_file` | name of the set: `G1_l0` to `G4_l1`, `control_l0`, `control_l1` |
| `generation`, `lineage` | `G1` to `G4` or `control`; lineage 1 or 2 |
| `sampled_from` | model that wrote the turns |
| `contexts` | first-turn contexts on the training tasks (788 = 197 tasks × 4 seats) |
| `first_turns_sampled`, `first_turns_pass`, `pass_rate` | first turns written, four per context; those that pass the protocol check; their share |
| `first_turn_rows`, `answer_rows`, `rows` | training rows built from first turns, from answer submissions, and their sum |
| `trained_tokens_first_turn`, `trained_tokens_answer` | tokens that enter the loss |

## `train_loss.csv` and `harvest.csv`

- `train_loss.csv`: `model`, `step`, `nll` (single-batch loss), `lr`, `elapsed_s`.
- `harvest.csv`: `log` (which model played which task set), `runs` (number of runs) and `any_right` (share of runs in
  which at least one agent is right). A harvest is the set of discussions a model holds on the training tasks, from
  which the next generation's rows are built. The log of generation 3, lineage 1, on the hidden-profile tasks
  covers 134 of its 156 runs.

## Generated tasks (`data/`)

`data/splitbench` holds the hidden-profile tasks written by Qwen3.5-4B with the SplitBench generator of the official
RCI code: `train/` (78 tasks), `heldout/` (31 tasks) and `admission/` (the admission record: 109 of 197 candidates
admitted). `data/splitbench_control` holds the companion tasks, in which the shared facts favour the correct option:
119 training tasks, 46 held-out tasks that no experiment uses, and the admission record (165 of 194 candidates).
Tasks have 4, 6 or 8 private facts.

| File | Contents |
| --- | --- |
| `benchmark.json` | list of tasks: `id`, `name`, `description`, `possible_answers` (three options), `correct_answer`, `shared_information`, `hidden_information` (the private facts), `control` (true for companion tasks), `domain`, `novelty` and `draw_i` (generator fields), `full_answer` (the answer of independent agents that are given every fact) and `full_agree` (the share of those agents that give it) |
| `admission/benchmark.json` | every admitted task, with the writer's `writer_answer`, `decoy` and `explanation`, and `matches_writer` |
| `writer_key.json` | by task id, the writer's answer, decoy and explanation |
| `admission/ADMIT.json` | number of candidates, number admitted, and the reasons for dropping the others |

In `train/` and `heldout/`, `correct_answer` is `full_answer`, the answer on which the fully informed agents agree.
In `admission/benchmark.json`, `correct_answer` is the writer's answer, which differs from `full_answer` for four
tasks of each set. The writer's answer is also kept in `writer_key.json`.

All tasks are fictional and were written by a language model. Names of people and organisations are invented or
used fictitiously, and statements about them are not factual.

HiddenBench itself is not included; `setup/04_download.sh` fetches it with the official RCI code. The `pred` and
`preds` columns contain what the agents submitted: HiddenBench option names and, in a few rows, free text or
passages of the task text. HiddenBench is MIT-licensed (Li et al.).
