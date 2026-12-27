# Generated tables

Each `.tex` file holds the rows of one table (no header, no caption), as written by the analysis scripts. The list
below gives the table of the paper ([arXiv:2612.15369v1](https://arxiv.org/abs/2612.15369v1)) that each file fills and
its columns from left to right. Rows are labelled inside the files. In cells with two values separated by `/`, the
first is lineage 1 and the second lineage 2 (except in `x_training.tex`, where such a cell is passed / sampled).
`x ± y` is a mean and its standard error over questions.

The prefix shows the script: no prefix `analysis/paper_tables.py`, `x_` `analysis/paper_analysis.py`,
`y_` `analysis/paper_records.py`, `z_` `analysis/paper_math.py`.

## Main text

| File | Table | Content | Columns |
| --- | --- | --- | --- |
| `x_training.tex` | 1 | Training records of every trained model | model that wrote the turns; first turns passed / sampled; pass rate; first-turn rows; answer rows; trained tokens (k); loss at start; loss at end |
| `chain_hiddenbench.tex` | 2 | HiddenBench by generation, with the two single-agent references | accuracy; plurality; any agent correct; runs with every private fact stated; tokens per run (k) |
| `integration.tex` | 3 | Accuracy in runs with and without every fact stated | for each lineage: share of runs with every fact stated; accuracy in those runs; accuracy in the other runs; single informed agent on the same questions; gap (an empty column separates the lineages) |
| `x_shift.tex` | 4 | Exact split of the change in accuracy from generation 1 to 4 | for each lineage: value; 95% interval |
| `x_reweight.tex` | 5 | One accuracy curve per lineage against every model | share of agents with every fact available; their accuracy; observed accuracy; predicted accuracy; observed minus predicted; 95% interval |
| `dial.tex` | 6 | Redundancy dial: accuracy, and trained minus untrained | 1, 2, 3, 4 agents holding each private fact |
| `z_model.tex` | 7 | Data and the two models of the dial | 1, 2, 3, 4 agents holding each private fact |
| `stale.tex` | 8 | Generation minus its stale-output control | lineage 1: accuracy, shared; lineage 2: accuracy, shared |

## Appendix

| File | Table | Content | Columns |
| --- | --- | --- | --- |
| `x_full_hb.tex` | 10 | HiddenBench, every model | runs; accuracy; plurality; any; shared; shared (tolerant); same wrong answer; tokens (k) |
| `x_full_sb.tex` | 11 | Held-out SplitBench, every model | as `x_full_hb.tex` |
| `chain_splitbench.tex` | 12 | Held-out SplitBench by generation | as `chain_hiddenbench.tex` |
| `x_seeds.tex` | 13 | HiddenBench by evaluation seed | accuracy for seeds 6, 7, 8, 9; standard deviation over seeds; shared for seeds 6, 7, 8, 9 |
| `x_rounds.tex` | 14 | HiddenBench by round | first turns stating every own fact; first turns with an answer; facts stated after rounds 1, 2, 3; accuracy at turns 1, 2, 3; tokens written at turns 1, 2, 3 |
| `outcomes.tex` | 15 | Outcomes of a run | share of runs with 4, 3, 2, 1, 0 correct agents; same wrong answer; accuracy at turns 2 and 3 |
| `soft.tex` | 16 | Sharing under the two criteria | word for word: facts, all facts; tolerant: facts, all facts; prompt tokens (k); completion tokens (k) |
| `x_decomposition.tex` | 17 | Run-level split for every pair of generations | change in accuracy; sharing term; its 95% interval; use of shared facts; incomplete runs |
| `z_agentshift.tex` | 18 | Agent-level split into sharing and reasoning | change in accuracy; sharing term; 95% interval; reasoning term; 95% interval |
| `x_missing.tex` | 19 | Runs by number of private facts never stated | none missing: share of runs, accuracy; one: share, accuracy; two or more: share, accuracy |
| `x_dose.tex` | 20 | Accuracy by number of private facts available to the agent | 1, 2, 3, 4 facts (number of agents in parentheses); share of agents with all four |
| `y_pm.tex` | 21 | Distribution of available facts | word for word: 1, 2, 3, 4, mean; tolerant: 1, 2, 3, 4, mean |
| `y_dose_soft.tex` | 22 | Accuracy by available facts, tolerant criterion | 2, 3, 4 facts (number of agents in parentheses) |
| `z_qlevel.tex` | 23 | Question mix and held-out prediction | share of agents with every fact available; their accuracy pooled; by question; difference; questions; observed minus predicted; 95% interval |
| `x_confidence.tex` | 24 | Stated confidence of final answers | mean confidence when right; when wrong; share with confidence of at least .8; accuracy at or above .8; accuracy below .8 |
| `x_nfacts.tex` | 25 | HiddenBench by number of private facts and by seat | accuracy with 4, 3 facts; shared with 4, 3 facts; 3-fact questions: agents with a fact, the agent without; 4-fact questions: accuracy of seats 1 to 4 |
| `x_questions.tex` | 26 | Easy and hard questions | for each lineage: questions with accuracy of at least .9; of at most .25; correlation with the single informed agent; last column: correlation between lineages |
| `y_perq_a.tex`, `y_perq_b.tex` | 27, 28 | Every HiddenBench question | item; private facts; one agent with every fact; one agent with its own facts; untrained group; generations 1 to 4; stale control of generation 3; shared at generation 4 |
| `y_wrong.tex` | 29 | Wrong final answers | wrong answers; answers on the decoy; of the wrong answers: decoy, other option, no answer |
| `x_dial_more.tex` | 30 | Redundancy dial, further measures | plurality, shared, shared (tolerant) and tokens (k), each for 1, 2, 3, 4 holders |
| `y_dialpairs.tex` | 31 | Trained agents with one holder minus other groups | untrained agents with 1, 2, 3, 4 holders; the same model with 4 holders |
| `y_dialseeds.tex` | 32 | Redundancy dial by seed | accuracy for 1, 2, 3, 4 holders; shared for 1, 2, 3, 4 holders |
| `y_arrival.tex` | 33 | Arrival of private facts under redundancy | each for 1, 2, 3 holders: arrival word for word; arrival tolerant; agents with all four facts; their accuracy |
| `z_eta.tex` | 34 | Integration rate of every model | accuracy observed; accuracy if a fact read equalled a fact held; difference; integration rate; 95% interval; accuracy with all four facts in the model; observed |
| `y_steps.tex` | 35 | Each generation minus its parent | accuracy; plurality; any; shared; shared (tolerant); tokens (k) |
| `y_stale_full.tex` | 36 | Own output against stale output, levels | parent; own output; stale output; own minus stale; own minus parent; stale minus parent |
| `y_matched.tex` | 37 | Generation 2 on a matched number of rows | generation 1; generation 2 on all rows; generation 2 on 669 rows; control; matched minus control; matched minus full |
| `y_sb_rounds.tex` | 38 | Held-out SplitBench by round | as `x_rounds.tex` |
| `y_sb_k.tex` | 39 | Held-out SplitBench by number of private facts | each for 4, 6, 8 facts: accuracy; runs with every fact stated; share of facts stated |
| `y_sb_terms.tex` | 40 | Run-level terms on held-out SplitBench | accuracy; share of runs with every fact stated; accuracy in those runs; accuracy in the other runs; number of runs with a fact missing |
| `y_harvest.tex` | 42 | Harvest runs on the training tasks | hidden-profile tasks: runs, share with some agent right; companion tasks: runs, share with some agent right |

`x_model.tex` holds the one-parameter transmission model alone (rows: data and model for generations 1 and 2; columns:
1, 2, 3, 4 holders). The paper reports this model in Table 7 next to the two-step model.

Tables 9, 41 and 43 of the paper (notation, task generation and hyperparameters) are not generated from the data.
