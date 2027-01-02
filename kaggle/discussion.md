# [Private {RANK}] Honest nested stack over the public OOF banks: what held up on the private LB

<!--
DRAFT. Fill before posting:
- {RANK}: final private rank.
- {SELECTED}: the two submissions selected for final scoring, as shown on the submissions page.
The rank must be attributed to the selected submission with the higher private score (see "Final selection").
-->

Thanks to everyone who shared OOF banks and notebooks in this competition: most of my score is built on them.
This is a short write-up of my approach and of what the private leaderboard said about it.

## Final selection and where the rank comes from

I selected {SELECTED}. Private scores of my main candidates:

| submission | what it is | CV | public | private |
|---|---|---|---|---|
| `stack_v5_lr` | nested logistic stack over 493 OOF members (my own stack) | 0.83807 | 0.83884 | **0.83889** |
| `blend_v5_w10` | 10% my stack + 90% two public files (rank blend) | — | **0.83956** | 0.83841 |
| `blend_v5_w05` | 5% my stack + 95% two public files | — | 0.83956 | 0.83835 |

{ATTRIBUTION}

The rank-blends with public files were my best on the public LB but lost ~0.0005 on the private LB against
the plain stack, which was better on CV all along. The honest CV was the better guide.

## The stack (the submission behind the rank, if selected)

Notebook: [S6E12 | Honest nested stack over public OOF banks](https://www.kaggle.com/code/lucasbnas/s6e12-honest-nested-stack-over-public-oof-banks)

- **Members.** The [OOF super-bank](https://www.kaggle.com/datasets/dariushafshar/s6e12-oof-super-bank) has
  393 members. I added 92 members from 11 banks published later, plus 8 of my own models. All members are on
  `StratifiedKFold(5, shuffle=True, random_state=42)`.
- **Member checks.** Every extra member had to pass:
  - lengths, finiteness, and the shared folds where a bank ships fold labels;
  - test predictions on the same scale as the OOF;
  - no near-duplicate of a member already in (r > 0.99995);
  - no level-2 models. Stacks, blends and `pfit` files are dropped by name, and anything above the best known
    base model (AUC > 0.8375) is dropped.
- **Nested CV.** Each outer fold is predicted by a logistic regression fitted on the other four folds. C is
  chosen on an inner holdout of those four, never on the scored fold.
- **Refreshing the banks was the main late gain.** CV went 0.83785 → 0.83797 → 0.83801 → 0.83807 as the banks
  grew, and the private score went 0.83883 → 0.83879 → 0.83881 → 0.83889.

What did not help at level 2:

- a shallow LightGBM stacker (−0.00034);
- a wider C grid with three inner holdouts (a tie);
- non-negative weights (−0.00028, 5/5 folds). About 45% of the members get negative weights, and those
  contrasts between near-identical members carry signal.

## My own models

Notebook: [S6E12 | Value-level TE + GLM-start LightGBM](https://www.kaggle.com/code/lucasbnas/s6e12-value-te-glm-start-lightgbm)
(CV 0.83670, private 0.83793, not a final selection).

- The generator writes numbers as tokens, so attrition jumps at exact values. Nested target encoding of every
  exact value, with 3–4 leaf trees boosted from a logistic-regression start, was my best single model. The ideas
  come from goodpjw2008's series, Naji's and megayak's notebooks.
- My own models added nothing to the 393-member bank (a tie), so the stack's strength is the community's
  members.

## What I deliberately did not use

- Files that infer public-split labels from the public scores of many notebooks (the NARWHAL family and later
  0.844x/0.847x files), and `pfit_*` files fitted to public scores.
- The final public LB top is made of these; they target the public split only.

Code for everything (EDA, baselines, all experiments, CV/LB table):
https://github.com/Lucasbnas435/kaggle-predicting-employee-attrition
