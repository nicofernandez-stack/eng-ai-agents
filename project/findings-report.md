# Findings Report: Ingesting LIBERO-Plus

Nicolas Fernandez-Pallares

CS370: Introduction to Artificial Intelligence

December 6th, 2026

## Overview

For Submission 2, I ingested the final paper of the library into the kDB I built for Submission 1. That paper is
LIBERO-Plus: In-depth Robustness Analysis of Vision-Language-Action Models (arXiv 2510.13626). But first I want to
explain what LIBERO-Plus actually is. It is different from the other papers in the library since essentially,
LIBERO-Plus takes the tasks from the LIBERO benchmark and tests the same models on them again. The difference is that
something about each task is changed, like where the camera is or the position the robot starts in. It
could also be the wording of the instruction or the lighting and background. Other changes add noise to the image
or move the objects around, which are called perturbations. The point of the paper is to see how well models
that score highly on LIBERO hold up when the conditions are not what they were trained on.

I did the ingest with one run of `kdb ingest`. It took the lake from snapshot 231 to snapshot 236 through five
logged actions, every row that changed was written by one of these actions. After the ingest both `okf-validate` and
`okf-ground` came back with 0 errors.

## What Changed

None of the pages in the kDB changed, since the seed ontology already had the LIBERO-Plus benchmark and all seven of its
perturbation types. So the paper did not need any new terms. The only file that
changed was the highlighted copy of the paper at `kdb/annotated/2510.13626.pdf`, which now has a highlight on every
table cell the new rows cite. This copy was registered again along with the original PDF of the paper, which makes
two media files in total.

The real changes were in the lake, where the ingest added 1 paper, 4 models and 430 results. It did not change or remove
any rows that were already there.

| Table | Added | Changed | Removed |
|---|---|---|---|
| papers | 1 | 0 | 0 |
| models | 4 | 0 | 0 |
| results | 430 | 0 | 0 |
| contested | 0 | 0 | 0 |

The paper row is just the LIBERO-Plus paper itself. The first new model is OpenVLA-OFT_m, a version of
OpenVLA-OFT trained on all four LIBERO suites at once. OpenVLA-OFT_w is a version that only uses the third-person
camera. The last two are RIPT-VLA and WorldVLA. The paper tests these models and the kDB did not have them yet so
they were added. The other six models it tests were already in the kDB from Submission 1. They are OpenVLA,
OpenVLA-OFT and NORA. The other three are UniVLA, π0 and π0-FAST. Their new results link back to those rows and the
rows themselves were left alone.

Most of the update is the 430 results, which are all the numbers the paper reports for the ten models in its three
results tables. That works out to 43 per model. Each model has 8 from Table 1, 7 from Table 2 and 28 from Table 10.
Each result points to the exact table cell it came from and that cell is highlighted in the annotated PDF. Its
conditions are also saved as ontology terms. For all of them the benchmark is LIBERO-Plus and the robot is the
Franka Panda, while the perturbation depends on which column the number is in. The table below shows where each group of
results came from.

| Table | Page | What it reports | Suite | Row IDs (2510.13626/…) |
|---|---|---|---|---|
| Table 1 | 3 | unperturbed ("Original") and 7 perturbations | LIBERO-Plus | p3-v1 to p3-v80 |
| Table 2 | 9 | 7 perturbations | LIBERO-Plus | p9-v1 to p9-v79, 7 per model |
| Table 10 | 31–32 | 7 perturbations for each suite | Spatial, Object, Goal, Long | p31-v1 to p31-v271 and p32-v1 to p32-v111, without the Avg and Total cells |

Not every number in the paper belongs in the kDB so some were left out on purpose. The Avg rows and Total columns
are averages of other numbers. The rows marked with ↓ and ↑ only show how much a score went down or up. I also left
out the numbers in the figures on pages 4, 5, 7 and 20. Table 7 was skipped because it counts tasks instead of
reporting success rates. Table 8 was also skipped because it tests two perturbations at the same time and no single
term can describe that. Lastly the rows labeled "Ours" were skipped because the paper never gives its post-trained
model a name.

## Claims the Paper Contradicts or Supersedes

Something I found interesting is that LIBERO-Plus does not contradict any of the numbers already in the kDB. The
unperturbed results are in the "Original" column of Table 1 on page 3. These match what each model's own paper
reported. OpenVLA scores 76.5 in LIBERO-Plus. In its original paper OpenVLA got 84.7 on Spatial and 88.4 on Object
(arXiv 2406.09246, p. 37). It got 79.2 on Goal and 53.7 on Long and the average of these four is 76.5. OpenVLA-OFT
works the same way. It scores 97.1 in LIBERO-Plus which is also the average of its four suite scores in its own
paper (arXiv 2502.19645, p. 6). Those scores are 97.6 on Spatial and 98.4 on Object, then 97.9 on Goal
and 94.5 on Long. The same goes for π0 at 94.2 and π0-FAST at 85.5, as well as NORA at 87.9 and UniVLA at 95.2.

What the paper does change is how those high scores should be understood. When models score this close to perfect
it makes LIBERO look like a solved benchmark. LIBERO-Plus shows that the same models fall apart when small things
are changed. The paper says this itself in its conclusion, where it writes that "This work systematically analyzes modern
VLA models, exposing a significant generalization problem in contrast to their almost saturated performance on
benchmarks such as LIBERO" (arXiv 2510.13626, p. 10). It also says that "Performance degrades significantly under
various input perturbations, particularly with changes in camera viewpoint and robot initial state" (p. 3). For
example, OpenVLA-OFT drops from 97.1 to 59.7 when the camera is moved and to 37.2 when the robot starts in a
different position. OpenVLA drops all the way from 76.5 to 1.1 and 4.1 under the same two changes (Table 1, p. 3).
Mind you, these are the same models that looked close to perfect on the original benchmark. The earlier numbers are
still in the kDB exactly as they were. The new numbers sit next to them under their own conditions.

The paper also makes a claim about language. In its conclusion it says that "almost all models ignore the language
instructions" (p. 10). There is no row in the kDB that says the opposite, so I treated it as new information and not
as a contradiction of something already stored.

## Contested Rows Written

No contested rows were written for this paper. A contested row is only for when two papers report different numbers
for the same model under the same conditions. Like I mentioned before, the paper's unperturbed numbers agree with the
earlier papers. The rest of its numbers were measured under perturbations so they count as new conditions. The kDB
format says results like these get their own rows instead of contesting the clean
results, which is exactly what happened here. The four contested rows from Submission 1 are still the only ones in the kDB. They cover TraceVLA's
reruns of OpenVLA and this ingest did not change them.
