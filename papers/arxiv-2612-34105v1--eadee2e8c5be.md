---
identifier: arxiv:2612.34105v1
title: "From Design Automation to Research Automation: A Thermal Modeling Case Study in Advanced Packaging"
authors:
  - Zhen Hang
  - Kuiye Ding
  - Hongshang Liao
  - Jack Wei
  - Wei Xing
published: "2026-12-21T06:19:29+00:00"
url: https://arxiv.org/abs/2612.34105v1
source: arxiv
doi: null
arxiv_id: 2612.34105v1
categories:
  - cs.CL
  - cs.LG
---

# From Design Automation to Research Automation: A Thermal Modeling Case Study in Advanced Packaging

Zhen Hang^(1,\*), Kuiye Ding^(1,\*), Hongshang Liao², Jack Wei³, and Wei
Xing⁴ Affiliation: ¹University of Technology Sydney,
Australia  ²Shenzhen University, China  
³Shanghai Jiao Tong University, China  ⁴The University of Sheffield, UK

###### Abstract

Thermal surrogates accelerate chiplet design, but developing them
requires researchers to decide which models to build, which experiments
to run, and which ideas to abandon. We introduce ThermArena, a framework
that delegates these research decisions to AI agents. Given a prediction
objective, training data, and a four- to eight-hour active-work budget,
agents independently formulate hypotheses, design controlled
experiments, and refine their models based on experimental evidence.
Across 21 autonomous research runs under seven settings, every submitted
model outperforms nine human-designed baselines and a four-model
ensemble of the strongest baseline on 3,000 held-out temperature fields.
Median RMSE and peak-temperature error decrease by 27.0% and 53.0%,
respectively, relative to the strongest single-model baseline. Beyond
accuracy improvements, the agents converge on effective modeling
strategies, such as separating global temperature from spatial
variations, and reject seemingly promising designs through controlled
comparisons. After retraining, 14 of the 21 model recipes outperform the
strongest baselines on both layout and material variation tasks.
Although zero-shot generalization to unseen packages remains
challenging, changing the validation objective leads agents to favor
physics-informed designs. These results suggest that AI agents can
assume substantial responsibility for developing EDA models, while
researchers retain control over research objectives and evaluation
criteria. Code, logs, and model weights are available at
[https://github.com/Day333/ThermArena](https://github.com/Day333/ThermArena).

## I Introduction

Thermal models help engineers decide where to place chiplets. Developing
the model itself calls for a different set of decisions. Should a
network predict the temperature at each grid point directly, or predict
the mean temperature and local deviations separately? In a repeat run of
ThermArena, an AI agent posed this question, implemented both designs,
and held the other settings fixed. Separating the two predictions
reduced validation error by 15.7%. The researchers specified the
objective and budget. The agent formulated the hypothesis and designed
the comparison.

This shift from _design automation_ to _research automation_ raises two
questions. How often can agents improve on human-designed models under a
fixed objective? What can engineers reuse when the chip design changes?

Coding agents such as Codex \[1\] use large language models to plan
experiments, write code, and analyze results \[2, 3, 4\]. In electronic
design automation (EDA), agents generate register-transfer-level
code \[5\], repair design-rule violations \[6\], and improve tools and
algorithms \[7, 8, 9\]. Machine learning benchmarks typically score the
resulting model on held-out data from the same task \[2, 10, 11\]. In
chip design, engineers also want to deploy the trained model on a new
package or reuse its architecture and training procedure (_recipe_) on a
related task.

Thermal prediction lets us test both forms of reuse. Designers rely on
compact models \[12\] and learned surrogates \[13, 14\] to screen
layouts and cooling options. OpenTherm \[15\] progresses from fixed
designs (S1) to variable chiplet layouts (S2), material properties (S3),
and ambient temperature and cooling (S4). We choose S4 for development
because it covers the widest range of conditions. The objective is to
minimize root mean squared error (RMSE) between predicted and simulated
temperature fields on the S4 validation set.

![](arxiv-2612-34105v1--eadee2e8c5be.figures/inline-1.svg)

Fig. 1: The second single-agent search with web access and FSU-FNO code
(Solo+Code-2). The curve shows the best validation RMSE so far (log
scale). The clock pauses during unattended training. The selected
ensemble achieved 0.387 K on the held-out test, the lowest RMSE across
21 main searches.

We run three searches in each of seven settings. One agent (_Solo_) or a
team with four roles (_Team_) chooses the experiments and the final
model (Fig. 1). We vary the time budget, web access, and access to the
code of FSU-FNO, our strongest S4 baseline.

An independent evaluator tests each frozen model on new S4 fields and
five unseen packages (S5), then retrains its recipe on S1–S3. The best
S4 recipe also ranks first on S2 and S3.

The search logs reveal which ideas agents kept and why. In 16 of the 21
main submissions, every network separated the mean temperature from the
spatial pattern. One team asked whether it could exploit layout
symmetries. Against the same control, averaging predictions over
reflected views reduced validation RMSE by 1.3%, while averaging over
rotations increased it by 20.4% (Fig. 2). In a separate run with
researcher input, a team reversed its initial preference for specialized
models when a larger experiment favored a single shared model.

Researchers can steer this process through the examples they choose for
validation. In six additional searches, agents trained on S4 and used
the five new packages to guide experiments. They built thermal
resistance and heat spreading into their models. All six beat every main
submission on the packages used for feedback. On the hidden S4 test,
every main submission beat all six.

We make three contributions.

A protocol for research automation. ThermArena records the hypotheses,
comparisons, and decisions behind each submission. A separate evaluator
tests the selected model and retrains its recipe. We report all 32 runs,
including 21 main searches, two repeats, six searches with new-package
feedback, and three interventions.

Consistent gains over human-designed models. All 21 main submissions
outperform FSU-FNO and its four-model ensemble on the S4 test. The 12
offline searches had no access to FSU-FNO code and achieved a median
RMSE of 0.445 K. When we omit any one of the seven settings, the median
across the remaining 18 searches stays at least 25% below FSU-FNO.

Reuse across tasks and packages. After retraining, 16 recipes beat
FSU-FNO on the layout task and 15 on the material task. On five new
packages, both the error metric and the choice of validation packages
change which model ranks first.

## II Related Work

### II-A Learning to Predict Temperature Fields

Thermal models must capture both heat spreading across a package and
sharp temperature changes near chiplet edges. Neural operators learn
mappings between fields \[16, 17\]. The Fourier neural operator (FNO)
mixes features in the frequency domain. U-FNO adds a U-Net to refine
local features \[18, 19\]. For 3D integrated circuits, DeepOHeat learns
a heat conduction operator \[13\], and SAU-FNO uses
self-attention \[20\].

Foundation models such as Poseidon learn from multiple families of
partial differential equations (PDEs) \[21\]. Huang et al. adapt a
pretrained PDE model to 3D chip thermal simulation with limited
data \[14\]. OpenTherm \[15\] provides eight reference models, including
three sizes of Therm-FM, and separate tests on familiar and unseen
packages.

### II-B Agents for Design and Research

VFlow searches for agent workflows that generate Verilog \[22\]. Kim et
al. use a supplied electrothermal model to optimize transistor
geometry \[23\]. Wei et al. survey how AI can help design the hardware
it runs on \[24\]. Agents can also develop the design tools
themselves \[7, 8\]. Zhu et al. report eight trials of algorithm
discovery across EDA problems \[9\]. Here we repeat the same model
development task under seven settings to measure how consistently agents
improve on existing designs.

Research benchmarks evaluate model development \[2, 10, 11\] and compare
search strategies \[25, 26, 27\]. Documented experimental
pitfalls \[28\] motivate recording the evidence behind each decision. In
scientific computing, agents build PDE surrogates \[29\], collaborate on
model discovery \[30\], and design neural operators \[31, 32\]. Chan and
Mora Jimenez \[33\] show that reassigning validation scores changes an
agent’s next fine-tuning choice. Physical tests can expose errors that
validation scores miss \[34\]. We connect these research decisions to
two forms of reuse in chip design. We test frozen models on new packages
and retrain the same recipes on related tasks.

## III ThermArena Research Protocol

![](arxiv-2612-34105v1--eadee2e8c5be.figures/inline-2.svg)

Fig. 2: ThermArena. Team-1 tested reflections and rotations against the
same control (center, Table IV). Filled dots count submissions with
lower test RMSE than the best human-designed baseline. The middle row
requires wins on both the layout (S2) and material (S3) tasks.

Researchers fix the objective, data access, and budget before each
search. Agents decide what to test, when to change direction, and which
model to submit with its training recipe (Fig. 2).

### III-A Task and Research Settings

In the 21 main searches, agents rank candidates by RMSE on 1,200 S4
validation fields. Each search starts with OpenTherm code and reference
implementations. One agent handles all steps in Solo. Team divides the
work among four roles (Planner, Researcher, Engineer, and Reviewer).

Table I lists the settings. Solo+Code adds FSU-FNO source code to
Solo+Web. Team-6h and Team-8h extend the offline Team budget. A trailing
number identifies a run, so Solo+Code-2 is the second of three searches.
R marks a new search with fresh seeds in a clean workspace.

|                                                  |         |                      |       |      |
| ------------------------------------------------ | ------- | -------------------- | ----- | ---- |
| Setting                                          | Setup   | Extra resources      | Hours | Runs |
| Select by S4 validation RMSE (21 main runs)      |         |                      |       |      |
| Solo                                             | 1 agent | None                 | 4     | 3    |
| Solo+Web                                         | 1 agent | Web                  | 4     | 3    |
| Solo+Code                                        | 1 agent | Web and FSU-FNO code | 4     | 3    |
| Team                                             | 4 roles | None                 | 4     | 3    |
| Team+Web                                         | 4 roles | Web                  | 4     | 3    |
| Team-6h                                          | 4 roles | None                 | 6     | 3    |
| Team-8h                                          | 4 roles | None                 | 8     | 3    |
| Select by S5 RMSE (3 initial runs and 3 repeats) |         |                      |       |      |
| Solo+S5                                          | 1 agent | Web                  | 4     | 6    |

The remaining five runs comprise two repeats after large transfer errors
and three interventions (Section IV-F). Team+Human adds researcher
checkpoints, Team+Skill allows instruction changes, and Weight edit
modifies trained weights.

TABLE I: Research settings. Hours give the active time budget for the
entire search. All searches start with OpenTherm code.

### III-B How Agents Run Experiments

The prompt (Appendix J) asks agents to propose three hypotheses, start
with inexpensive trials, and reconsider their approach after three
trials without progress. Agents design the comparisons and can change
input features, architecture, loss, augmentation, training, and
inference. They log each result and decision, then rank finalists on the
full validation set.

In main searches, the development environment masks all S1–S4 test
labels and all S5 labels. Local files omit S4 and S5 reference scores.
The prompt prohibits retrieving hidden labels elsewhere. The same
restrictions apply to compute jobs. Each run can execute one GPU job at
a time.

_Time budget._ Each agent $`a`$ logs its active intervals
$`[s_{a,j},e_{a,j})`$ in an append-only file. Planning, coding,
analysis, and reporting count toward the budget. We count overlapping
intervals once by taking the duration of their union,

```math
T_{\mathrm{active}}=\Bigl|\,\bigcup_{a}\bigcup_{j}\,[s_{a,j},\,e_{a,j})\Bigr|. \tag{1}
```

Analysis during training counts. The clock pauses during unattended
training and queueing. The four-hour prompt reserves the last 30 active
minutes for selection and submission. Table IX reports actual time used.

### III-C Independent Evaluation

Agents freeze one model’s code, configuration, preprocessing, and
weights. A separate evaluator checks the files against their SHA-256
hashes and computes six metrics (Section IV-A).

_Can engineers deploy the model directly?_ We keep weights,
preprocessing, and calibration fixed. OpenTherm generates the S2–S5
fields with HotSpot \[12, 15\]. The S4 test draws 300 new fields from
each of ten training package families. S5 has 1,000 fields from each of
five new packages. In Case14, one chiplet draws 90.9% of package power,
above the training maximum of 69.2% \[15\].

_Can engineers reuse the recipe?_ The evaluator retrains each design
from scratch on S1-steady, S1-transient, S2, and S3 using the submitted
schedule and task-specific input and output adapters. For example,
Solo+Code-2 replaces its ambient temperature offset with the training
set mean on S2 and S3 (Appendix I).

### III-D Changing the Validation Objective

For six additional searches (Solo+S5), we keep the single agent, web
access, code, and four-hour budget of Solo+Web. All 5,000 labeled S5
fields now guide experiments and model selection. The agent uses S4
validation for diagnostics and fits weights, preprocessing,
normalization, and calibration on S4 training data alone. S5 scores
measure development accuracy for these six runs. The S4 test stays
hidden throughout.

## IV Experiments

|                                                    |                      |                                                  |                              |                            |                      |                      |
| -------------------------------------------------- | -------------------- | ------------------------------------------------ | ---------------------------- | -------------------------- | -------------------- | -------------------- |
|                                                    | Frozen S4 weights    |                                                  | Training on each target task |                            |                      |                      |
| Model or setting                                   | S4 held out          | S5 new packages                                  | S1-steady                    | S1-transient               | S2                   | S3                   |
| Human-designed models                              |                      |                                                  |                              |                            |                      |                      |
| FNO                                                | 1.2912               | 42.18                                            | 0.0252                       | 0.0932                     | 0.8284               | 0.9619               |
| U-Net                                              | 1.2713               | 18.85                                            | 0.0773                       | 0.0354                     | 0.7375               | 0.8432               |
| DeepOHeat                                          | 4.7394               | 23.97                                            | 0.0574                       | 0.8880                     | 3.7055               | 3.9699               |
| U-FNO                                              | 0.9391               | 28.15                                            | 0.0181                       | 0.0246                     | 0.4442               | 0.6700               |
| SAU-FNO                                            | 0.9532               | 26.12                                            | 0.0343                       | 0.0278                     | 0.5336               | 0.7078               |
| Therm-FM-T                                         | 1.0496               | 8.67                                             | 0.0321                       | 0.0176                     | 0.5752               | 0.9105               |
| Therm-FM-B                                         | 0.8462               | 13.06                                            | 0.0192                       | 0.0110                     | 0.4610               | 0.7215               |
| Therm-FM-L                                         | 0.8113               | 15.34                                            | 0.0109                       | 0.0087                     | 0.3536               | 0.7366               |
| FSU-FNO                                            | 0.5951               | 23.38                                            | 0.0067                       | 0.0054                     | 0.2728               | 0.4642               |
| Agent-developed models, three searches per setting |                      |                                                  |                              |                            |                      |                      |
| Solo                                               | 0.5120 (0.478–0.515) | 25.31 (24.8–36.1)                                | 0.0365 (0.0332–0.0565)       | 0.0058 (0.0056–113.2^(†))  | 0.2846 (0.257–0.502) | 0.4613 (0.460–0.638) |
| Solo+Web                                           | 0.4132 (0.397–0.433) | 19.96 (9.45–$`1.7{\times}10^{6}\!{}^{\dagger}`$) | 0.0236 (0.0099–0.0347)       | 0.0066 (0.0034–0.0129)     | 0.2509 (0.192–0.257) | 0.4017 (0.389–0.431) |
| Solo+Code                                          | 0.4305 (0.387–0.467) | 26.22 (14.3–43.4)                                | 0.0153 (0.0108–0.1235)       | 0.0081 (0.0037–0.1739^(†)) | 0.2256 (0.189–0.256) | 0.4006 (0.372–0.483) |
| Team                                               | 0.4534 (0.453–0.468) | 22.18 (21.7–27.1)                                | 0.0151 (0.0087–0.0380)       | 0.0037 (0.0031–0.0110)     | 0.2360 (0.210–0.237) | 0.4403 (0.407–0.477) |
| Team+Web                                           | 0.4819 (0.434–0.511) | 26.30 (19.6–33.6)                                | 0.0347 (0.0288–0.0358)       | 0.0043 (0.0040–0.0076)     | 0.2756 (0.248–0.295) | 0.4678 (0.419–0.511) |
| Team-6h                                            | 0.4142 (0.411–0.419) | 19.55 (18.7–21.6)                                | 0.0197 (0.0174–0.0202)       | 0.0083 (0.0023–0.0089)     | 0.2257 (0.202–0.228) | 0.4097 (0.398–0.412) |
| Team-8h                                            | 0.4251 (0.403–0.437) | 23.15 (9.78–31.8)                                | 0.0189 (0.0135–0.0382)       | 0.0233 (0.0038–55.96^(†))  | 0.2367 (0.219–0.396) | 0.4109 (0.384–0.471) |
| All 21 runs                                        | 0.4342 (0.387–0.515) | 23.15 (9.45–$`1.7{\times}10^{6}\!{}^{\dagger}`$) | 0.0236 (0.0087–0.1235)       | 0.0066 (0.0023–113.2^(†))  | 0.2370 (0.189–0.502) | 0.4193 (0.372–0.638) |
| Wins vs. best                                      | 21/21                | 0/21                                             | 0/21                         | 8/21                       | 16/21                | 15/21                |

TABLE II: Test RMSE in kelvin (lower is better). Each setting shows the
median and range of three searches. Bold marks the best baseline or
setting median in each column. The final row counts wins over the best
baseline per task. Agent recipes are retrained from scratch on S1–S3.
^(†) marks large errors (Section IV-A).

### IV-A Experimental Setup

_Prediction tasks._ S4 predicts a steady-state temperature field on a
$`64\times 64`$ grid. Seven input maps encode chiplet power, two spatial
coordinates, thermal conductivity, ambient temperature, heat-transfer
coefficient, and convection resistance. Each occupied cell carries its
chiplet’s nominal power in watts. S4 has 10,800 training, 1,200
validation, and 3,000 test fields.

S5 tests the same model on five unseen packages. Cases 11–15 differ in
several properties. Their most distinctive features are chiplet count,
power density, size mix, power concentration, and utilization,
respectively \[15\]. S2 varies layout and S3 also varies filler
conductivity. We use two fixed designs from S1, the industrial package
IND-8C for steady prediction and Alpha EV6 (HS-SC) for transient
prediction.

_Metrics._ Following OpenTherm \[15\], we undo normalization and compute
errors in kelvin per field, averaging over layers for S1 and then over
samples. We report RMSE, mean absolute error (MAE), and maximum absolute
error (MaxAE). Peak error is $`|\max_{p}\hat{T}_{p}-\max_{p}T_{p}|`$ for
predicted and simulated temperatures at pixels $`p`$. Top-50 MAE uses
the 50 hottest simulated pixels. We pool pixels and samples to compute
$`R^{2}`$ per output channel, then average across channels. We flag RMSE
above ten times the median of all 32 runs on that task.

_Human-designed baselines._ OpenTherm supplies FNO, U-Net, DeepOHeat,
U-FNO, SAU-FNO, and three sizes of Therm-FM (T, B, L). Our ninth
baseline, FSU-FNO, is a hand-tuned U-FNO variant. It combines Fourier
processing along each axis with local U-Net refinement and adds a
spectral L1 term to the mean squared error (MSE) loss (Appendix B). It
has 2.32 million parameters and the lowest baseline RMSE on S1–S4
(Table II).

_Agents and compute._ We use gpt-6.1-sol in Codex for search and
gpt-6-astra for weight editing. Final training takes 0.38–3.82 GPU hours
across main runs (median 0.99), versus 4.94 for FSU-FNO. These figures
exclude candidate trials and span different GPUs (Appendix A).

### IV-B Accuracy on the Target Task

|                           |        |           |           |            |            |
| ------------------------- | ------ | --------- | --------- | ---------- | ---------- |
| Model                     | Passes | Val. RMSE | Test RMSE | Peak error | Top-50 MAE |
| FSU-FNO, mean over seeds  | 1      | 0.606     | 0.613     | 0.377      | 0.391      |
| FSU-FNO, four models      | 4      | 0.528     | 0.533     | 0.283      | 0.299      |
| + four reflection views   | 16     | 0.534     | 0.539     | 0.282      | 0.299      |
| + eight symmetry views    | 32     | 0.684     | 0.688     | 0.428      | 0.441      |
| Median of 21 main runs    | –      | –         | 0.434     | 0.167      | 0.190      |
| Solo+Code-2 (best S4 run) | 32     | 0.382     | 0.387     | 0.131      | 0.153      |

TABLE III: S4 errors in kelvin. Row one averages scores over four seeds.
The next three average predictions. Passes count network evaluations per
field. Bold marks the lowest reported error.

_How often does a search succeed?_ All 21 main submissions beat all nine
baselines on the S4 test (Table II). Median RMSE is 0.434 K, 27.0% below
FSU-FNO’s 0.595 K. Leaving out one setting at a time gives medians of
0.432–0.445 K over the other 18 searches. The 12 offline searches
without FSU-FNO code reach a median of 0.445 K.

All 21 submissions improve at least five of six metrics over FSU-FNO,
and 18 improve all six (Table X). Median peak error falls from 0.355 to
0.167 K, Top-50 MAE from 0.370 to 0.190 K, and MAE from 0.460 to
0.299 K. Three submissions have higher MaxAE.

_Can averaging close the gap?_ Four additional FSU-FNO models (seeds
0–3) yield a mean test RMSE of 0.613 K with a standard deviation of
0.007 K. Averaging their predictions gives 0.533 K (Table III). Even the
worst main submission scores lower (0.515 K). All 21 also beat this
ensemble on peak error and Top-50 MAE.

Ten models have fewer parameters than the four-model ensemble (9.28
million) and reach a median RMSE of 0.445 K. FSU-FNO trains without
rotations. Averaging eight views per network raises its test RMSE to
0.688 K. We apply four rotations with and without reflection to the
non-coordinate inputs, swap coordinate channels when axes switch, and
restore each prediction to its original orientation before averaging.

_What did the best search produce?_ Solo+Code-2 reaches 0.387 K with
four residual U-Nets and eight views per network (32 passes, 27 million
parameters). Each predicts a mean temperature rise and a zero-mean
spatial pattern, rescales their sum, and adds the ambient temperature.
Feature-wise linear modulation (FiLM) \[35\] conditions the networks on
geometry, power, materials, and cooling.

The variants differ in Fourier processing, estimated power density, and
geometry features. Each trains with MSE, refines with per-field RMSE,
and selects a checkpoint on S4 validation data (Appendices C and I).
Figure 3 and Appendix H show the resulting predictions.

![](arxiv-2612-34105v1--eadee2e8c5be.figures/figure-4.svg)

![](arxiv-2612-34105v1--eadee2e8c5be.figures/figure-5.webp)

Fig. 3: One S4 test field from Solo+Code-2. The power map (W) shows
chiplet locations. The simulation and prediction share a temperature
scale (K). The absolute error map (K) highlights residuals near chiplet
edges.

### IV-C How Agents Tested Modeling Decisions

_Predicting the mean separately._ Ambient temperature shifts the entire
field, while layout shapes local hot spots. Solo-3R tested the idea in
our opening example. With other settings fixed, predicting the mean and
local deviations separately cut validation RMSE from 0.7331 to 0.6177 K
(15.7%, Table IV).

Let $`e_{p}=\hat{T}_{p}-T_{p}`$ be the error at pixel $`p`$ and
$`\bar{e}`$ its average over the $`P`$ pixels. The mean squared error
separates into two terms,

```math
\frac{1}{P}\sum_{p=1}^{P}e_{p}^{2}=\bar{e}^{\,2}+\frac{1}{P}\sum_{p=1}^{P}(e_{p}-\bar{e})^{2}. \tag{2}
```

The first term measures error in the field mean and the second in the
spatial pattern. In 16 of 21 main submissions, every network used this
split. One more used it in a single member. A Team+Skill pilot used a
mean branch without layout information. Its RMSE was 55.7% higher than
that of the unsplit control.

_Testing reflections and rotations._ Team-1 dropped a lookup model when
just 2.5% of validation inputs matched training geometries. The Reviewer
suggested testing reflections first (Appendix F, Box A1). Reflections
preserve the package dimensions along each axis. Quarter turns swap
them. In Team+Skill, only 40% of validation packages had their
transposed dimensions represented in training.

In Team-1, reflection averaging cut validation RMSE by 1.3%, while
rotation averaging raised it by 20.4%. Training with reflections cut
RMSE by 13.0% in Team-3. Solo+Code-2 trained with both transformations,
swapped coordinate channels when axes changed, and used all eight views
at inference. Combining its four models cut RMSE by 3.3%.

_Revisiting a pilot result._ In Team+Human, a researcher approved a
trial of specialized models. A pilot favored them. In a larger
comparison with one view per model, the shared model achieved 0.5785 K
validation RMSE versus 0.5930 K for the specialized design. The team
revised its conclusion.

|                                       |             |         |         |                |
| ------------------------------------- | ----------- | ------- | ------- | -------------- |
| Tested change                         | Run         | Control | Variant | $`\Delta`$ (%) |
| Output decomposition                  |             |         |         |                |
| Separate mean and pattern             | Solo-3R     | 0.7331  | 0.6177  | $`-15.7`$      |
| Mean omits layout (pilot)             | Team+Skill  | 0.9766  | 1.5204  | $`+55.7`$      |
| Augmentation and prediction averaging |             |         |         |                |
| Reflection augmentation               | Team-3      | 0.5706  | 0.4964  | $`-13.0`$      |
| Reflection averaging                  | Team-1      | 0.5244  | 0.5177  | $`-1.3`$       |
| Rotation averaging only               | Team-1      | 0.5244  | 0.6315  | $`+20.4`$      |
| Ensemble averaging (4 models)         | Solo+Code-2 | 0.3948  | 0.3817  | $`-3.3`$       |
| Models linear in source power         |             |         |         |                |
| Green’s function model (pilot)        | Solo+Code-2 | 0.7054  | 1.2268  | $`+73.9`$      |
| Linear response to power              | Solo+S5-3   | 0.6451  | 0.6049  | $`-6.2`$       |

TABLE IV: Paired comparisons on S4 validation data within each search.
Bold marks the lower RMSE (K). Negative $`\Delta`$ indicates improvement
over the control. Pilots are preliminary trials.

![](arxiv-2612-34105v1--eadee2e8c5be.figures/figure-6.svg)

((a)) Error on each unseen package

![](arxiv-2612-34105v1--eadee2e8c5be.figures/figure-7.svg)

((b)) Test error by search setting

Fig. 4: Test RMSE for the 21 main runs. Each dot represents one run.
Blue bars mark medians. (a) All 21 models on each of five unseen
packages. (b) Three runs per setting on S4 (top) and S5 (bottom). S5
axes use a log scale. Triangles label errors above the plotted range.

### IV-D What Transfers to a New Task or Package?

_Reusing the training recipe._ The S4 winner, Solo+Code-2, also ranks
first after retraining on S2 (0.1887 K) and S3 (0.3723 K). Among the 21
main recipes, 16 beat FSU-FNO on S2 and 15 on S3. Fourteen beat it on
both, including eight of the 12 offline searches. Median RMSE is 0.237 K
on S2 and 0.419 K on S3, compared with 0.273 and 0.464 K for FSU-FNO. On
the fixed S1 designs, eight recipes beat FSU-FNO on transient prediction
and none on steady prediction (Table II).

_Reusing the trained weights._ On S5, 11 of 21 models beat FSU-FNO
(median 23.15 versus 23.38 K). Across the 21 submissions and nine
baselines, four different agent designs each rank first on one of the
five new packages (Table XII). Yet Therm-FM-T has the lowest average
RMSE (8.67 K), ahead of the best main submission (Solo+Web-3, 9.45 K)
and the S4 winner (14.34 K). Median errors are highest on Case11
(chiplet count, 35.7 K) and Case13 (size mix, 31.8 K, Fig. 4(a)).

Across the 21 main runs, the Spearman rank correlation between S4 and S2
test RMSE is 0.77. It is 0.89 for S4 and S3, and 0.45 for S4 and S5
(Appendix G).

_Can four packages predict the winner on a fifth?_ In a post hoc
analysis, we select the main submission with the lowest mean RMSE on
four S5 packages and score it on the fifth. Rotating the omitted package
gives a mean of 11.3 K. Among the baselines this rule always selects
Therm-FM-T (8.67 K). Omitting Case14 favors Team-8h-2, which scores
5.61 K on the other four and 26.48 K on Case14 (Table XII).

_How often does transfer fail?_ Four main submissions cross the
large-error threshold on one task each (Table V). Three fail on
S1-transient, including the S4 winner. The fourth, Solo+Web-2, scores
0.433 K on S4 but reaches $`1.74\times 10^{6}`$ K on S5. Case14 alone
accounts for over 99% of the sum of its five package errors (Table XII).

A fresh Solo+Web search brings S5 RMSE down to 27.43 K but crosses the
threshold on S1-transient (1.416 K). Repeating Solo-3 cuts S1-transient
RMSE from 113.2 to 0.0048 K.

| Run         | Task         | RMSE                  | Repeat RMSE |
| ----------- | ------------ | --------------------- | ----------- |
| Solo-3      | S1-transient | 113.2                 | 0.0048      |
| Solo+Web-2  | S5           | $`1.74\times 10^{6}`$ | 27.43       |
| Solo+Web-2R | S1-transient | 1.416                 | –           |
| Solo+Code-2 | S1-transient | 0.1739                | –           |
| Team-8h-2   | S1-transient | 55.96                 | –           |

TABLE V: Large errors in main runs and their repeats (RMSE in K). A dash
indicates no further repeat.

### IV-E How the Validation Objective Shapes the Search

Solo+Web and Solo+S5 use the same code, web access, four-hour budget,
and S4 training data. They differ in the fields used to rank candidates
(Section III-D). On the S4 test, hidden from both groups, the three
Solo+Web models score 0.397–0.433 K. The six Solo+S5 models score
0.607–12.58 K, worse than every main submission. On the S5 fields used
for feedback, the ranking reverses. All six Solo+S5 models (0.43–5.72 K,
median 2.14 K) outperform the best main submission (9.45 K, Table VI).

The logs show a change in the ideas agents pursued. With S4 feedback,
agents often separated the mean from the spatial pattern and averaged
predictions across reflections and models. With S5 feedback, they built
in thermal resistance, heat spreading, and a linear response to source
power.

Consider Solo+S5-3, which reached 0.43 K on the feedback fields. Each
occupied cell in the input map carries its chiplet’s full power. Summing
these values would count the same power many times. The agent estimated
power per cell from package dimensions and relative power patterns
learned on S4, using a layout rule for unfamiliar patterns.

Five U-Nets use geometry, materials, and cooling to set their gates.
With these gates fixed, the predicted rise is linear in recovered power.
Each network adds this rise to $`T_{\mathrm{amb}}+QR_{\mathrm{conv}}`$,
where $`T_{\mathrm{amb}}`$ is ambient temperature, $`Q`$ is total
recovered power, and $`R_{\mathrm{conv}}`$ is convection resistance. The
model averages predictions across networks and eight symmetry views.
Engineers can check whether the recovered powers sum to each chiplet’s
specified power and fall within its footprint.

Agents tested two implementations of a linear response to power on S4
validation data. Solo+Code-2 discarded a Green’s function model after a
73.9% increase in RMSE. Solo+S5-3 kept a different design that reduced
RMSE by 6.2% (Table IV).

|                                            |                   |           |                              |            |           |           |
| ------------------------------------------ | ----------------- | --------- | ---------------------------- | ---------- | --------- | --------- |
|                                            | Frozen S4 weights |           | Training on each target task |            |           |           |
| Run                                        | S5                | S4 test   | S1-st.                       | S1-tr.     | S2        | S3        |
| S5 used for model selection (six searches) |                   |           |                              |            |           |           |
| Solo+S5-1                                  | 3.28              | 5.988^(†) | 0.9046^(†)                   | 3.933^(†)  | 6.755^(†) | 6.663^(†) |
| Solo+S5-2                                  | 4.74              | 12.58^(†) | 2009^(†)                     | 19.11^(†)  | 17.46^(†) | 15.98^(†) |
| Solo+S5-3                                  | 0.43              | 0.6068    | 136.4^(†)                    | 0.3064^(†) | 2.394     | 1.298     |
| Solo+S5-1R                                 | 5.72              | 0.6515    | 4.008^(†)                    | 0.0055     | 0.3531    | 0.5780    |
| Solo+S5-2R                                 | 1.00              | 0.8229    | 4589^(†)                     | 0.0188     | 0.5044    | 0.8263    |
| Solo+S5-3R                                 | 0.49              | 0.6893    | 0.6945^(†)                   | 2.106^(†)  | 56.10^(†) | 41.90^(†) |
| S5 held out during model development       |                   |           |                              |            |           |           |
| Solo+Web median                            | 19.96             | 0.4132    | 0.0236                       | 0.0066     | 0.2509    | 0.4017    |
| All 21, median                             | 23.15             | 0.4342    | 0.0236                       | 0.0066     | 0.2370    | 0.4193    |
| All 21, task best                          | 9.45              | 0.3874    | 0.0087                       | 0.0023     | 0.1887    | 0.3723    |
| Therm-FM-T                                 | 8.67              | 1.050     | 0.0321                       | 0.0176     | 0.5752    | 0.9105    |

TABLE VI: Changing the selection objective (RMSE in K). S4 test labels
are held out for every run. S5 guides selection in the upper group and
tests transfer in the lower group. S1-st. and S1-tr. are steady and
transient tasks. R marks a repeat and ^(†) a large error.

### IV-F Resources and Researcher Involvement

_Search settings._ All three searches in each of the seven main settings
beat FSU-FNO on S4 (Fig. 4(b)). The 15 searches with four-hour budgets
logged 2.71–3.95 active hours (Table IX). Solo+Web has the lowest median
(0.413 K). Solo+Code produced the best individual model, but its three
runs span 0.387–0.467 K, nearly as wide as the range of medians across
settings (0.413–0.512 K).

Team members can work in parallel. In the four-hour Team and Team+Web
runs, summed agent time was 1.64–2.22 times the shared active time in
Eq. (1). For offline teams, median S4 RMSE fell from 0.453 K at four
hours to 0.414 K at six hours and rose to 0.425 K at eight hours.

_Three interventions._ Two changed how a four-hour team made decisions.
The third changed an existing model directly.

_Researcher checkpoints (Team+Human)._ At each of three checkpoints, the
team presented a choice, validation scores, time spent, and estimated
costs. The researcher approved the team’s recommendation each time
(Table VII, Appendix D). The resulting model scored 0.460 K on S4 and
14.57 K on S5.

_Revising instructions (Team+Skill)._ The agents could edit their own
research instructions \[36\]. They made six revisions and reverted the
last after a controlled comparison. The model scored 0.442 K on S4 and
28.25 K on S5.

_Editing weights (Weight edit)._ Following \[37\], gpt-6-astra retrained
the Solo+Web-1 recipe, inspected weights and training activations, and
tested four edits on S4 validation data. Scaling two nearly identical
units in the final temperature layer by $`63/64`$ reduced RMSE by
0.038%. The other three edits increased it. The edited model scored
0.395 K on S4 and 21.92 K on S5. For S1–S3 the agent selected edits on
each task’s validation split (Appendix E).

| Decision                            | Researcher’s choice                             | Alternative                                     |
| ----------------------------------- | ----------------------------------------------- | ----------------------------------------------- |
| Architecture (61.0 min)             | Test specialized models                         | Use one shared model and a simpler objective    |
| Training allocation (122.2 min)     | Compare longer refinement schedules             | Train with full augmentation and two seeds      |
| Training or replication (180.3 min) | Train both the candidate and its control longer | Repeat the best schedule and average the models |

TABLE VII: Three decisions in Team+Human. The researcher accepted each
recommendation. Times measure active work.

## V Discussion

Which research decisions did the agents make? The prompt sets a
procedure for proposing hypotheses and revising them. The agents choose
the hypotheses, design controls, and decide when to change direction. In
Team-1, a count of recurring layouts led the team to drop a lookup
model. For that team’s model, averaging reflected views reduced
validation error, while averaging rotated views increased it. These
decisions give the next researcher a starting point. For example, when a
new package changes the aspect ratio, the researcher can test which
transformations still preserve the relation between power and
temperature.

Which error matters to a designer? On the five unseen packages, three
different models lead among the nine baselines and 21 main submissions.
Therm-FM-T achieves the lowest field RMSE (8.67 K). Solo+Web-3 has the
lowest peak-temperature error (8.40 K), and Team-8h-2 the lowest MAE at
the 50 hottest pixels (6.23 K, Table XI). A model can predict the right
peak at the wrong location. For thermal limits, designers can measure
how often a model misses a violation. For cooling placement, they can
check errors around the hot spots.

Which packages should guide the search? Consider all 30 frozen models
together in the analysis of Table XII. Selecting on four packages favors
Therm-FM-T in four of five folds. The exception is the fold that omits
Case14, where power is concentrated on one chiplet. It selects
Team-8h-2, whose RMSE on Case14 is 4.7 times its average on the other
four. Engineers expecting concentrated loads can include such examples
in validation and reserve other packages with similar loads for testing.

What should engineers check before deployment? Physical checks
complement error metrics \[34\]. For example, engineers can vary cooling
at fixed power and compare the predicted response with a thermal
simulation.

## VI Conclusion

ThermArena shows that agents can take a thermal modeling problem from a
fixed objective through hypothesis testing to a trained predictor. All
21 main searches beat nine human-designed baselines on 3,000 held-out
fields. Even the highest RMSE among the 21 models (0.515 K) was below
that of a four-model FSU-FNO ensemble (0.533 K). Fourteen designs beat
the strongest baseline after retraining on both the layout and material
tasks. On new packages, the choice of metric changed the winner.
Engineers can steer automated research by specifying the errors that
matter, choosing representative validation cases, and checking the
selected design under deployment constraints. We will release the logs,
data, code, and models.

## Content Generated by AI

Agents running gpt-6.1-sol and gpt-6-astra produced the predictors,
code, and logs evaluated in Section IV. Language models assisted with
scripts for tables and figures. Codex (GPT-6) assisted with manuscript
revision and numerical checks. The authors verified reported numbers
against result files and take responsibility for the content.

## References

- \[1\] OpenAI, “Codex CLI: A lightweight coding agent that runs in your
  terminal,” 2025. \[Online\]. Available:
  [https://github.com/openai/codex](https://github.com/openai/codex)
- \[2\] Q. Huang, J. Vora, P. Liang, and J. Leskovec, “MLAgentBench:
  Evaluating language agents on machine learning experimentation,” in
  _Proc. Int. Conf. Mach. Learn. (ICML)_, ser. PMLR, vol. 235, 2024, pp.
  20 271–20 309. \[Online\]. Available:
  [https://proceedings.mlr.press/v235/huang24y.html](https://proceedings.mlr.press/v235/huang24y.html)
- \[3\] S. Schmidgall _et al._, “Agent laboratory: Using LLM agents as
  research assistants,” in _Findings Assoc. Comput. Linguistics: EMNLP_,
  2025, pp. 5977–6043, doi:
  [10.18653/v1/2025.findings-emnlp.320](https://doi.org/10.18653/v1/2025.findings-emnlp.320).
- \[4\] C. Lu _et al._, “Towards end-to-end automation of AI research,”
  _Nature_, vol. 651, no. 8107, pp. 914–919, 2026, doi:
  [10.1038/s41586-026-10265-5](https://doi.org/10.1038/s41586-026-10265-5).
- \[5\] Y. Zhao, H. Zhang, H. Huang, Z. Yu, and J. Zhao, “MAGE: A
  multi-agent engine for automated RTL code generation,” in _Proc. 62nd
  ACM/IEEE Design Autom. Conf. (DAC)_, 2025, pp. 1–7, doi:
  [10.1109/DAC63849.2025.11133191](https://doi.org/10.1109/DAC63849.2025.11133191).
- \[6\] Z. Ma, Z. Wan, H. Lu, and K. Wang, “drcAgent: A design rule
  aware LLM agent for DRC auto-fix with adversarial reinforcement
  learning,” in _Proc. 63rd ACM/IEEE Design Autom. Conf. (DAC)_, 2026,
  pp. 1–7, doi:
  [10.1145/3770743.3804285](https://doi.org/10.1145/3770743.3804285).
- \[7\] A. Ghose, J. Jang, A. B. Kahng, and J. Lee, “Automated QoR
  improvement in OpenROAD with coding agents,” in _Proc. ACM/IEEE Int.
  Conf. Comput.-Aided Des. (ICCAD)_, 2026. \[Online\]. Available:
  [https://arxiv.org/abs/2601.06268](https://arxiv.org/abs/2601.06268)
- \[8\] C. Yu and H. Ren, “Autonomous evolution of EDA tools:
  Multi-agent self-evolved ABC,” in _Proc. 63rd ACM/IEEE Design Autom.
  Conf. (DAC)_, 2026, pp. 1–7, doi:
  [10.1145/3770743.3804221](https://doi.org/10.1145/3770743.3804221).
- \[9\] K. Zhu _et al._, “When algorithmic exploration becomes cheap: A
  case study of agentic research in EDA,” arXiv:2610.10129, 2026.
  \[Online\]. Available:
  [https://arxiv.org/abs/2610.10129](https://arxiv.org/abs/2610.10129)
- \[10\] J. S. Chan _et al._, “MLE-bench: Evaluating machine learning
  agents on machine learning engineering,” in _Proc. Int. Conf. Learn.
  Represent. (ICLR)_, 2025. \[Online\]. Available:
  [https://openreview.net/forum?id=6s5uXNWGIh](https://openreview.net/forum?id=6s5uXNWGIh)
- \[11\] H. Wijk _et al._, “RE-Bench: Evaluating frontier AI R&D
  capabilities of language model agents against human experts,” in
  _Proc. Int. Conf. Mach. Learn. (ICML)_, ser. PMLR, vol. 267, 2025, pp.
  66 772–66 832. \[Online\]. Available:
  [https://proceedings.mlr.press/v267/wijk25a.html](https://proceedings.mlr.press/v267/wijk25a.html)
- \[12\] W. Huang, S. Ghosh, S. Velusamy, K. Sankaranarayanan,
  K. Skadron, and M. R. Stan, “HotSpot: A compact thermal modeling
  methodology for early-stage VLSI design,” _IEEE Trans. Very Large
  Scale Integr. (VLSI) Syst._, vol. 14, no. 5, pp. 501–513, 2006, doi:
  [10.1109/TVLSI.2006.876103](https://doi.org/10.1109/TVLSI.2006.876103).
- \[13\] Z. Liu _et al._, “DeepOHeat: Operator learning-based ultra-fast
  thermal simulation in 3D-IC design,” in _Proc. 60th ACM/IEEE Design
  Autom. Conf. (DAC)_, 2023, pp. 1–6, doi:
  [10.1109/DAC56929.2023.10247998](https://doi.org/10.1109/DAC56929.2023.10247998).
- \[14\] Z. Huang _et al._, “From fluid dynamics to chip design: PDE
  foundation model address data bottleneck in 3D-ICs thermal
  simulation,” in _Proc. 63rd ACM/IEEE Design Autom. Conf. (DAC)_, 2026,
  pp. 1–7, doi:
  [10.1145/3770743.3803993](https://doi.org/10.1145/3770743.3803993).
- \[15\] D. Hang, W. Yang, K. Ding, H. Xin, and J. Wei, “OpenTherm: A
  unified and progressive benchmark for 2.5D/3D-IC thermal prediction,”
  arXiv:2608.23977, 2026, version 5. \[Online\]. Available:
  [https://arxiv.org/abs/2608.23977v5](https://arxiv.org/abs/2608.23977v5)
- \[16\] L. Lu, P. Jin, G. Pang, Z. Zhang, and G. E. Karniadakis,
  “Learning nonlinear operators via DeepONet based on the universal
  approximation theorem of operators,” _Nat. Mach. Intell._, vol. 3, pp.
  218–229, 2021, doi:
  [10.1038/s42256-021-00302-5](https://doi.org/10.1038/s42256-021-00302-5).
- \[17\] Z. Li _et al._, “Fourier neural operator for parametric partial
  differential equations,” in _Proc. Int. Conf. Learn. Represent.
  (ICLR)_, 2021. \[Online\]. Available:
  [https://openreview.net/forum?id=c8P9NQVtmnO](https://openreview.net/forum?id=c8P9NQVtmnO)
- \[18\] G. Wen, Z. Li, K. Azizzadenesheli, A. Anandkumar, and S. M.
  Benson, “U-FNO—an enhanced Fourier neural operator-based deep-learning
  model for multiphase flow,” _Adv. Water Resour._, vol. 163, 2022, art.
  no. 104180, doi:
  [10.1016/j.advwatres.2022.104180](https://doi.org/10.1016/j.advwatres.2022.104180).
- \[19\] O. Ronneberger, P. Fischer, and T. Brox, “U-Net: Convolutional
  networks for biomedical image segmentation,” in _Proc. Int. Conf. Med.
  Image Comput. Comput.-Assist. Intervent. (MICCAI)_, 2015, pp. 234–241,
  doi:
  [10.1007/978-3-319-24574-4_28](https://doi.org/10.1007/978-3-319-24574-4_28).
- \[20\] Z. Huang _et al._, “Self-attention to operator learning-based
  3D-IC thermal simulation,” in _Proc. 62nd ACM/IEEE Design Autom. Conf.
  (DAC)_, 2025, pp. 1–7, doi:
  [10.1109/DAC63849.2025.11132988](https://doi.org/10.1109/DAC63849.2025.11132988).
- \[21\] M. Herde _et al._, “Poseidon: Efficient foundation models for
  PDEs,” in _Advances in Neural Information Processing Systems_,
  vol. 37, 2024, pp. 72 525–72 624, doi:
  [10.52202/079017-2311](https://doi.org/10.52202/079017-2311).
- \[22\] Y. Wei, Z. Huang, L. He, L. Huang, T.-J. Lin, and W. W. Xing,
  “VFlow: Discovering optimal agentic workflows for Verilog generation,”
  in _Proc. 31st Asia and South Pacific Design Autom. Conf. (ASP-DAC)_,
  2026, pp. 355–361, doi:
  [10.1109/ASP-DAC66049.2026.11420713](https://doi.org/10.1109/ASP-DAC66049.2026.11420713).
- \[23\] M.-H. Kim, K. Sharma, S. Zhang, and Y. Wang, “AI for science
  with GPT-6 Astra: Thermal design and electrothermal analysis of 2D
  CFET,” arXiv:2609.17123, 2026. \[Online\]. Available:
  [https://arxiv.org/abs/2609.17123](https://arxiv.org/abs/2609.17123)
- \[24\] Y. Wei _et al._, “When models build their own machines: From
  silicon to self-scaling intelligence,” Preprints.org, preprint, 2026,
  doi:
  [10.20944/preprints202611.2415.v1](https://doi.org/10.20944/preprints202611.2415.v1).
- \[25\] E. Toledo _et al._, “AI research agents for machine learning:
  Search, exploration, and generalization in MLE-bench,” in _Advances in
  Neural Information Processing Systems_, vol. 38, 2025, pp.
  39 717–39 756, doi:
  [10.52202/085713-1186](https://doi.org/10.52202/085713-1186).
- \[26\] K. Hambardzumyan _et al._, “AIRA₂: Overcoming bottlenecks in AI
  research agents,” in _Proc. Conf. Neural Inf. Process. Syst.
  (NeurIPS)_, 2026. \[Online\]. Available:
  [https://arxiv.org/abs/2603.26499](https://arxiv.org/abs/2603.26499)
- \[27\] Q. Zou _et al._, “FML-bench: A controlled study of AI research
  agent strategies from the perspective of search dynamics,” in _Proc.
  Conf. Neural Inf. Process. Syst. (NeurIPS)_, 2026. \[Online\].
  Available:
  [https://arxiv.org/abs/2605.17373](https://arxiv.org/abs/2605.17373)
- \[28\] Z. Luo, A. Kasirzadeh, and N. B. Shah, “The more you automate,
  the less you see: Hidden pitfalls of autonomous AI scientists,” _Proc.
  Natl. Acad. Sci. U.S.A._, vol. 123, no. 41, 2026, art. no.
  e2610214123, doi:
  [10.1073/pnas.2610214123](https://doi.org/10.1073/pnas.2610214123).
- \[29\] Q. Wuwu _et al._, “PINNsAgent: Automated PDE surrogation with
  large language models,” in _Proc. Int. Conf. Mach. Learn. (ICML)_,
  ser. PMLR, vol. 267, 2025, pp. 68 143–68 165. \[Online\]. Available:
  [https://proceedings.mlr.press/v267/wuwu25a.html](https://proceedings.mlr.press/v267/wuwu25a.html)
- \[30\] Q. Jiang and G. Karniadakis, “AgenticSciML: Collaborative
  multi-agent systems for emergent discovery in scientific machine
  learning,” _npj Artificial Intelligence_, vol. 2, 2026, art. no. 57,
  doi:
  [10.1038/s44387-026-00102-5](https://doi.org/10.1038/s44387-026-00102-5).
- \[31\] L. Loo and U. Braga-Neto, “An agentic AI scientific community
  for automated neural operator discovery,” arXiv:2607.12122, 2026.
  \[Online\]. Available:
  [https://arxiv.org/abs/2607.12122](https://arxiv.org/abs/2607.12122)
- \[32\] Z. Song, X. Zhen, and Z. Jiang, “Can large language models
  design effective neural operators for solving partial differential
  equations?” in _Proc. 3rd AI for Math Workshop, ICML_, 2026.
  \[Online\]. Available:
  [https://openreview.net/forum?id=6GCIuS0oO0](https://openreview.net/forum?id=6GCIuS0oO0)
- \[33\] J. Chan and J. Mora Jimenez, “Prior or feedback? What an LLM
  uses when adapting neural operators,” arXiv:2610.12325, 2026, accepted
  at the NeurIPS 2026 Workshop on AI for Science: Verification in the
  Age of AI Scientists. \[Online\]. Available:
  [https://arxiv.org/abs/2610.12325](https://arxiv.org/abs/2610.12325)
- \[34\] D. W. Abueidda, B. Ahmed, P. Pantidis, and M. E. Mobasher,
  “Physics-audited agentic discovery in scientific machine learning,”
  arXiv:2607.07379, 2026. \[Online\]. Available:
  [https://arxiv.org/abs/2607.07379](https://arxiv.org/abs/2607.07379)
- \[35\] E. Perez, F. Strub, H. de Vries, V. Dumoulin, and A. Courville,
  “FiLM: Visual reasoning with a general conditioning layer,” in _Proc.
  AAAI Conf. Artif. Intell._, vol. 32, no. 1, 2018, pp. 3942–3951, doi:
  [10.1609/aaai.v32i1.11671](https://doi.org/10.1609/aaai.v32i1.11671).
- \[36\] D. Srikanth, B. Zhao, D. Xu, Y. Wu, and Z. Jiang, “Recursive
  self-improvement of AI research agents,” arXiv:2609.26457, 2026.
  \[Online\]. Available:
  [https://arxiv.org/abs/2609.26457](https://arxiv.org/abs/2609.26457)
- \[37\] R. Takehi, J. Teoh, A. Zhang, and O. Khattab, “Sparks of
  weight-space programming: LLMs can natively read & write neural
  network weights,” Blog post, Nov. 2026. \[Online\]. Available:
  [https://rikiyat.github.io/blog/weight-space-programming/](https://rikiyat.github.io/blog/weight-space-programming/)

## Appendix A Run Names and Hardware

A number identifies the search within a setting. For example,
Solo+Code-2 is the second Solo+Code search. An R marks a new search with
fresh seeds in a clean workspace. Names in parentheses below identify
the corresponding logs.

_Single agent._ Solo (SA0), Solo+Web (SA1), Solo+Code (SA2), and Solo+S5
(SA3).

_Four roles._ Team (MA0), Team+Web (MA1), Team-6h (MA0-6h), and Team-8h
(MA0-8h).

_Interventions._ Team+Human (MA0-3questions), Team+Skill (MA0-RSI), and
Weight edit (Astra).

Hardware. The cluster assigned jobs to NVIDIA RTX PRO 6000 Blackwell
(96 GB), L40 (48 GB), Quadro RTX 6000 (24 GB), and RTX A5500 (24 GB)
GPUs and to CPU nodes.

## Appendix B FSU-FNO

FSU-FNO predicts a temperature at each point of a $`64\times 64`$ grid.
A pointwise linear layer maps the inputs to 36 channels. Six Fourier
blocks process the field, and two pointwise layers with 128 hidden units
produce one output per point. Block $`l`$ computes

```math
h_{l}=\mathcal{K}_{l}(x_{l})+W_{l}\,x_{l},\qquad x_{l+1}=\mathrm{ReLU}\bigl(h_{l}+U_{l}(h_{l})\bigr), \tag{3}
```

where $`W_{l}`$ is a $`1\times 1`$ convolution and $`\mathcal{K}_{l}`$
sums two one-dimensional spectral convolutions, one per grid axis. Each
has separate weights for the 10 lowest and 10 highest frequencies. In
the first three blocks $`U_{l}=0`$. In the last three, a U-Net branch
$`U_{l}`$ refines the combined field $`h_{l}`$. It downsamples three
times using stride-2 $`3\times 3`$ convolutions, batch normalization,
and leaky ReLU. Transposed convolutions and skip connections restore the
resolution. The S4 model has seven input channels and 2,320,241
parameters.

We follow the U-FNO schedule on OpenTherm. Adam trains the model for 100
epochs with batches of 20 and weight decay of $`10^{-4}`$. The learning
rate starts at $`10^{-3}`$ and decays by a factor of 0.9 every two
epochs. We standardize inputs and labels using training statistics, with
separate statistics per input channel on S4. In normalized units, the
loss is

```math
\mathcal{L}=\mathrm{MSE}(\hat{T},T)+\lambda\,\bigl\langle\,\lvert\mathcal{F}(\hat{T})-\mathcal{F}(T)\rvert\,\bigr\rangle,\qquad\lambda=0.1, \tag{4}
```

where $`\mathcal{F}`$ is the two-dimensional real Fourier transform over
the grid and $`\langle\cdot\rangle`$ averages over frequencies and
fields. The spectral term penalizes the magnitude of each Fourier
residual linearly. Compared with a squared penalty, it gives small
residuals more relative weight.

## Appendix C Training Recipe of Solo+Code-2

Solo+Code-2 trains four networks (Appendix I). Each trains for 180
epochs with MSE, then switches to per-field RMSE. Refinement lasts 100
epochs for the plain FiLM U-Net and 30 for each of the other three. All
four use AdamW, batches of 32, and 32-bit floating-point arithmetic.
Training uses rotations and reflections, swapping coordinate channels
when axes switch. The agent selects each network’s checkpoint by RMSE on
the full S4 validation set. The ensemble has 27,033,480 parameters and
gives equal weight to all 32 predictions (four networks, eight views
each).

## Appendix D Researcher Checkpoints

At each of the three checkpoints in Table VII, the team reported all six
validation metrics for the current candidates, active time used, and
estimated cost of each option. The researcher replied with the option
number alone.

## Appendix E Weight Edit

Following weight-space programming \[37\], the agent retrained the two
networks in Solo+Web-1 and inspected their weights and training
activations. It applied each edit directly, without a gradient update,
and compared the result with the untouched pair on the full S4
validation set (Table VIII). Only the last edit reduced RMSE. It scales
two nearly identical units in one network’s final temperature layer by
$`63/64`$. On S1–S3, the agent retrained the recipe and selected edits
separately on each task’s validation split. Tables IX–XII report the
resulting models under Weight edit.

| Edit                       | Weights | Change           | RMSE (K) | $`\Delta`$ (K)          |
| -------------------------- | ------- | ---------------- | -------- | ----------------------- |
| Halve a border channel     | 4       | $`\times 0.5`$   | 0.392208 | $`+5.75\times 10^{-5}`$ |
| Raise a decoder bias       | 1       | $`+0.125`$       | 0.392322 | $`+1.71\times 10^{-4}`$ |
| Boost a fine skip path     | 32      | $`\times 65/64`$ | 0.392268 | $`+1.17\times 10^{-4}`$ |
| Scale near-duplicate units | 2       | $`\times 63/64`$ | 0.392000 | $`-1.50\times 10^{-4}`$ |

TABLE VIII: Candidate weight edits evaluated on S4 validation
(two-network ensemble, four reflection views). The untouched pair has
RMSE 0.392151 K; $`\Delta`$ is measured against the untouched pair
evaluated on the same machine.

## Appendix F Excerpts of Research Decisions

Box A1 reproduces five log messages verbatim. The last compares a shared
model with the specialized models (factorized experts) that the team had
recommended. Both designs used one view in this comparison.

![](arxiv-2612-34105v1--eadee2e8c5be.figures/inline-3.svg)

## Appendix G Complete Results

Tables IX–XII report nine baselines and all 32 runs. S1-steady uses
IND-8C and S1-transient uses HS-SC. Only the six Solo+S5 searches use S5
for model selection.

|             |        |       |           |              |         |         |         |                       |             |
| ----------- | ------ | ----- | --------- | ------------ | ------- | ------- | ------- | --------------------- | ----------- |
| Model / run | Active | GPU h | S1-steady | S1-transient | S2      | S3      | S4      | S5                    | Params      |
| FNO         | –      | 0.52  | 0.0252    | 0.0932       | 0.8284  | 0.9619  | 1.2912  | 42.18                 | 11,975,009  |
| U-Net       | –      | 0.24  | 0.0773    | 0.0354       | 0.7375  | 0.8432  | 1.2713  | 18.85                 | 5,062,125   |
| DeepOHeat   | –      | 0.07  | 0.0574    | 0.8880       | 3.7055  | 3.9699  | 4.7394  | 23.97                 | 7,916,289   |
| U-FNO       | –      | 3.24  | 0.0181    | 0.0246       | 0.4442  | 0.6700  | 0.9391  | 28.15                 | 5,104,049   |
| SAU-FNO     | –      | 6.19  | 0.0343    | 0.0278       | 0.5336  | 0.7078  | 0.9532  | 26.12                 | 5,108,045   |
| Therm-FM-T  | –      | 0.92  | 0.0321    | 0.0176       | 0.5752  | 0.9105  | 1.0496  | 8.67                  | 20,747,570  |
| Therm-FM-B  | –      | 1.83  | 0.0192    | 0.0110       | 0.4610  | 0.7215  | 0.8462  | 13.06                 | 157,630,538 |
| Therm-FM-L  | –      | 3.06  | 0.0109    | 0.0087       | 0.3536  | 0.7366  | 0.8113  | 15.34                 | 628,377,002 |
| FSU-FNO     | –      | 4.94  | 0.0067    | 0.0054       | 0.2728  | 0.4642  | 0.5951  | 23.38                 | 2,320,241   |
| Solo-1      | 3.84   | 0.74  | 0.0332    | 0.0058       | 0.2569  | 0.4600  | 0.4784  | 36.09                 | 20,729,218  |
| Solo-2      | 3.83   | 0.86  | 0.0365    | 0.0056       | 0.2846  | 0.4613  | 0.5120  | 24.83                 | 7,080,516   |
| Solo-3      | 2.71   | 0.89  | 0.0565    | 113.2        | 0.5024  | 0.6379  | 0.5154  | 25.31                 | 8,325,978   |
| Solo-3R     | 3.83   | 0.40  | 0.0082    | 0.0048       | 0.3119  | 0.4846  | 0.5110  | 9.41                  | 13,793,412  |
| Solo+Web-1  | 3.77   | 0.59  | 0.0099    | 0.0034       | 0.1923  | 0.3891  | 0.3974  | 19.96                 | 3,010,155   |
| Solo+Web-2  | 3.81   | 3.27  | 0.0236    | 0.0066       | 0.2509  | 0.4314  | 0.4327  | $`1.74\times 10^{6}`$ | 179,185,303 |
| Solo+Web-2R | 3.77   | 1.01  | 0.0666    | 1.4163       | 0.3455  | 0.4449  | 0.4624  | 27.43                 | 11,706,630  |
| Solo+Web-3  | 3.95   | 0.69  | 0.0347    | 0.0129       | 0.2574  | 0.4017  | 0.4132  | 9.45                  | 18,241,595  |
| Solo+Code-1 | 3.70   | 1.23  | 0.1235    | 0.0037       | 0.2562  | 0.4831  | 0.4672  | 43.37                 | 16,569,327  |
| Solo+Code-2 | 3.75   | 2.08  | 0.0108    | 0.1739       | 0.1887  | 0.3723  | 0.3874  | 14.34                 | 27,033,480  |
| Solo+Code-3 | 3.52   | 1.12  | 0.0153    | 0.0081       | 0.2256  | 0.4006  | 0.4305  | 26.22                 | 5,146,566   |
| Team-1      | 3.76   | 0.82  | 0.0087    | 0.0031       | 0.2370  | 0.4768  | 0.4683  | 27.05                 | 8,750,046   |
| Team-2      | 3.67   | 2.18  | 0.0380    | 0.0110       | 0.2360  | 0.4403  | 0.4534  | 21.74                 | 53,284,890  |
| Team-3      | 3.77   | 1.31  | 0.0151    | 0.0037       | 0.2100  | 0.4075  | 0.4533  | 22.18                 | 7,425,198   |
| Team+Web-1  | 3.54   | 0.69  | 0.0347    | 0.0040       | 0.2756  | 0.4678  | 0.4819  | 19.57                 | 9,237,766   |
| Team+Web-2  | 3.83   | 0.39  | 0.0358    | 0.0043       | 0.2951  | 0.5108  | 0.5111  | 26.30                 | 13,369,983  |
| Team+Web-3  | 3.72   | 0.38  | 0.0288    | 0.0076       | 0.2481  | 0.4193  | 0.4342  | 33.61                 | 3,440,322   |
| Team-6h-1   | 5.75   | 1.45  | 0.0174    | 0.0089       | 0.2275  | 0.4119  | 0.4142  | 19.55                 | 5,839,224   |
| Team-6h-2   | 5.92   | 2.30  | 0.0197    | 0.0083       | 0.2257  | 0.4097  | 0.4192  | 18.70                 | 19,672,504  |
| Team-6h-3   | 5.86   | 1.56  | 0.0202    | 0.0023       | 0.2017  | 0.3978  | 0.4109  | 21.63                 | 23,013,646  |
| Team-8h-1   | 7.80   | 0.99  | 0.0189    | 0.0233       | 0.3964  | 0.4710  | 0.4373  | 23.15                 | 2,448,322   |
| Team-8h-2   | 7.73   | 0.73  | 0.0382    | 55.9553      | 0.2367  | 0.4109  | 0.4251  | 9.78                  | 15,879,470  |
| Team-8h-3   | 7.61   | 3.82  | 0.0135    | 0.0038       | 0.2193  | 0.3839  | 0.4029  | 31.81                 | 30,150,495  |
| Solo+S5-1   | 3.65   | 0.54  | 0.9046    | 3.9332       | 6.7547  | 6.6630  | 5.9875  | 3.28                  | 409,794     |
| Solo+S5-1R  | 3.73   | 0.10  | 4.0078    | 0.0055       | 0.3531  | 0.5780  | 0.6515  | 5.72                  | 733,838     |
| Solo+S5-2   | 3.73   | 0.10  | 2,008.7   | 19.1104      | 17.4632 | 15.9807 | 12.5811 | 4.74                  | 60          |
| Solo+S5-2R  | 3.99   | 0.26  | 4,588.6   | 0.0188       | 0.5044  | 0.8263  | 0.8229  | 1.00                  | 990,070     |
| Solo+S5-3   | 3.62   | 0.47  | 136.4     | 0.3064       | 2.3940  | 1.2976  | 0.6068  | 0.43                  | 17,010,240  |
| Solo+S5-3R  | 3.95   | 0.07  | 0.6945    | 2.1062       | 56.0981 | 41.8960 | 0.6893  | 0.49                  | 30,221      |
| Team+Human  | 3.79   | 0.49  | 0.0281    | 0.0322       | 0.2741  | 0.4486  | 0.4598  | 14.57                 | 1,804,338   |
| Team+Skill  | 3.89   | 0.73  | 0.0200    | 0.0037       | 0.2240  | 0.4115  | 0.4416  | 28.25                 | 2,294,819   |
| Weight edit | –      | 1.18  | 0.0100    | 0.0034       | 0.1927  | 0.3873  | 0.3950  | 21.92                 | 3,010,155   |

TABLE IX: RMSE (K) for all six tasks. S5 is a development score for
Solo+S5 and a held-out score otherwise. Active gives shared work hours
(Eq. (1)). GPU h covers final S4 training (fine-tuning for Therm-FM).
Params counts S4 model parameters. R marks a fresh search.

|             |         |         |           |         |            |            |
| ----------- | ------- | ------- | --------- | ------- | ---------- | ---------- |
| Model / run | RMSE    | MAE     | $`R^{2}`$ | MaxAE   | Peak error | Top-50 MAE |
| FNO         | 1.2912  | 0.9939  | 0.9977    | 5.4362  | 0.6361     | 0.6929     |
| U-Net       | 1.2713  | 0.9764  | 0.9978    | 7.0174  | 0.8183     | 0.8383     |
| DeepOHeat   | 4.7394  | 3.9033  | 0.9699    | 11.7546 | 4.7950     | 5.9236     |
| U-FNO       | 0.9391  | 0.7237  | 0.9988    | 5.0106  | 0.5180     | 0.5727     |
| SAU-FNO     | 0.9532  | 0.7394  | 0.9988    | 4.1366  | 0.6504     | 0.6826     |
| Therm-FM-T  | 1.0496  | 0.7940  | 0.9985    | 4.8432  | 0.5989     | 0.6426     |
| Therm-FM-B  | 0.8462  | 0.6180  | 0.9990    | 4.2598  | 0.4095     | 0.4614     |
| Therm-FM-L  | 0.8113  | 0.5852  | 0.9991    | 4.0345  | 0.3696     | 0.4314     |
| FSU-FNO     | 0.5951  | 0.4604  | 0.9995    | 2.6158  | 0.3554     | 0.3700     |
| Solo-1      | 0.4784  | 0.3281  | 0.9997    | 2.5357  | 0.1784     | 0.2051     |
| Solo-2      | 0.5120  | 0.3553  | 0.9996    | 2.7036  | 0.1938     | 0.2223     |
| Solo-3      | 0.5154  | 0.3600  | 0.9996    | 2.6520  | 0.1994     | 0.2290     |
| Solo-3R     | 0.5110  | 0.3650  | 0.9996    | 2.6473  | 0.2182     | 0.2411     |
| Solo+Web-1  | 0.3974  | 0.2684  | 0.9998    | 2.1420  | 0.1399     | 0.1602     |
| Solo+Web-2  | 0.4327  | 0.2965  | 0.9997    | 2.2864  | 0.1590     | 0.1818     |
| Solo+Web-2R | 0.4624  | 0.3211  | 0.9997    | 2.4045  | 0.1745     | 0.2020     |
| Solo+Web-3  | 0.4132  | 0.2836  | 0.9997    | 2.1731  | 0.1498     | 0.1720     |
| Solo+Code-1 | 0.4672  | 0.3322  | 0.9997    | 2.3700  | 0.2020     | 0.2230     |
| Solo+Code-2 | 0.3874  | 0.2610  | 0.9998    | 2.0488  | 0.1310     | 0.1526     |
| Solo+Code-3 | 0.4305  | 0.2985  | 0.9997    | 2.2105  | 0.1628     | 0.1880     |
| Team-1      | 0.4683  | 0.3219  | 0.9997    | 2.5250  | 0.1882     | 0.2125     |
| Team-2      | 0.4534  | 0.3107  | 0.9997    | 2.3979  | 0.1672     | 0.1938     |
| Team-3      | 0.4533  | 0.3117  | 0.9997    | 2.3714  | 0.1798     | 0.2043     |
| Team+Web-1  | 0.4819  | 0.3365  | 0.9997    | 2.5366  | 0.1862     | 0.2111     |
| Team+Web-2  | 0.5111  | 0.3549  | 0.9996    | 2.9110  | 0.2071     | 0.2320     |
| Team+Web-3  | 0.4342  | 0.2937  | 0.9997    | 2.3860  | 0.1497     | 0.1732     |
| Team-6h-1   | 0.4142  | 0.2807  | 0.9998    | 2.1999  | 0.1468     | 0.1699     |
| Team-6h-2   | 0.4192  | 0.2827  | 0.9997    | 2.3000  | 0.1419     | 0.1646     |
| Team-6h-3   | 0.4109  | 0.2736  | 0.9997    | 2.2536  | 0.1424     | 0.1651     |
| Team-8h-1   | 0.4373  | 0.3046  | 0.9997    | 2.2943  | 0.1758     | 0.1978     |
| Team-8h-2   | 0.4251  | 0.2992  | 0.9997    | 2.1799  | 0.1685     | 0.1898     |
| Team-8h-3   | 0.4029  | 0.2742  | 0.9998    | 2.1366  | 0.1371     | 0.1608     |
| Solo+S5-1   | 5.9875  | 5.6625  | 0.9237    | 11.8344 | 6.7787     | 7.2075     |
| Solo+S5-1R  | 0.6515  | 0.4847  | 0.9994    | 3.1911  | 0.3688     | 0.3978     |
| Solo+S5-2   | 12.5811 | 12.0109 | 0.6930    | 21.1267 | 16.5472    | 15.3889    |
| Solo+S5-2R  | 0.8229  | 0.6238  | 0.9991    | 3.6844  | 0.4685     | 0.4998     |
| Solo+S5-3   | 0.6068  | 0.4349  | 0.9995    | 2.8638  | 0.3660     | 0.3893     |
| Solo+S5-3R  | 0.6893  | 0.5022  | 0.9993    | 3.2291  | 0.5620     | 0.5483     |
| Team+Human  | 0.4598  | 0.3197  | 0.9997    | 2.4705  | 0.1763     | 0.2012     |
| Team+Skill  | 0.4416  | 0.3063  | 0.9997    | 2.3616  | 0.1739     | 0.1955     |
| Weight edit | 0.3950  | 0.2665  | 0.9998    | 2.1293  | 0.1387     | 0.1582     |

TABLE X: Held-out S4 performance on 3,000 fields. Peak error compares
the two maxima. Top-50 MAE uses the 50 hottest simulated pixels in each
field. Errors are in kelvin and $`R^{2}`$ is dimensionless.

|             |                       |                       |                         |                       |                       |                       |
| ----------- | --------------------- | --------------------- | ----------------------- | --------------------- | --------------------- | --------------------- |
| Model / run | RMSE                  | MAE                   | $`R^{2}`$               | MaxAE                 | Peak error            | Top-50 MAE            |
| FNO         | 42.18                 | 39.36                 | $`-1.6429`$             | 65.92                 | 59.92                 | 39.71                 |
| U-Net       | 18.85                 | 17.37                 | 0.3776                  | 32.43                 | 24.02                 | 18.06                 |
| DeepOHeat   | 23.97                 | 23.14                 | 0.0759                  | 33.43                 | 25.62                 | 24.08                 |
| U-FNO       | 28.15                 | 27.06                 | $`-0.2399`$             | 39.49                 | 31.63                 | 26.65                 |
| SAU-FNO     | 26.12                 | 25.06                 | $`-0.1239`$             | 36.36                 | 31.79                 | 26.90                 |
| Therm-FM-T  | 8.67                  | 8.00                  | 0.9101                  | 15.53                 | 10.45                 | 9.05                  |
| Therm-FM-B  | 13.06                 | 12.34                 | 0.6921                  | 21.29                 | 16.74                 | 15.75                 |
| Therm-FM-L  | 15.34                 | 14.63                 | 0.6835                  | 24.09                 | 17.12                 | 13.77                 |
| FSU-FNO     | 23.38                 | 22.01                 | 0.1265                  | 37.60                 | 33.08                 | 26.87                 |
| Solo-1      | 36.09                 | 31.34                 | $`-1.9045`$             | 75.29                 | 69.64                 | 44.35                 |
| Solo-2      | 24.83                 | 23.42                 | 0.0427                  | 39.16                 | 34.62                 | 27.63                 |
| Solo-3      | 25.31                 | 23.61                 | 0.0966                  | 41.77                 | 38.67                 | 32.08                 |
| Solo-3R     | 9.41                  | 7.72                  | 0.8631                  | 19.91                 | 14.37                 | 9.23                  |
| Solo+Web-1  | 19.96                 | 19.14                 | 0.5145                  | 30.00                 | 24.95                 | 20.59                 |
| Solo+Web-2  | $`1.74\times 10^{6}`$ | $`1.49\times 10^{6}`$ | $`-1.56\times 10^{10}`$ | $`3.55\times 10^{6}`$ | $`3.41\times 10^{6}`$ | $`1.17\times 10^{6}`$ |
| Solo+Web-2R | 27.43                 | 26.93                 | $`-1.0065`$             | 36.73                 | 34.80                 | 34.78                 |
| Solo+Web-3  | 9.45                  | 9.23                  | 0.8553                  | 12.83                 | 8.40                  | 8.45                  |
| Solo+Code-1 | 43.37                 | 36.21                 | $`-4.8121`$             | 134.4                 | 125.5                 | 27.34                 |
| Solo+Code-2 | 14.34                 | 13.63                 | 0.7562                  | 21.55                 | 17.48                 | 15.30                 |
| Solo+Code-3 | 26.22                 | 25.27                 | 0.0408                  | 38.53                 | 34.82                 | 29.62                 |
| Team-1      | 27.05                 | 26.00                 | 0.1004                  | 40.99                 | 33.90                 | 27.18                 |
| Team-2      | 21.74                 | 20.96                 | 0.4007                  | 31.98                 | 28.19                 | 23.86                 |
| Team-3      | 22.18                 | 21.43                 | 0.2726                  | 34.74                 | 24.41                 | 22.99                 |
| Team+Web-1  | 19.57                 | 18.48                 | 0.4184                  | 30.48                 | 27.20                 | 22.84                 |
| Team+Web-2  | 26.30                 | 25.46                 | $`-0.3779`$             | 35.64                 | 27.30                 | 25.55                 |
| Team+Web-3  | 33.61                 | 32.53                 | $`-1.2039`$             | 48.23                 | 41.48                 | 30.26                 |
| Team-6h-1   | 19.55                 | 18.48                 | 0.4874                  | 30.95                 | 26.10                 | 19.70                 |
| Team-6h-2   | 18.70                 | 17.49                 | 0.4944                  | 27.90                 | 23.35                 | 19.04                 |
| Team-6h-3   | 21.63                 | 20.76                 | 0.4224                  | 32.54                 | 28.68                 | 25.27                 |
| Team-8h-1   | 23.15                 | 22.21                 | 0.2054                  | 34.59                 | 31.53                 | 26.96                 |
| Team-8h-2   | 9.78                  | 8.47                  | 0.8085                  | 19.03                 | 10.99                 | 6.23                  |
| Team-8h-3   | 31.81                 | 30.85                 | $`-0.4585`$             | 45.27                 | 39.90                 | 33.84                 |
| Solo+S5-1   | 3.28                  | 2.83                  | 0.9833                  | 7.55                  | 2.90                  | 3.17                  |
| Solo+S5-1R  | 5.72                  | 5.37                  | 0.9528                  | 10.14                 | 5.93                  | 5.90                  |
| Solo+S5-2   | 4.74                  | 4.46                  | 0.9617                  | 9.07                  | 5.96                  | 6.09                  |
| Solo+S5-2R  | 1.00                  | 0.82                  | 0.9987                  | 3.18                  | 1.26                  | 1.40                  |
| Solo+S5-3   | 0.43                  | 0.31                  | 0.9997                  | 2.07                  | 0.48                  | 0.52                  |
| Solo+S5-3R  | 0.49                  | 0.36                  | 0.9997                  | 2.31                  | 0.55                  | 0.61                  |
| Team+Human  | 14.57                 | 13.03                 | 0.7518                  | 26.22                 | 20.84                 | 15.15                 |
| Team+Skill  | 28.25                 | 27.36                 | 0.0113                  | 40.34                 | 35.95                 | 30.69                 |
| Weight edit | 21.92                 | 20.88                 | 0.4236                  | 33.96                 | 30.08                 | 24.52                 |

TABLE XI: S5 metrics on 5,000 fields. Solo+S5 reports development scores
on the fields used for model selection. All other rows report test
scores on unseen packages. Errors are in kelvin and $`R^{2}`$ is
dimensionless.

|                                                       |                      |                      |                       |                            |                    |
| ----------------------------------------------------- | -------------------- | -------------------- | --------------------- | -------------------------- | ------------------ |
| Model / run                                           | Case11 Chiplet count | Case12 Power density | Case13 Size mix       | Case14 Power concentration | Case15 Utilization |
| FNO                                                   | 94.58                | 20.02                | 50.96                 | 20.19                      | 25.12              |
| U-Net                                                 | 16.17                | 3.25                 | 40.36                 | 17.44                      | 17.05              |
| DeepOHeat                                             | 4.79                 | 20.76                | 10.01                 | 44.63                      | 39.69              |
| U-FNO                                                 | 59.79                | 6.21                 | 15.68                 | 19.17                      | 39.91              |
| SAU-FNO                                               | 55.46                | 4.71                 | 37.18                 | 9.88                       | 23.38              |
| Therm-FM-T                                            | 8.42                 | 9.94                 | 11.17                 | 7.50                       | 6.33               |
| Therm-FM-B                                            | 4.48                 | 15.33                | 9.03                  | 18.07                      | 18.36              |
| Therm-FM-L                                            | 6.15                 | 13.05                | 12.76                 | 18.80                      | 25.92              |
| FSU-FNO                                               | 44.19                | 12.04                | 37.76                 | 10.47                      | 12.45              |
| Solo-1                                                | 110.8                | 13.11                | 31.81                 | 8.40                       | 16.36              |
| Solo-2                                                | 49.02                | 13.54                | 37.18                 | 16.64                      | 7.79               |
| Solo-3                                                | 33.79                | 15.58                | 48.36                 | 10.11                      | 18.71              |
| Solo-3R                                               | 5.23                 | 11.51                | 20.96                 | 5.24                       | 4.13               |
| Solo+Web-1                                            | 20.49                | 15.25                | 29.68                 | 19.55                      | 14.84              |
| Solo+Web-2                                            | 429.6                | 14.62                | $`1.74\times 10^{4}`$ | $`8.67\times 10^{6}`$      | 30.57              |
| Solo+Web-2R                                           | 13.27                | 21.09                | 3.60                  | 90.66                      | 8.56               |
| Solo+Web-3                                            | 3.60                 | 11.30                | 11.75                 | 19.24                      | 1.35               |
| Solo+Code-1                                           | 124.5                | 19.44                | 26.27                 | 18.66                      | 28.05              |
| Solo+Code-2                                           | 18.12                | 16.13                | 16.23                 | 12.49                      | 8.74               |
| Solo+Code-3                                           | 48.17                | 16.28                | 39.85                 | 15.23                      | 11.56              |
| Team-1                                                | 40.08                | 13.79                | 24.10                 | 28.89                      | 28.40              |
| Team-2                                                | 31.05                | 15.39                | 31.79                 | 17.07                      | 13.38              |
| Team-3                                                | 35.74                | 13.19                | 35.08                 | 5.00                       | 21.89              |
| Team+Web-1                                            | 35.42                | 14.86                | 32.52                 | 4.77                       | 10.27              |
| Team+Web-2                                            | 36.00                | 14.37                | 29.91                 | 9.16                       | 42.06              |
| Team+Web-3                                            | 91.01                | 14.29                | 33.66                 | 10.74                      | 18.35              |
| Team-6h-1                                             | 16.97                | 19.39                | 34.65                 | 20.62                      | 6.11               |
| Team-6h-2                                             | 3.03                 | 32.55                | 27.91                 | 15.97                      | 14.05              |
| Team-6h-3                                             | 20.96                | 10.39                | 21.60                 | 31.24                      | 23.96              |
| Team-8h-1                                             | 40.29                | 23.05                | 35.27                 | 6.09                       | 11.07              |
| Team-8h-2                                             | 4.07                 | 3.03                 | 11.99                 | 26.48                      | 3.34               |
| Team-8h-3                                             | 57.00                | 14.16                | 55.03                 | 12.75                      | 20.09              |
| Solo+S5-1                                             | 4.22                 | 6.04                 | 2.16                  | 2.67                       | 1.33               |
| Solo+S5-1R                                            | 8.16                 | 7.09                 | 2.07                  | 7.73                       | 3.53               |
| Solo+S5-2                                             | 7.59                 | 8.95                 | 2.31                  | 2.71                       | 2.15               |
| Solo+S5-2R                                            | 0.68                 | 1.70                 | 0.71                  | 1.44                       | 0.46               |
| Solo+S5-3                                             | 0.36                 | 0.82                 | 0.25                  | 0.52                       | 0.21               |
| Solo+S5-3R                                            | 0.45                 | 0.87                 | 0.34                  | 0.56                       | 0.22               |
| Team+Human                                            | 12.78                | 15.47                | 17.87                 | 14.85                      | 11.86              |
| Team+Skill                                            | 39.86                | 22.89                | 36.86                 | 16.52                      | 25.13              |
| Weight edit                                           | 25.81                | 14.64                | 28.93                 | 18.94                      | 21.31              |
| Model selection on the other four packages (post hoc) |                      |                      |                       |                            |                    |
| Selected main run                                     | Solo+Web-3           | Solo+Web-3           | Solo+Web-3            | Team-8h-2                  | Team-8h-2          |
| Mean on other four                                    | 10.91                | 8.99                 | 8.87                  | 5.61                       | 11.39              |
| Error on omitted package                              | 3.60                 | 11.30                | 11.75                 | 26.48                      | 3.34               |

In each column, select the model with the lowest mean RMSE on the other
four packages. The 21 main candidates yield a mean of 11.3 K on the
omitted packages. The same rule for the nine baselines selects
Therm-FM-T in all five folds (8.67 K).

TABLE XII: S5 RMSE (K) by package, with 1,000 fields per case. Each
column identifies the change in package design. Solo+S5 uses these
fields for selection. All other rows report held-out results.

## Appendix H Example Temperature Predictions

Figures G and G show the agent model with the lowest RMSE on each task
in Table IX. S1–S4 show held-out samples. The five S5 examples come from
the data used for model selection.

![](arxiv-2612-34105v1--eadee2e8c5be.figures/figure-8.svg) (a) S1-steady
(Solo-3R, sample 945)![[Uncaptioned
image]](arxiv-2612-34105v1--eadee2e8c5be.figures/figure-9.webp) (b)
S1-transient (Team-6h-3, sample 4,428, middle frame)![[Uncaptioned
image]](arxiv-2612-34105v1--eadee2e8c5be.figures/figure-10.webp) (c) S2
(Solo+Code-2, sample 13,363)![[Uncaptioned
image]](arxiv-2612-34105v1--eadee2e8c5be.figures/figure-11.webp) (d) S3
(Solo+Code-2, sample 13,363)![[Uncaptioned
image]](arxiv-2612-34105v1--eadee2e8c5be.figures/figure-12.webp)

Fig. 5: Held-out predictions after retraining on S1–S3. Both S1 layers
are shown. Simulation and prediction share a temperature scale within
each panel. Input power uses the original S1 units and watts for S2 and
S3. Temperatures and absolute errors are in kelvin.

![](arxiv-2612-34105v1--eadee2e8c5be.figures/figure-13.svg)

(a) S4 test (Solo+Code-2, sample 13,363)

![](arxiv-2612-34105v1--eadee2e8c5be.figures/figure-14.webp)

(b) S5 Case11 feedback (Solo+S5-3, sample 500)

![](arxiv-2612-34105v1--eadee2e8c5be.figures/figure-15.webp)

(c) S5 Case12 feedback (Solo+S5-3, sample 1,500)

![](arxiv-2612-34105v1--eadee2e8c5be.figures/figure-16.webp)

(d) S5 Case13 feedback (Solo+S5-3, sample 2,500)

![](arxiv-2612-34105v1--eadee2e8c5be.figures/figure-17.webp)

(e) S5 Case14 feedback (Solo+S5-3, sample 3,500)

![](arxiv-2612-34105v1--eadee2e8c5be.figures/figure-18.webp)

(f) S5 Case15 feedback (Solo+S5-3, sample 4,500)

![](arxiv-2612-34105v1--eadee2e8c5be.figures/figure-19.webp)

Fig. 6: Panel (a) shows a held-out S4 prediction by Solo+Code-2. Panels
(b)–(f) show the five S5 packages that guided model selection in
Solo+S5-3. Simulation and prediction share a temperature scale within
each panel. All S5 panels use the same absolute-error scale. Power is in
watts. Temperatures and errors are in kelvin.

## Appendix I Architectures of the ThermArena Predictors

The diagrams use the same examples as Figs. G and G. Blue arrows between
feature maps denote U-Net skip connections. Channel counts refer to the
finest encoder scale. For each transformed view, the predictor restores
the original orientation before averaging.

### I-A S1-steady on IND-8C

Solo-3R predicts the temperature of each IND-8C layer with a base
network and two residual corrections. The input adapter keeps each
layer’s channels and adds a rescaled sum of the layer powers and
canonical coordinates. A five-scale residual U-Net predicts a mean
temperature and a zero-mean spatial pattern for each layer. A second
U-Net with four scales takes the adapted inputs and the base prediction,
expressed as a mean rise and a spatial pattern per layer. It predicts a
correction in kelvin. A kernel ridge regression model maps pooled power
and layout features to coefficients in a low-rank basis for the second
correction. The predictor averages each term over four reflection views
and sums the three terms.

![[Uncaptioned
image]](arxiv-2612-34105v1--eadee2e8c5be.figures/figure-20.webp)

Fig. 7: Architecture of the Solo-3R predictor for S1-steady. The four
views are the original grid, its two axis reflections, and their
composition. The residual U-Net receives the averaged base prediction
and the adapted input.

 

### I-B S1-transient on HS-SC

Team-6h-3 predicts the temperatures of both HS-SC layers at a given
time. It stacks the layer channels, including time, and normalizes them
using training statistics. Both ensemble members use a four-scale U-Net.
A multilayer perceptron (MLP) encodes the package dimensions and mean
normalized power across both layers in a single vector. Feature-wise
linear modulation (FiLM) uses this vector to scale and shift encoder and
decoder features. One output branch predicts a spatial map for each
layer. Another adds a constant offset per layer. The predictor averages
the four reflection views within each network, then averages the two
network outputs.

![[Uncaptioned
image]](arxiv-2612-34105v1--eadee2e8c5be.figures/figure-21.webp)

Fig. 8: Architecture of the Team-6h-3 predictor for S1-transient. The
dashed arrows carry the code $`g`$ to the FiLM gates and the layer
offsets. Each member predicts both layers at the input time.

### I-C S2 with varying chiplet layouts

On S2, each of the four networks in Solo+Code-2 trains on power maps and
coordinates. All use a four-scale residual U-Net with FiLM. An MLP
converts package dimensions and power moments into a conditioning
vector. One branch predicts the field mean from this vector and pooled
bottleneck features. The decoder produces a spatial field and subtracts
its mean. The network adds the two outputs, rescales the sum, and
restores the mean training temperature.

The four variants use a Fourier bottleneck, density features with a
package geometry embedding, density features alone, or a plain FiLM
U-Net. The density features combine an area lookup fitted on training
inputs with estimates from contiguous cells of equal power. The geometry
embedding interpolates learned vectors using package dimensions.

![[Uncaptioned
image]](arxiv-2612-34105v1--eadee2e8c5be.figures/figure-22.webp)

Fig. 9: Architecture of the Solo+Code-2 recipe retrained on S2. The
dashed arrow indicates FiLM conditioning. Each of the four members is
averaged over the eight symmetry views, and all predictions receive
equal weight.

 

### I-D S3 with varying layouts and conductivity

On S3, the same four variants also receive a conductivity field. Local
features include normalized conductivity, its logarithmic
representation, and a mask for high-conductivity regions. Global
features include the logarithm of the minimum conductivity and the
fraction of the grid covered by the mask. Both output branches use these
features along with power and package dimensions. Each network restores
the mean S3 training temperature. The predictor averages networks and
views as on S2.

![[Uncaptioned
image]](arxiv-2612-34105v1--eadee2e8c5be.figures/figure-23.webp)

Fig. 10: Architecture of the Solo+Code-2 recipe retrained on S3. The
local and global features include conductivity information. The symbol
$`k`$ denotes thermal conductivity.

### I-E S4 with varying ambient temperature and cooling

Solo+Code-2 uses power, coordinates, conductivity, and cooling inputs.
Local and global features include transforms of the heat-transfer
coefficient and convection resistance. Each of the four networks in
Fig. I predicts a mean temperature rise and a zero-mean spatial field.
The network rescales their sum and adds the ambient temperature of the
sample. The predictor averages the eight views for each network and then
averages the four network outputs. Appendix C gives the training
schedule.

![[Uncaptioned
image]](arxiv-2612-34105v1--eadee2e8c5be.figures/figure-24.webp)

Fig. 11: Architecture of the Solo+Code-2 predictor for S4. The symbols
$`k`$, $`h`$, and $`R`$ denote thermal conductivity, the heat-transfer
coefficient, and convection resistance. The ambient temperature provides
the output offset.

 

### I-F S5 with feedback from five new packages

Solo+S5-3 trained five networks on S4 and used S5 labels to rank
candidates. The predictor first estimates the source power at each cell.
It uses package dimensions and relative power patterns from a library
built on S4 inputs. For patterns outside the library, it applies a rule
based on the layout.

Each network computes gates from geometry, material properties, and
cooling at multiple resolutions. With the gates fixed, the U-Net is
linear in the recovered source channels. All five networks use
log-transformed conductivity and cooling properties in their gates.
Three share the basic configuration. A fourth adds package dimensions to
the gates and scales two source channels by the inverse of the package
area and the inverse of its square root. The fifth adds the logarithm of
estimated inverse chiplet area to its gates. Each network adds ambient
temperature and a uniform rise equal to total recovered power times
convection resistance. All 40 predictions across five networks and eight
views receive equal weight.

![[Uncaptioned
image]](arxiv-2612-34105v1--eadee2e8c5be.figures/figure-25.webp)

Fig. 12: Architecture of the Solo+S5-3 predictor from the S5-feedback
setting. The dashed arrow denotes geometry-dependent gating. The symbols
$`Q`$ and $`R`$ denote the total recovered source power and convection
resistance. The ensemble includes three members with the basic
log-property gates, one with size-scaled sources, and one with an
inverse-area feature.

## Appendix J Task Prompts

Prompt A1 gives the full Solo task. Prompts A2–A7 show the paragraphs
that change relative to the indicated setting. The prompts retain the
workspace name ThermalBench. Blue text marks settings that vary across
runs. We omit the server profile appended at launch, which specifies
cluster paths, the scheduler command, and GPU limits.

![](arxiv-2612-34105v1--eadee2e8c5be.figures/inline-4.svg)

![](arxiv-2612-34105v1--eadee2e8c5be.figures/inline-5.svg)

![](arxiv-2612-34105v1--eadee2e8c5be.figures/inline-6.svg)

![](arxiv-2612-34105v1--eadee2e8c5be.figures/inline-7.svg)

![](arxiv-2612-34105v1--eadee2e8c5be.figures/inline-8.svg)

![](arxiv-2612-34105v1--eadee2e8c5be.figures/inline-9.svg)

![](arxiv-2612-34105v1--eadee2e8c5be.figures/inline-10.svg)

![](arxiv-2612-34105v1--eadee2e8c5be.figures/inline-11.svg)
