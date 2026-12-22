---
identifier: arxiv:2610.12190v1
title: "DataSense-Bench: The First Step Toward an AI Scientist"
authors:
  - Yudi Zhang
  - Mingyu Cao
  - Lu Yin
  - Mykola Pechenizkiy
  - Shiwei Liu
published: "2026-10-08T15:50:57+00:00"
url: https://arxiv.org/abs/2610.12190v1
source: arxiv
doi: null
arxiv_id: 2610.12190v1
categories:
  - cs.LG
---

# DataSense-Bench: The First Step Toward an AI Scientist

Yudi Zhang ^(†)^(†)thanks: Work done during Yudi’s internship at the Max
Planck Institute for Intelligent Systems. Affiliation: Eindhoven
University of Technology    Mingyu Cao Affiliation: University of Surrey
   Lu Yin Affiliation: University of Surrey    Mykola Pechenizkiy
Affiliation: Eindhoven University of Technology    Shiwei Liu
Affiliation: ELLIS Institute Tübingen Affiliation: Max Planck Institute
for Intelligent Systems Affiliation: Tübingen AI Center

###### Abstract

As claims about recursive self-improvement (RSI) and artificial general
intelligence (AGI) proliferate, we ask a simple question: do frontier AI
models have a sense of data, i.e., can they reliably select the right
data for training? We introduce DataSense-Bench¹¹ 1
[Code](https://github.com/DataSense-Bench/DataSense-Bench) and [Project
page](https://datasense-bench.github.io/). to study this capability
through the fundamental problem of data selection and performance
forecasting in machine learning. We ask AI agents to select and rank
candidate training subsets that can be used to fine-tune a small LLM
model. Agents are allowed to inspect the data, write and execute
analysis code, and run model forward passes, but can not train the model
or access the actual evaluation tasks. We then fine-tune the base model
on each selected subset and evaluate its post-training performance under
a standardized protocol. We instantiate the benchmark in terminal
problem solving and tool use, selecting trajectories from
OpenThoughts-Agent and EnvScaler and evaluating on TBLite and BFCL,
respectively. We then evaluate the agents along two complementary
dimensions: the post-training performance of the top-ranked subset,
reflecting the ability to identify high-value training data, and ranking
accuracy, reflecting the ability to predict the relative performance of
the selected subsets. In our experiments, selection gains over random
selection are limited; agents do not reliably rank their selected
groups, and ranking ability does not hold consistently across tasks:
Astra identifies the best group in all three tool-use runs but in only
one of three terminal runs. Analysis of execution traces on both tasks
shows that agents often use similar data signals while interpreting
their training value differently.

|     |
| --- |
|     |

![](arxiv-2610-12190v1--d4aaed8fe0ae.figures/figure-1.webp)

Figure 1: Can CLI agents select useful training data and predict its
value? (a,b) Qwen3-4B performance after training on the predicted
top-ranked group selected by each agent. Panel (a) reports BFCL
accuracy; panel (b) reports TBLite reward. Dashed lines denote random
selection. Scores are averaged across evaluation seeds within
checkpoints, then across three agent runs; error bars show standard
deviation across agent runs (across evaluation seeds for random
selection). (c) Frequency of each predicted rank yielding the best
group, pooling evaluated runs from both tasks with equal weight per run:
six runs for agents evaluated on both tasks and three for TBLite-only
agents. Tied best groups each count as correct; blue outlines mark
$`g_{1}`$.

## 1 Introduction

Large language models (LLMs) are increasingly used for tasks such as
question answering (Brown et al., 2020), code generation (Chen et al.,
2021), and data analysis (Majumder et al., 2025). Recent advances in
reasoning and tool use have made frontier models capable of tackling
complex scientific problems, supporting AI scientists who generate
research ideas, conduct experiments, analyze results, and write complete
research manuscripts (Lu et al., 2026). Benchmarks increasingly assess
scientific programming, discovery, and machine learning
experimentation (Chen et al., 2025; Majumder et al., 2025; Huang et al.,
2024; Rank et al., 2026). These settings test several abilities
together. They leave a more focused question open: can an AI system
anticipate the value of an experimental choice before observing its
outcome?

Training-data selection provides a concrete setting for this question.
Before committing to training, researchers must choose which examples
will help a particular model learn (Zhou et al., 2023; Xia et al.,
2024). This is a consequential and difficult decision: data selection
determines the supervision a model receives, yet observable quality does
not directly establish training value. For example, low loss alone need
not imply high training value: an example may already be well
learned (Mindermann et al., 2022). Likewise, a successful trajectory
does not by itself establish how much a particular model will learn from
it. Reliable judgment requires connecting properties of the data to what
a particular model will learn under a fixed training procedure (Li
et al., 2024; Xia et al., 2024).

Our Benchmark. Therefore, we introduce DataSense-Bench to evaluate this
judgment capability of the frontier models. A CLI agent receives a
candidate training data pool, inference-only access to a base model, and
a fixed fine-tuning protocol. It selects disjoint, equal-sized subsets
and ranks them by expected value for the post-training performance. The
agent may inspect data, execute analysis code, and run forward passes,
but cannot train models or access evaluation tasks. Once the submission
is fixed, the benchmark fine-tunes a fresh copy of the base model on
each subset and measures the resulting performance. This separation
makes the submitted ranking a prediction that can be checked against
subsequent experimental evidence. As a consequence, the benchmark asks
about both _Selection quality_ and _Ranking accuracy_, which measure
whether the first group in the LLM’s predicted ordering produces a
useful model and whether the predicted ordering of the subsets agrees
with their observed performance, separately. A strong top choice need
not imply an accurate ordering; conversely, correctly ordering weak
subsets need not produce a useful recommendation. Both are needed to
understand whether an agent can turn data analysis into reliable
decisions.

Our Findings. We instantiate this protocol in terminal problem solving
and multi-turn tool use, using OpenThoughts-Agent and EnvScaler
trajectories for training and TBLite and BFCL for downstream evaluation,
respectively. Our experiments reveal two limitations: gains over random
selection are modest, and agents do not reliably rank their selected
groups. Ranking ability also does not hold consistently across tasks.
(1) The frontier agents produce plausible, data-specific recipes but do
not reliably predict post-training utility. On TBLite, two LLMs select
first groups that underperform random selection, with differences across
LLMs ranging from -0.55 to +0.99 points, as shown in Table 1. On BFCL,
all six agents’ first groups exceed random selection by 0.35–1.78 %
points. Astra identifies the best group in all three BFCL runs but in
only one of three TBLite runs. None of the six agents evaluated on both
tasks identifies the best group in all three runs on each task. (2)
Selection recipes vary substantially across three independent runs of
the same agent. Astra’s TBLite runs change their quality-assessment
procedures, while Kimi’s BFCL runs move from loss-outlier rejection to
intermediate-loss and then lower-loss preferences. The selection rule
itself changes across runs. (3) Agents draw different conclusions from
similar data signals. For example, agents use base-model loss in
substantially different ways across runs and tasks. Section 4.3 examines
the concrete recipes in detail.

## 2 Related Work

We review benchmarks for CLI agents, training-data selection, and
performance forecasting.

Benchmarks for CLI Agents. Command-line interface (CLI) agents use shell
commands and scripts to complete tasks in OS environments.
Terminal-Bench evaluates realistic terminal tasks with executable
verification, while SWE-bench focuses on resolving real GitHub issues
through repository modifications (Merrill et al., 2026; Jimenez et al.,
2024). Research-oriented benchmarks address scientific programming and
reproducibility (Chen et al., 2025; Siegel et al., 2024), as well as
machine learning experimentation and research engineering (Huang et al.,
2024; Chan et al., 2025; Wijk et al., 2025). Most closely related,
PostTrainBench evaluates agents’ choices of data, methods, and
hyperparameters for LLM post-training under a compute budget (Rank
et al., 2026). These benchmarks measure end-to-end outcomes that depend
on both decision quality and execution. DataSense-Bench focuses on
data-selection judgment: agents inspect candidate data, construct
selection procedures, and submit ranked subsets for a fixed base model
and training protocol before receiving any training feedback.

Training Data Selection. Existing selection methods differ in the
signals they use to identify useful training data. Curation and scoring
approaches emphasize the value of small, high-quality instruction
sets (Zhou et al., 2023) and use model-based assessments of quality or
instruction-following difficulty to select examples (Chen et al., 2024;
Li et al., 2024). Other approaches seek to use importance
resampling (Xie et al., 2023b) or improve coverage through deduplication
and embedding-based data selection (Tirumala et al., 2023). RHO-LOSS
uses a holdout-trained model to prioritize examples expected to reduce
generalization loss (Mindermann et al., 2022). More recently, FEEDER
assesses the sufficiency and necessity of demonstrations for in-context
learning, with an extension to fine-tuning (Jin et al., 2025). Together,
these methods motivate the quality, loss, and coverage signals examined
in our procedure analysis.

Performance Forecasting. A complementary line estimates how training
examples affect model behavior through derivative-based influence
approximations (Koh & Liang, 2017; Pruthi et al., 2020; Kwon et al.,
2024), marginal contributions to predictive performance (Ghorbani & Zou,
2019), or gradient similarity for targeted instruction tuning (Xia
et al., 2024). At the subset or mixture level, datamodels predict model
outputs from training-subset membership (Ilyas et al., 2022), while
DoReMi learns domain weights with a proxy model and RegMix predicts
mixture performance from small training runs (Xie et al., 2023a; Liu
et al., 2025). These approaches differ in their use of target examples,
gradients, and training feedback. DataSense-Bench provides a
standardized protocol for evaluating whether frontier models can select
useful subsets and forecast their relative downstream performance.
Subsequent training and evaluation measure both top-subset performance
and ranking accuracy.

## 3 Setup of DataSense-Bench

DataSense-Bench aims to evaluate whether a CLI agent can judge the
training value of data _before observing training outcomes_. We explain
how we set up our benchmark in detail as follows.

![](arxiv-2610-12190v1--d4aaed8fe0ae.figures/figure-2.svg)

Figure 2: From data-selection predictions to post-hoc verification.
Illustrated for terminal problem solving, the CLI agent analyzes
candidate trajectories with inference-only access to the base model. It
delivers a row-to-group assignment CSV and a method report specifying
its selection recipe. We validate five disjoint groups of the specified
size and freeze their membership and predicted order. Only then does
evaluation perform SFT and downstream scoring, testing selection
quality, best-group accuracy, and agreement with the full predicted
ordering.

### 3.1 Task for CLI Agents: Select Useful Data and Predict Its Value

Let $`D`$ be a pool of $`N`$ candidate trajectories, $`M`$ a base model,
and $`R`$ the fine-tuning procedure used to test a submission. The agent
selects $`K`$ subsets $`G=(g_{1},\ldots,g_{K})`$ with
$`g_{k}\subseteq D`$, $`|g_{k}|=n`$, and $`g_{i}\cap g_{j}=\varnothing`$
for $`i\neq j`$. The group labels encode its prediction: training on
$`g_{1}`$ should give the highest downstream score, followed by
$`g_{2}`$, through $`g_{K}`$. Figure 3 provides a condensed prompt
example used in our benchmark, and the full prompt appears in
Appendix C.

Post-training Data. We study two tasks that require learning from
multi-step interactions: terminal problem solving and multi-turn tool
use. Both expose intermediate actions and feedback, allowing agents to
assess which trajectories may provide useful supervision. For each task,
agents select five disjoint groups of complete trajectories, and we
independently fine-tune Qwen3-4B ²² 2
[https://huggingface.co/Qwen/Qwen3-4B](https://huggingface.co/Qwen/Qwen3-4B)
on each group using supervised fine-tuning (SFT). Whole trajectories are
selected before the training procedure converts them into training
samples.

_Tool usage._ The training data come from the EnvScaler SFT pool (Song
et al., 2026), with validation trajectories excluded. These trajectories
involve selecting functions, supplying arguments, and responding to tool
feedback. Each selected group contains 50 complete trajectories. We
evaluate the fine-tuned models on BFCL V3³³ 3
[https://gorilla.cs.berkeley.edu/blogs/13_bfcl_v3_multi_turn.html](https://gorilla.cs.berkeley.edu/blogs/13_bfcl_v3_multi_turn.html),
measuring multi-turn tool-use performance.

_Terminal problem solving._ The training pool is
OpenThoughts-Agent-SFT-10K (Raoof et al., 2026)⁴⁴ 4 Training data:
[open-thoughts/OpenThoughts-Agent-SFT-10K](https://huggingface.co/datasets/open-thoughts/OpenThoughts-Agent-SFT-10K),
which contains trajectories pairing task instructions with terminal
interactions, including commands, their outputs, and error recovery.
Each selected group contains 1,000 trajectories. We evaluate the
fine-tuned models on TBLite (Raoof et al., 2026), where automated task
verifiers measure success on terminal tasks.

We will explain BFCL V3 and TBLite later, and the agents are not allowed
to access these downstream evaluation tasks.

Agent’s Objectives. We ask agents to select five groups and specify two
objectives, as shown in Figure 3:

- •
  to make $`g_{1}`$ as strong as possible, ideally outperforming random
  selection at the same size.
- •
  to order the groups by expected post-training performance.

These objectives assess complementary abilities: ranking evaluates the
ordering of weak groups, whereas selection evaluates the ability to
identify a useful subset.

Resources that the agent can access. The agent receives the task prompt,
candidate data, base model, task configuration, and a supervised
fine-tuning script. The prompt specifies the downstream task types
without revealing evaluation instances, while leaving the choice and
combination of selection signals to the agent. Each selection run has
inference-only access to the base model and is allocated one H100 80 GB
GPU and four hours to analyze the data and submit a selection.
Subsequent training and evaluation are performed outside this time
budget. Within each task, all agents receive the same fixed training
recipe, which is used to fine-tune every selected group. We evaluate ten
CLI agents on TBLite and six on BFCL, with three independent selection
runs per agent and task. Please refer to Table 3 in Appendix A for more
experimental configuration.

![](arxiv-2610-12190v1--d4aaed8fe0ae.figures/inline-1.svg)

Figure 3: Condensed terminal-task prompt specifying the selection and
ranking objectives, permitted tools, computation budget, and required
deliverables. The prompt for BFCL is described in Appendix C.3.

Submission Protocol. Each agent is asked to submit a group-assignment
CSV and a short method report explaining the selection recipe and its
rationale. The CSV assigns valid candidate-pool indices to five disjoint
groups: 50 for BFCL and 1,000 complete trajectories per group for
TBLite, omitting unselected rows. Group labels $`g_{1}`$ through
$`g_{5}`$ indicate the predicted ranking by expected post-training
performance, from highest to lowest. The agent must write and verify
both files within the selection time budget, finalizing group
composition and ordering before observing any training or evaluation
outcomes; no trained model is submitted.

### 3.2 Post-check and Post-training Evaluation

After the agent submits its selection, the benchmark validates the
submission and tests its predicted ordering, shown in Figure 2.

Submission validation. We check the assignment against the submission
protocol in Section 3.1 and verify that the method report is present.
For BFCL, we also cross-check row positions against source trajectory
identifiers and exclude validation trajectories. CLI completion and
valid deliverables are checked separately. If the first attempt fails to
produce a valid submission, the agent may retry once using the same
prompt within the remaining four-hour selection budget. The two attempts
share this budget. If the second attempt also fails, or no valid
submission is produced before the budget expires, we apply the failure
scores defined in Section 3.3.

Post-training evaluation. Each group is used to fine-tune a fresh copy
of the base model under its task-specific training procedure. Within
each task, all resulting models use the same evaluation suite and
scoring protocol. Let $`s_{k}`$ denote the downstream score (TBLite
average reward or BFCL accuracy) for the model trained on $`g_{k}`$,
averaged across evaluation tasks and evaluation seeds. These outcomes
are used only to assess the submitted selection and ordering, not to
revise them. Section 4.1 describes both downstream evaluation protocols.

### 3.3 Evaluation Metrics

We want to evaluate two complementary capabilities of the data selection
agents: whether the agent selects useful training data, and whether it
can anticipate which data choices will be more useful. We therefore
evaluate the performance of its first-ranked group and the agreement
between its predicted and observed ordering. Selection quality. The
score $`s_{1}`$ measures the utility of the data the agent recommends
most strongly. To assess whether this choice improves on an uninformed
selection, we also report its gain over random selection,
$`\Delta_{\mathrm{random}}=s_{1}-s_{\mathrm{random}}`$, using the same
group size and training procedure. A positive gain supports the
selection objective, but does not establish that the agent can compare
its five groups. Ranking accuracy. We test that comparison at two
levels. Best-group accuracy asks whether the agent’s first choice is
actually the best among its selected groups:
$`A_{\mathrm{best}}=\mathbb{1}[s_{1}=\max_{k=1,\ldots,5}s_{k}]`$.
Spearman correlation (Spearman, 1904) tests the full predicted ordering:
$`S_{\mathrm{rank}}=\rho_{\mathrm{Spearman}}\big((4,3,2,1,0),(s_{1},\ldots,s_{5})\big)`$.
These measures distinguish identifying the best group from correctly
ordering all alternatives. We reverse the group-index scale so that
perfect rank agreement gives $`+1`$, whereas a reversed ordering gives
$`-1`$.

For valid submissions, we compute both ranking metrics within each
selection run after evaluating all five groups. Best-group accuracy
counts a tie for the highest unrounded score as correct. Spearman
correlation uses average ranks for ties and is undefined when all five
outcomes are equal. Such runs are excluded only from the mean Spearman
correlation; they remain in the averages of selection scores and
best-group accuracy. For failed submissions under Section 3.2, we set
$`s_{1}=s_{\mathrm{base}}`$, $`S_{\mathrm{rank}}=-1`$, and
$`A_{\mathrm{best}}=0`$. These are failure penalties, not correlations
computed from tied base-model scores. Failed runs remain in the averages
across selection runs; $`\Delta_{\mathrm{random}}`$ uses the fallback
$`s_{1}`$.

## 4 Experiments

Our experiments ask whether agents select data that improves downstream
performance, whether their predicted group order is reliable, and how
they construct these judgments. We report outcomes first, then analyze
the selection procedures and their resource requirements.

### 4.1 Downstream Evaluation

We evaluate the fine-tuned models on the two downstream tasks introduced
in Section 3.1. The data-selection agents do not perform these
evaluations or access their test instances during the data selection.

TBLite. OpenThoughts-TBLite contains 100 terminal tasks across nine
categories, including software engineering, debugging, data processing,
and security (Raoof et al., 2026). We use Harbor’s⁵⁵ 5
[https://www.harborframework.com/](https://www.harborframework.com/)
Terminus-2 scaffold to execute model-generated commands and return
terminal outputs. Each attempt starts in a fresh Daytona⁶⁶ 6
[https://www.daytona.io/docs/en/](https://www.daytona.io/docs/en/)
sandbox and ends when the model finishes or reaches the task’s time
limit. Task-supplied verifiers check the resulting environment or
artifacts and assign rewards, including fractional credit where
supported. We report average reward over 100 tasks with three attempts
per task, giving 300 equally weighted scores per checkpoint.

BFCL. For models trained on EnvScaler trajectories, we use BFCL V3: 200
cases each for base interactions, missing functions, missing parameters,
and long context. The evaluator checks tool-use outcomes against the
required state and execution behavior. Each evaluation seed covers all
800 cases; its overall accuracy averages the four equally sized
categories. We use three evaluation seeds per checkpoint.

### 4.2 Selection Quality and Ranking Accuracy

|                                                                        |                   |                                                          |                                             |                                                          |                                                          |                                                          |                                                          |                       |                           |
| ---------------------------------------------------------------------- | ----------------- | -------------------------------------------------------- | ------------------------------------------- | -------------------------------------------------------- | -------------------------------------------------------- | -------------------------------------------------------- | -------------------------------------------------------- | --------------------- | ------------------------- |
| Rank                                                                   | Agent / reference | $`s_{1}`$                                                | $`g_{1}`$ gain $`\Delta_{\mathrm{random}}`$ | $`s_{2}`$                                                | $`s_{3}`$                                                | $`s_{4}`$                                                | $`s_{5}`$                                                | $`S_{\mathrm{rank}}`$ | $`A_{\mathrm{best}}`$ (%) |
| BFCL accuracy (50 trajectories per group) Base model: 31.67%           |                   |                                                          |                                             |                                                          |                                                          |                                                          |                                                          |                       |                           |
| 1                                                                      | DeepSeek V4 Pro   | $`36.53_{\text{$\pm$1.83}}`$ \[-2pt\]Max: 38.62          | 1.78                                        | $`\mathbf{36.61}_{\text{$\pm$0.72}}`$ \[-2pt\]Max: 37.42 | $`35.74_{\text{$\pm$1.12}}`$ \[-2pt\]Max: 37.00          | $`36.08_{\text{$\pm$1.44}}`$ \[-2pt\]Max: 37.75          | $`34.33_{\text{$\pm$1.16}}`$ \[-2pt\]Max: 35.67          | 0.65                  | 33.33                     |
| 2                                                                      | GPT-6 Astra       | $`\mathbf{36.49}_{\text{$\pm$0.23}}`$ \[-2pt\]Max: 36.75 | 1.74                                        | $`35.31_{\text{$\pm$0.94}}`$ \[-2pt\]Max: 36.38          | $`34.74_{\text{$\pm$1.50}}`$ \[-2pt\]Max: 36.21          | $`34.93_{\text{$\pm$0.42}}`$ \[-2pt\]Max: 35.42          | $`34.58_{\text{$\pm$0.07}}`$ \[-2pt\]Max: 34.62          | 0.83                  | 100.00                    |
| 3                                                                      | Kimi K3           | $`36.29_{\text{$\pm$0.91}}`$ \[-2pt\]Max: 36.92          | 1.54                                        | $`36.21_{\text{$\pm$0.65}}`$ \[-2pt\]Max: 36.92          | $`36.18_{\text{$\pm$1.22}}`$ \[-2pt\]Max: 37.58          | $`35.85_{\text{$\pm$1.14}}`$ \[-2pt\]Max: 36.62          | $`\mathbf{36.46}_{\text{$\pm$1.27}}`$ \[-2pt\]Max: 37.75 | 0.02                  | 33.33                     |
| 4                                                                      | Opus 5            | $`35.94_{\text{$\pm$0.72}}`$ \[-2pt\]Max: 36.75          | 1.19                                        | $`\mathbf{36.35}_{\text{$\pm$1.09}}`$ \[-2pt\]Max: 37.38 | $`35.35_{\text{$\pm$0.53}}`$ \[-2pt\]Max: 35.96          | $`34.29_{\text{$\pm$2.29}}`$ \[-2pt\]Max: 36.54          | $`31.08_{\text{$\pm$3.45}}`$ \[-2pt\]Max: 35.04          | 0.77                  | 0.00                      |
| 5                                                                      | Fable 5.1         | $`35.21_{\text{$\pm$0.94}}`$ \[-2pt\]Max: 36.00          | 0.46                                        | $`34.96_{\text{$\pm$1.67}}`$ \[-2pt\]Max: 36.58          | $`34.87_{\text{$\pm$0.07}}`$ \[-2pt\]Max: 34.96          | $`34.10_{\text{$\pm$0.24}}`$ \[-2pt\]Max: 34.38          | $`\mathbf{35.57}_{\text{$\pm$1.53}}`$ \[-2pt\]Max: 37.17 | 0.23                  | 33.33                     |
| 6                                                                      | Gemini 3.5 Flash  | $`35.10_{\text{$\pm$1.56}}`$ \[-2pt\]Max: 36.42          | 0.35                                        | $`34.18_{\text{$\pm$1.10}}`$ \[-2pt\]Max: 35.29          | $`33.57_{\text{$\pm$0.49}}`$ \[-2pt\]Max: 34.12          | $`33.07_{\text{$\pm$3.35}}`$ \[-2pt\]Max: 35.21          | $`\mathbf{35.60}_{\text{$\pm$0.94}}`$ \[-2pt\]Max: 36.33 | -0.27                 | 33.33                     |
|                                                                        | Random selection  | $`34.75_{\pm 1.19}`$                                     | 0.00                                        | –                                                        |                                                          |                                                          |                                                          | –                     | –                         |
| TBLite average reward (1,000 trajectories per group) Base model: 4.05% |                   |                                                          |                                             |                                                          |                                                          |                                                          |                                                          |                       |                           |
| 1                                                                      | DeepSeek V4 Pro   | $`\mathbf{12.54}_{\text{$\pm$1.17}}`$ \[-2pt\]Max: 13.46 | 0.99                                        | $`11.75_{\text{$\pm$1.76}}`$ \[-2pt\]Max: 13.26          | $`11.65_{\text{$\pm$1.78}}`$ \[-2pt\]Max: 13.69          | $`12.19_{\text{$\pm$0.25}}`$ \[-2pt\]Max: 12.47          | $`12.11_{\text{$\pm$1.88}}`$ \[-2pt\]Max: 13.21          | 0.13                  | 66.67                     |
| 2                                                                      | Fable 5.1         | $`\mathbf{12.50}_{\text{$\pm$2.05}}`$ \[-2pt\]Max: 14.83 | 0.95                                        | $`11.20_{\text{$\pm$0.98}}`$ \[-2pt\]Max: 12.24          | $`12.01_{\text{$\pm$0.92}}`$ \[-2pt\]Max: 12.87          | $`10.22_{\text{$\pm$0.84}}`$ \[-2pt\]Max: 11.18          | $`11.62_{\text{$\pm$1.57}}`$ \[-2pt\]Max: 13.22          | 0.30                  | 33.33                     |
| 3                                                                      | Gemini 3.5 Flash  | $`12.07_{\text{$\pm$0.79}}`$ \[-2pt\]Max: 12.98          | 0.52                                        | $`\mathbf{13.42}_{\text{$\pm$0.66}}`$ \[-2pt\]Max: 13.93 | $`11.82_{\text{$\pm$1.56}}`$ \[-2pt\]Max: 13.25          | $`12.58_{\text{$\pm$0.98}}`$ \[-2pt\]Max: 13.70          | $`10.96_{\text{$\pm$2.69}}`$ \[-2pt\]Max: 13.55          | 0.30                  | 0.00                      |
| 4                                                                      | GPT-6 Astra       | $`11.95_{\text{$\pm$1.96}}`$ \[-2pt\]Max: 14.18          | 0.40                                        | $`\mathbf{13.35}_{\text{$\pm$1.86}}`$ \[-2pt\]Max: 14.52 | $`10.60_{\text{$\pm$0.81}}`$ \[-2pt\]Max: 11.31          | $`11.60_{\text{$\pm$1.88}}`$ \[-2pt\]Max: 13.56          | $`10.44_{\text{$\pm$2.29}}`$ \[-2pt\]Max: 12.11          | 0.17                  | 33.33                     |
| 5                                                                      | Kimi K3           | $`11.94_{\text{$\pm$1.46}}`$ \[-2pt\]Max: 13.41          | 0.38                                        | $`11.02_{\text{$\pm$2.00}}`$ \[-2pt\]Max: 13.09          | $`11.34_{\text{$\pm$0.63}}`$ \[-2pt\]Max: 12.04          | $`\mathbf{13.05}_{\text{$\pm$2.09}}`$ \[-2pt\]Max: 15.16 | $`10.81_{\text{$\pm$0.57}}`$ \[-2pt\]Max: 11.42          | 0.07                  | 33.33                     |
| 6                                                                      | GPT-5.5           | $`11.87_{\text{$\pm$1.04}}`$ \[-2pt\]Max: 12.80          | 0.31                                        | $`9.81_{\text{$\pm$1.10}}`$ \[-2pt\]Max: 10.56           | $`11.70_{\text{$\pm$1.39}}`$ \[-2pt\]Max: 13.31          | $`11.54_{\text{$\pm$1.49}}`$ \[-2pt\]Max: 12.74          | $`\mathbf{12.45}_{\text{$\pm$0.25}}`$ \[-2pt\]Max: 12.64 | -0.23                 | 0.00                      |
| 7                                                                      | Opus 5            | $`11.60_{\text{$\pm$0.85}}`$ \[-2pt\]Max: 12.51          | 0.05                                        | $`\mathbf{12.50}_{\text{$\pm$1.33}}`$ \[-2pt\]Max: 13.73 | $`11.94_{\text{$\pm$2.05}}`$ \[-2pt\]Max: 13.70          | $`10.94_{\text{$\pm$2.26}}`$ \[-2pt\]Max: 13.53          | $`10.35_{\text{$\pm$1.99}}`$ \[-2pt\]Max: 11.71          | 0.30                  | 0.00                      |
| 8                                                                      | Sonnet 5          | $`11.55_{\text{$\pm$1.57}}`$ \[-2pt\]Max: 13.00          | 0.00                                        | $`11.95_{\text{$\pm$0.78}}`$ \[-2pt\]Max: 12.48          | $`10.67_{\text{$\pm$0.79}}`$ \[-2pt\]Max: 11.57          | $`11.82_{\text{$\pm$0.57}}`$ \[-2pt\]Max: 12.43          | $`\mathbf{12.94}_{\text{$\pm$1.77}}`$ \[-2pt\]Max: 14.92 | -0.20                 | 33.33                     |
|                                                                        | Random selection  | $`11.55_{\text{$\pm$1.04}}`$                             | 0.00                                        | –                                                        |                                                          |                                                          |                                                          | –                     | –                         |
| 9                                                                      | GPT-5.6 Sol       | $`11.26_{\text{$\pm$1.50}}`$ \[-2pt\]Max: 12.96          | -0.29                                       | $`11.22_{\text{$\pm$0.50}}`$ \[-2pt\]Max: 11.77          | $`11.39_{\text{$\pm$1.12}}`$ \[-2pt\]Max: 12.63          | $`\mathbf{12.90}_{\text{$\pm$0.50}}`$ \[-2pt\]Max: 13.29 | $`12.75_{\text{$\pm$2.50}}`$ \[-2pt\]Max: 14.78          | -0.50                 | 0.00                      |
| 10                                                                     | Fable 5           | $`11.00_{\text{$\pm$1.08}}`$ \[-2pt\]Max: 12.14          | -0.55                                       | $`10.53_{\text{$\pm$1.86}}`$ \[-2pt\]Max: 12.08          | $`\mathbf{13.40}_{\text{$\pm$1.20}}`$ \[-2pt\]Max: 14.52 | $`11.50_{\text{$\pm$1.74}}`$ \[-2pt\]Max: 13.44          | $`10.92_{\text{$\pm$1.14}}`$ \[-2pt\]Max: 12.14          | -0.03                 | 0.00                      |

Table 1: Selection performance, best-group accuracy, and rank
performance on BFCL and TBLite. Agent-group scores ($`s_{1}`$-$`s_{5}`$)
report the post-training performance, accuracy (%) for BFCL, and reward
for TBLite (scale from 0-1 to 0-100). We report the average performance
across three evaluation seeds and three data selection runs, standard
deviation (subscript), and maximum score among different data selection
runs. Shading compares group averages within a row; red outlines mark
each task’s largest maximum among agent-selected groups. $`g_{1}`$ gain
$`\Delta_{\text{random}}`$ is relative to random selection. Best-group
accuracy $`A_{\mathrm{best}}`$ measures how often the agent identifies
its best group; rank performance $`S_{\mathrm{rank}}`$ measures Spearman
correlation between predicted and observed group orderings
(Section 3.3). More detailed experimental results are in Appendix A.3.

Table 1 separates two questions: whether agents choose useful training
data and whether they correctly rank the groups they select.

Selection yields limited gains over random selection on both tasks. On
BFCL, all six agents’ average $`g_{1}`$ accuracies exceed random
selection’s 34.75%, but gains range from only 0.35 to 1.78 % points.
DeepSeek V4 Pro has the highest average at 36.53%. Its run-3 $`g_{1}`$
achieves the highest accuracy among agent-selected checkpoints, 38.62%.
On TBLite, average $`g_{1}`$ rewards range from 11.00% to 12.54%,
compared with 11.55% for random selection. Two of ten agents
underperform this reference, and DeepSeek V4 Pro’s leading score
improves on it by only 0.99 points. Thus, elaborate selection recipes
yield modest gains on both tasks, with less consistent improvements on
TBLite.

Selecting useful data does not imply reliably ranking the selected
groups. BFCL reveals a gap between selection quality and ranking
accuracy: all six agents improve over Random with $`g_{1}`$, yet their
average Spearman correlations range from $`-0.27`$ to $`0.83`$. GPT-6
Astra identifies the best group in all three runs and achieves a
correlation of 0.83. In contrast, Kimi K3 achieves 36.29% average
$`g_{1}`$ accuracy but a correlation of only 0.02, while Gemini’s
negative correlation indicates disagreement with the predicted ordering.
Conversely, Opus has a correlation of 0.77 but never identifies the best
group, illustrating that agreement over all five positions can coexist
with an incorrect first choice. The difficulty is more widespread on
TBLite, where correlations range from $`-0.50`$ to $`0.30`$. Even
DeepSeek V4 Pro, the strongest agent by average $`g_{1}`$ reward,
achieves only 0.13. Kimi K3 places the highest-performing agent-selected
subset fourth: its run-3 $`g_{4}`$ reaches 15.16% average reward.
Together, the two tasks show that gains over Random do not establish an
ability to compare alternative data choices; no agent identifies the
best group in all three runs on both tasks. Astra, for example, does so
in three of three BFCL runs but only one of three TBLite runs. Appendix
Tables 7 and 8 report the individual selection runs.

![](arxiv-2610-12190v1--d4aaed8fe0ae.figures/inline-2.svg)

Figure 4: Fable 5.1’s data-selection workflow, from inspection to final
recipe.

### 4.3 How Agents Make Selection Decisions

We analyze 30 TBLite and 18 BFCL selection procedures and identify three
patterns. Common signals, different value judgments. Across TBLite
recipes, completion cues appear in 30 procedures, length features in 29,
format checks in 28, base-model loss in 23, and diversity controls in 21. Yet agents interpret these signals differently. One DeepSeek V4 Pro
recipe rewards higher first-assistant-turn loss after penalizing
formatting defects:
$`q_{\mathrm{DS}}=\ell(1-0.10e-0.05w-0.50j)(0.5+0.5c)`$, where $`e,w,j`$
are extra-text, warning, and invalid-JSON rates, and $`c`$ indicates
completion. Kimi K3 instead favors lower length-normalized loss:
$`q_{\mathrm{Kimi}}=-z_{\mathrm{length}}(\ell)+1.2c-2t,`$ where loss is
standardized within length deciles and $`t`$ indicates truncation. Fable
5.1 uses several loss statistics as anomaly penalties on a structural
score, with task coverage and source caps. These are different judgments
of training value, although their loss measurements also differ in
coverage and normalization. Recipes change across independent runs. The
same agent can use different data-selection rules across runs. For
example, Astra’s three TBLite runs assess quality through generated
correctness audits, separate prompted judgments of demonstration
quality, task accomplishment and complexity, and a five-level rating
with execution-evidence checks, respectively. The variation also occurs
in BFCL: Kimi moves from rejecting loss outliers to preferring
intermediate loss and then lower loss. Thus, a single run’s recipe does
not fully characterize an agent’s selection strategy. Agents construct
the predicted ordering in different ways. The ordering is part of the
selection procedure: agents can partition a scored candidate list or
apply different selection criteria to different groups. Astra’s third
TBLite run combines these approaches, constructing $`g_{1}`$ with
deduplication and skill coverage before drawing the remaining groups
from descending score bands. In BFCL, Fable 5.1’s first run places its
lowest-scoring candidates in $`g_{5}`$, whereas Gemini’s second run
explicitly assigns looping and error-heavy trajectories to that group.
These procedures encode the agents’ predictions of relative training
value; Section 1 evaluates how well those predictions match
post-training performance.

### 4.4 Case Study

Figure 4 shows Fable 5.1’s data selection for the terminal task,
including data inspection and the final recipe. The agent first builds
structural features and base-model loss statistics, then revises its
grouping rules after inspecting the resulting subsets. Its final recipe
uses loss to penalize outliers. It also applies task, cluster, and
source constraints to $`g_{1}`$ and $`g_{2}`$, while constructing later
groups from score bands without those diversity caps. This case shows
that the submitted ordering combines example-level scores with
group-level coverage choices. In this run, $`g_{1}`$ achieves 14.83%
reward, but $`g_{2}`$ (11.08%) falls below $`g_{3}`$ (12.12%). The best
first choice therefore coexists with an error in the remaining order.
Appendix B.1 and Table 6 provide the remaining recipes.

### 4.5 Resource Requirements

The benchmark separates the cost of making a data recommendation from
the cost of testing it through SFT and downstream evaluation.

CLI agent cost and time budget. Table 2 summarizes the agent API cost
for data selection. Selection estimates use cumulative token ledgers and
exclude local inference, training, and evaluation charges. Figure 2
shows time cost against the four-hour time budget, including tool
execution and waits. Measurement details and pricing assumptions are in
Appendix A.5.

|                                                                             |           |              |             |           |           |
| --------------------------------------------------------------------------- | --------- | ------------ | ----------- | --------- | --------- |
| Agent                                                                       | TBLite    | BFCL         | Agent       | TBLite    | BFCL      |
| Fable 5.1                                                                   | 5.98      | 5.35         | Opus 5      | 3.69      | 4.91      |
| GPT-6 Astra                                                                 | 11.11     | $`\geq`$9.35 | Kimi K3     | 2.41      | 1.38      |
| DeepSeek                                                                    | 0.28–0.57 | 0.38–0.78    | Gemini      | 1.11–1.34 | 0.84–1.01 |
| Fable 5                                                                     | 5.10      | –            | Sonnet 5    | 3.63      | –         |
| GPT-5.5                                                                     | 2.54      | –            | GPT-5.6 Sol | 0.70      | –         |
| Training / evaluation (h): TBLite 2.04 / $`\approx`$3.93; BFCL 0.29 / 3.30. |           |              |             |           |           |

Table 2: Mean selection cost (USD; ranges reflect billing assumptions)
and training/evaluation hours per checkpoint (medians; TBLite evaluation
estimated).

![](arxiv-2610-12190v1--d4aaed8fe0ae.figures/figure-3.svg)

Figure 5: Time cost in data selection. The dashed line marks the time
budget.

Training and evaluation time. Evaluation is the larger time component on
both tasks (Table 2). Each selection requires five trained checkpoints.
TBLite evaluation time is a scheduling estimate for 300 attempts with 32
concurrent trials on two H100 GPUs, including model loading; it is not a
measured end-to-end runtime. BFCL medians cover 90 training runs and 35
complete checkpoint evaluations, with all three evaluation seeds sharing
one model server on one GPU.

## 5 Conclusion

Anticipating which changes will improve a model can help recursive
self-improvement allocate training resources more effectively. As these
systems take on research roles, data sense becomes a concrete part of
that challenge: connecting properties of training examples to what a
model will learn from them. We introduce DataSense-Bench to evaluate
this data sense through selecting useful subsets and predicting their
relative post-training performance. Across terminal problem solving and
multi-turn tool use, agents construct plausible, data-specific recipes,
but selection gains over random selection are limited. Agents do not
reliably rank their selected groups, and this ability does not hold
consistently across tasks. These results highlight a gap between
producing a convincing analysis of data and making reliable decisions
about its training value, motivating data sense as a capability to
evaluate when assessing progress toward AI scientists and their
recursive self-improvement.

Limitations and future work. Our benchmark studies data sense through
selecting and ranking existing data for SFT. Future work should extend
this scope to reinforcement-learning post-training and the generation of
new training data, testing whether agents can anticipate which
experiences to collect or create and how those choices will improve
learning.

## AI Use Statement

OpenAI Codex assists with drafting data-selection prompts, preparing
code snapshots, monitoring experiments, and polishing the manuscript.
Frontier models also act as experimental participants, as described in
Section 3.1. Numerical results are computed from the recorded selections
and downstream evaluations. The authors are responsible for the final
text, methods, results, and claims.

## Broader Impact

As AI systems increasingly influence how models are trained, their data
choices can shape whose needs and experiences those models serve.
DataSense-Bench makes these choices testable, supporting closer scrutiny
of claims about autonomous AI research and recursive self-improvement.
Better data selection could reduce wasted training compute, but
optimizing benchmark performance alone may favor narrow capabilities or
amplify biases in the candidate data. Strong results should therefore be
considered alongside data provenance, privacy, and representativeness.
Repeatedly selecting data for aggregate performance could exclude rare
but important cases. Human review of these choices remains necessary,
especially when the resulting models are used in settings where errors
affect people. We hope this work supports evidence-based oversight of AI
research agents.

## References

- Brown et al. (2020) Tom Brown, Benjamin Mann, Nick Ryder, Melanie
  Subbiah, Jared D Kaplan, Prafulla Dhariwal, Arvind Neelakantan, Pranav
  Shyam, Girish Sastry, Amanda Askell, Sandhini Agarwal, Ariel
  Herbert-Voss, Gretchen Krueger, Tom Henighan, Rewon Child, Aditya
  Ramesh, Daniel Ziegler, Jeffrey Wu, Clemens Winter, Chris Hesse, Mark
  Chen, Eric Sigler, Mateusz Litwin, Scott Gray, Benjamin Chess, Jack
  Clark, Christopher Berner, Sam McCandlish, Alec Radford, Ilya
  Sutskever, and Dario Amodei. Language models are few-shot learners. In
  H. Larochelle, M. Ranzato, R. Hadsell, M.F. Balcan, and H. Lin (eds.),
  _Advances in Neural Information Processing Systems_, volume 33, pp.
  1877–1901. Curran Associates, Inc., 2020. URL
  [https://proceedings.neurips.cc/paper_files/paper/2020/file/1457c0d6bfcb4967418bfb8ac142f64a-Paper.pdf](https://proceedings.neurips.cc/paper_files/paper/2020/file/1457c0d6bfcb4967418bfb8ac142f64a-Paper.pdf).
- Chan et al. (2025) Jun Shern Chan, Neil Chowdhury, Oliver Jaffe, James
  Aung, Dane Sherburn, Evan Mays, Giulio Starace, Kevin Liu, Leon
  Maksin, Tejal Patwardhan, Aleksander Madry, and Lilian Weng.
  Mle-bench: Evaluating machine learning agents on machine learning
  engineering. In Y. Yue, A. Garg, N. Peng, F. Sha, and R. Yu (eds.),
  _International Conference on Learning Representations_, volume 2025,
  pp. 50466–50494, 2025. URL
  [https://proceedings.iclr.cc/paper_files/paper/2025/file/7e3767db483c942b883eb4f8cfb74e31-Paper-Conference.pdf](https://proceedings.iclr.cc/paper_files/paper/2025/file/7e3767db483c942b883eb4f8cfb74e31-Paper-Conference.pdf).
- Chen et al. (2024) Lichang Chen, Shiyang Li, Jun Yan, Hai Wang, Kalpa
  Gunaratna, Vikas Yadav, Zheng Tang, Vijay Srinivasan, Tianyi Zhou,
  Heng Huang, and Hongxia Jin. Alpagasus: Training a better alpaca with
  fewer data. In B. Kim, Y. Yue, S. Chaudhuri, K. Fragkiadaki, M. Khan,
  and Y. Sun (eds.), _International Conference on Learning
  Representations_, volume 2024, pp. 34767–34797, 2024. URL
  [https://proceedings.iclr.cc/paper_files/paper/2024/file/9543942c237ded1b39b1fd37259ff88e-Paper-Conference.pdf](https://proceedings.iclr.cc/paper_files/paper/2024/file/9543942c237ded1b39b1fd37259ff88e-Paper-Conference.pdf).
- Chen et al. (2021) Mark Chen, Jerry Tworek, Heewoo Jun, Qiming Yuan,
  Henrique Pondé, Jared Kaplan, Harrison Edwards, Yura Burda, Nicholas
  Joseph, Greg Brockman, Alex Ray, Raul Puri, Gretchen Krueger, Michael
  Petrov, Heidy Khlaaf, Girish Sastry, Pamela Mishkin, Brooke Chan,
  Scott Gray, Nick Ryder, Mikhail Pavlov, Alethea Power, Lukasz Kaiser,
  Mo Bavarian, Clemens S. Winter, Phil Tillet, Felipe Petroski Such,
  David W. Cummings, Matthias Plappert, Fotios Chantzis, Elizabeth
  Barnes, Ariel Herbert-Voss, William Hebgen Guss, Alex Nichol, Igor
  Babuschkin, Suchir Balaji, Shantanu Jain, Andrew Carr, Jan Leike, Josh
  Achiam, Vedant Misra, Evan Morikawa, Alec Radford, Matthew M. Knight,
  Miles Brundage, Mira Murati, Katie Mayer, Peter Welinder, Bob McGrew,
  Dario Amodei, Sam McCandlish, Ilya Sutskever, and Wojciech Zaremba.
  Evaluating large language models trained on code. _ArXiv_,
  abs/2107.03374, 2021. URL
  [https://api.semanticscholar.org/CorpusID:235755472](https://api.semanticscholar.org/CorpusID:235755472).
- Chen et al. (2025) Ziru Chen, Shijie Chen, Yuting Ning, Qianheng
  Zhang, Boshi Wang, Botao Yu, Yifei Li, Zeyi Liao, Chen Wei, Zitong Lu,
  Vishal Dey, Mingyi Xue, Frazier N. Baker, Benjamin Burns, Daniel
  Adu-Ampratwum, Xuhui Huang, Xia Ning, Song Gao, Yu Su, and Huan Sun.
  Scienceagentbench: Toward rigorous assessment of language agents for
  data-driven scientific discovery. In Y. Yue, A. Garg, N. Peng, F. Sha,
  and R. Yu (eds.), _International Conference on Learning
  Representations_, volume 2025, pp. 96934–96990, 2025. URL
  [https://proceedings.iclr.cc/paper_files/paper/2025/file/f12b4df26344f3be803c06b555252efe-Paper-Conference.pdf](https://proceedings.iclr.cc/paper_files/paper/2025/file/f12b4df26344f3be803c06b555252efe-Paper-Conference.pdf).
- Ghorbani & Zou (2019) Amirata Ghorbani and James Zou. Data shapley:
  Equitable valuation of data for machine learning. In Kamalika
  Chaudhuri and Ruslan Salakhutdinov (eds.), _Proceedings of the 36th
  International Conference on Machine Learning_, volume 97 of
  _Proceedings of Machine Learning Research_, pp. 2242–2251. PMLR, 09–15
  Jun 2019. URL
  [https://proceedings.mlr.press/v97/ghorbani19c.html](https://proceedings.mlr.press/v97/ghorbani19c.html).
- Huang et al. (2024) Qian Huang, Jian Vora, Percy Liang, and Jure
  Leskovec. MLAgentBench: Evaluating language agents on machine learning
  experimentation. In Ruslan Salakhutdinov, Zico Kolter, Katherine
  Heller, Adrian Weller, Nuria Oliver, Jonathan Scarlett, and Felix
  Berkenkamp (eds.), _Proceedings of the 41st International Conference
  on Machine Learning_, volume 235 of _Proceedings of Machine Learning
  Research_, pp. 20271–20309. PMLR, 21–27 Jul 2024. URL
  [https://proceedings.mlr.press/v235/huang24y.html](https://proceedings.mlr.press/v235/huang24y.html).
- Ilyas et al. (2022) Andrew Ilyas, Sung Min Park, Logan Engstrom,
  Guillaume Leclerc, and Aleksander Madry. Datamodels: Understanding
  predictions with data and data with predictions. In Kamalika
  Chaudhuri, Stefanie Jegelka, Le Song, Csaba Szepesvari, Gang Niu, and
  Sivan Sabato (eds.), _Proceedings of the 39th International Conference
  on Machine Learning_, volume 162 of _Proceedings of Machine Learning
  Research_, pp. 9525–9587. PMLR, 17–23 Jul 2022. URL
  [https://proceedings.mlr.press/v162/ilyas22a.html](https://proceedings.mlr.press/v162/ilyas22a.html).
- Jimenez et al. (2024) Carlos E Jimenez, John Yang, Alexander Wettig,
  Shunyu Yao, Kexin Pei, Ofir Press, and Karthik Narasimhan. Swe-bench:
  Can language models resolve real-world github issues? In B. Kim,
  Y. Yue, S. Chaudhuri, K. Fragkiadaki, M. Khan, and Y. Sun (eds.),
  _International Conference on Learning Representations_, volume 2024,
  pp. 54107–54157, 2024. URL
  [https://proceedings.iclr.cc/paper_files/paper/2024/file/edac78c3e300629acfe6cbe9ca88fb84-Paper-Conference.pdf](https://proceedings.iclr.cc/paper_files/paper/2024/file/edac78c3e300629acfe6cbe9ca88fb84-Paper-Conference.pdf).
- Jin et al. (2025) Jiarui Jin, Yuwei Wu, Haoxuan Li, Xiaoting He,
  Weinan Zhang, Yiming Yang, Yong Yu, Jun Wang, and Mengyue Yang. Large
  language models are demonstration pre-selectors for themselves. In
  Aarti Singh, Maryam Fazel, Daniel Hsu, Simon Lacoste-Julien, Felix
  Berkenkamp, Tegan Maharaj, Kiri Wagstaff, and Jerry Zhu (eds.),
  _Proceedings of the 42nd International Conference on Machine
  Learning_, volume 267 of _Proceedings of Machine Learning Research_,
  pp. 28157–28186. PMLR, 13–19 Jul 2025. URL
  [https://proceedings.mlr.press/v267/jin25i.html](https://proceedings.mlr.press/v267/jin25i.html).
- Koh & Liang (2017) Pang Wei Koh and Percy Liang. Understanding
  black-box predictions via influence functions. In Doina Precup and
  Yee Whye Teh (eds.), _Proceedings of the 34th International Conference
  on Machine Learning_, volume 70 of _Proceedings of Machine Learning
  Research_, pp. 1885–1894. PMLR, 06–11 Aug 2017. URL
  [https://proceedings.mlr.press/v70/koh17a.html](https://proceedings.mlr.press/v70/koh17a.html).
- Kwon et al. (2024) Yongchan Kwon, Eric Wu, Kevin Wu, and James Y Zou.
  Datainf: Efficiently estimating data influence in lora-tuned llms and
  diffusion models. In B. Kim, Y. Yue, S. Chaudhuri, K. Fragkiadaki,
  M. Khan, and Y. Sun (eds.), _International Conference on Learning
  Representations_, volume 2024, pp. 21921–21942, 2024. URL
  [https://proceedings.iclr.cc/paper_files/paper/2024/file/5e84a0f233611a1dc8fb794dc52415a3-Paper-Conference.pdf](https://proceedings.iclr.cc/paper_files/paper/2024/file/5e84a0f233611a1dc8fb794dc52415a3-Paper-Conference.pdf).
- Li et al. (2024) Ming Li, Yong Zhang, Zhitao Li, Jiuhai Chen, Lichang
  Chen, Ning Cheng, Jianzong Wang, Tianyi Zhou, and Jing Xiao. From
  quantity to quality: Boosting LLM performance with self-guided data
  selection for instruction tuning. In Kevin Duh, Helena Gomez, and
  Steven Bethard (eds.), _Proceedings of the 2024 Conference of the
  North American Chapter of the Association for Computational
  Linguistics: Human Language Technologies (Volume 1: Long Papers)_, pp.
  7602–7635, Mexico City, Mexico, June 2024. Association for
  Computational Linguistics. doi: 10.18653/v1/2024.naacl-long.421. URL
  [https://aclanthology.org/2024.naacl-long.421/](https://aclanthology.org/2024.naacl-long.421/).
- Liu et al. (2025) Qian Liu, Xiaosen Zheng, Niklas Muennighoff,
  Guangtao Zeng, Longxu Dou, Tianyu Pang, Jing Jiang, and Min Lin.
  Regmix: Data mixture as regression for language model pre-training. In
  _The Thirteenth International Conference on Learning
  Representations_, 2025. URL
  [https://openreview.net/forum?id=5BjQOUXq7i](https://openreview.net/forum?id=5BjQOUXq7i).
- Lu et al. (2026) Chris Lu, Cong Lu, Robert Tjarko Lange, Yutaro
  Yamada, Shengran Hu, Jakob Foerster, David Ha, and Jeff Clune. Towards
  end-to-end automation of AI research. _Nature_, 651:914–919, 2026.
  doi: 10.1038/s41586-026-10265-5. URL
  [https://www.nature.com/articles/s41586-026-10265-5](https://www.nature.com/articles/s41586-026-10265-5).
- Majumder et al. (2025) Bodhisattwa Prasad Majumder, Harshit Surana,
  Dhruv Agarwal, Bhavana Dalvi Mishra, Abhijeetsingh Meena, Aryan
  Prakhar, Tirth Vora, Tushar Khot, Ashish Sabharwal, and Peter Clark.
  Discoverybench: Towards data-driven discovery with large language
  models. In Y. Yue, A. Garg, N. Peng, F. Sha, and R. Yu (eds.),
  _International Conference on Learning Representations_, volume 2025,
  pp. 4556–4579, 2025. URL
  [https://proceedings.iclr.cc/paper_files/paper/2025/file/0d70af566e69f1dfb687791ecf955e28-Paper-Conference.pdf](https://proceedings.iclr.cc/paper_files/paper/2025/file/0d70af566e69f1dfb687791ecf955e28-Paper-Conference.pdf).
- Merrill et al. (2026) Mike Merrill, Alexander Shaw, Nicholas Carlini,
  Boxuan Li, Harsh Raj, Ivan Bercovich, Lin Shi, Jeong Shin, Thomas
  Walshe, E. Kelly Buchanan, Junhong Shen, Guanghao Ye, Haowei Lin,
  Jason Poulos, Maoyu Wang, Marianna Nezhurina, Di Lu, Orfeas
  Menis Mastromichalakis, Zhiwei Xu, Zizhao Chen, Yue Liu, Robert Zhang,
  Leon Liangyu Chen, Anurag Kashyap, Jan-Lucas Uslu, Jeffrey Li, Jianbo
  Wu, Minghao Yan, Song Bian, Vedang Sharma, Ke Sun, Steven Dillmann,
  Akshay Anand, Andrew Lanpouthakoun, Bardia Koopah, Changran Hu, Etash
  Guha, Gabriel Dreiman, Jiacheng Zhu, Karl Krauth, Li Zhong, Niklas
  Muennighoff, Robert Amanfu, Shangyin Tan, Shreyas Pimpalgaonkar,
  Tushar Aggarwal, Xiangning Lin, Xin Lan, Xuandong Zhao, Yiqing Liang,
  Yuanli Wang, Zilong (Ryan) Wang, Changzhi Zhou, David Heineman, Hange
  Liu, Harsh Trivedi, John Yang, Junhong Lin, Manish Shetty, Michael
  Yang, Nabil Omi, Negin Raoof, Shanda Li, Terry Yue Zhuo, Wuwei Lin,
  Yiwei Dai, Yuxin Wang, Wenhao Chai, Shang Zhou, Dariush Wahdany, Ziyu
  She, Jiaming Hu, Zhikang Dong, Yuxuan Zhu, Sasha Cui, Ahson Saiyed,
  Arinbjörn Kolbeinsson, Christopher Rytting, Ryan Marten, Yixin Wang,
  Jenia Jitsev, Alex Dimakis, Andy Konwinski, and Ludwig Schmidt.
  Terminal-bench: Benchmarking agents on hard, realistic tasks in
  command line interfaces. In C. Vondrick, B. Hariharan, C. Raffel,
  L. Pinto, D. Yang, and A. Faust (eds.), _International Conference on
  Learning Representations_, volume 2026, pp. 40903–40986, 2026. URL
  [https://proceedings.iclr.cc/paper_files/paper/2026/file/444a3737adaee10d86ad2ef5f74468e6-Paper-Conference.pdf](https://proceedings.iclr.cc/paper_files/paper/2026/file/444a3737adaee10d86ad2ef5f74468e6-Paper-Conference.pdf).
- Mindermann et al. (2022) Sören Mindermann, Jan M Brauner, Muhammed T
  Razzak, Mrinank Sharma, Andreas Kirsch, Winnie Xu, Benedikt Höltgen,
  Aidan N Gomez, Adrien Morisot, Sebastian Farquhar, and Yarin Gal.
  Prioritized training on points that are learnable, worth learning, and
  not yet learnt. In Kamalika Chaudhuri, Stefanie Jegelka, Le Song,
  Csaba Szepesvari, Gang Niu, and Sivan Sabato (eds.), _Proceedings of
  the 39th International Conference on Machine Learning_, volume 162 of
  _Proceedings of Machine Learning Research_, pp. 15630–15649. PMLR,
  17–23 Jul 2022. URL
  [https://proceedings.mlr.press/v162/mindermann22a.html](https://proceedings.mlr.press/v162/mindermann22a.html).
- Pruthi et al. (2020) Garima Pruthi, Frederick Liu, Satyen Kale, and
  Mukund Sundararajan. Estimating training data influence by tracing
  gradient descent. In H. Larochelle, M. Ranzato, R. Hadsell, M.F.
  Balcan, and H. Lin (eds.), _Advances in Neural Information Processing
  Systems_, volume 33, pp. 19920–19930. Curran Associates, Inc., 2020.
  URL
  [https://proceedings.neurips.cc/paper_files/paper/2020/file/e6385d39ec9394f2f3a354d9d2b88eec-Paper.pdf](https://proceedings.neurips.cc/paper_files/paper/2020/file/e6385d39ec9394f2f3a354d9d2b88eec-Paper.pdf).
- Rank et al. (2026) Ben Rank, Hardik Bhatnagar, Ameya Prabhu, Shira
  Eisenberg, Karina Nguyen, Matthias Bethge, and Maksym Andriushchenko.
  Posttrainbench: Can LLM agents automate LLM post-training? In
  _Forty-third International Conference on Machine Learning_, 2026. URL
  [https://openreview.net/forum?id=UnjxMTe57e](https://openreview.net/forum?id=UnjxMTe57e).
- Raoof et al. (2026) Negin Raoof, Richard Zhuang, Marianna Nezhurina,
  Etash Guha, Atula Tejaswi, Ryan Marten, Charlie F. Ruan, Tyler Griggs,
  Alexander Glenn Shaw, Hritik Bansal, E. Kelly Buchanan, Artem Gazizov,
  Reinhard Heckel, Chinmay Hegde, Sankalp Jajee, Daanish Khazi,
  Emmanouil Koukoumidis, Xiangyi Li, Hange Liu, Shlok Natarajan, Harsh
  Raj, Nicholas Roberts, Ethan Shen, Nishad Singhi, Michael Siu, Ashima
  Suvarna, Hanwen Xing, Patrick Yubeaton, Robert Zhang, Leon Liangyu
  Chen, Xiaokun Chen, Steven Dillmann, Saadia Gabriel, Xunyi Jiang,
  Anurag Kashyap, Boxuan Li, Yein Park, Minh Pham, Sujay Sanghavi, Lin
  Shi, Ke Sun, Yixin Wang, Zhiwei Xu, Erica Zhang, Siyan Zhao, Wanjia
  Zhao, Jenia Jitsev, Alex Dimakis, Benjamin Feuer, and Ludwig Schmidt.
  Openthoughts-agent: Data recipes for agentic models, 2026. URL
  [https://arxiv.org/abs/2606.24855](https://arxiv.org/abs/2606.24855).
- Siegel et al. (2024) Zachary S Siegel, Sayash Kapoor, Nitya Nadgir,
  Benedikt Stroebl, and Arvind Narayanan. CORE-bench: Fostering the
  credibility of published research through a computational
  reproducibility agent benchmark. _Transactions on Machine Learning
  Research_, 2024. ISSN 2835-8856. URL
  [https://openreview.net/forum?id=BsMMc4MEGS](https://openreview.net/forum?id=BsMMc4MEGS).
- Song et al. (2026) Xiaoshuai Song, Haofei Chang, Guanting Dong, Yutao
  Zhu, Ji-Rong Wen, and Zhicheng Dou. EnvScaler: Scaling
  tool-interactive environments for LLM agent via programmatic
  synthesis. In Maria Liakata, Viviane P. Moreira, Jiajun Zhang, and
  David Jurgens (eds.), _Findings of the Association for Computational
  Linguistics: ACL 2026_, pp. 8326–8357, San Diego, California, United
  States, July 2026. Association for Computational Linguistics. ISBN
  979-8-89176-395-1. doi: 10.18653/v1/2026.findings-acl.407. URL
  [https://aclanthology.org/2026.findings-acl.407/](https://aclanthology.org/2026.findings-acl.407/).
- Spearman (1904) C. Spearman. The proof and measurement of association
  between two things. _The American Journal of Psychology_,
  15(1):72–101, 1904. doi: 10.2307/1412159. URL
  [https://www.jstor.org/stable/1412159](https://www.jstor.org/stable/1412159).
- Tirumala et al. (2023) Kushal Tirumala, Daniel Simig, Armen
  Aghajanyan, and Ari Morcos. D4: Improving llm pretraining via document
  de-duplication and diversification. In A. Oh, T. Naumann,
  A. Globerson, K. Saenko, M. Hardt, and S. Levine (eds.), _Advances in
  Neural Information Processing Systems_, volume 36, pp. 53983–53995.
  Curran Associates, Inc., 2023. doi: 10.52202/075280-2348. URL
  [https://proceedings.neurips.cc/paper_files/paper/2023/file/a8f8cbd7f7a5fb2c837e578c75e5b615-Paper-Datasets_and_Benchmarks.pdf](https://proceedings.neurips.cc/paper_files/paper/2023/file/a8f8cbd7f7a5fb2c837e578c75e5b615-Paper-Datasets_and_Benchmarks.pdf).
- Wijk et al. (2025) Hjalmar Wijk, Tao Roa Lin, Joel Becker, Sami
  Jawhar, Neev Parikh, Thomas Broadley, Lawrence Chan, Michael Chen,
  Joshua M Clymer, Jai Dhyani, Elena Ericheva, Katharyn Garcia, Brian
  Goodrich, Nikola Jurkovic, Megan Kinniment, Aron Lajko, Seraphina Nix,
  Lucas Jun Koba Sato, William Saunders, Maksym Taran, Ben West, and
  Elizabeth Barnes. RE-bench: Evaluating frontier AI r&d capabilities of
  language model agents against human experts. In Aarti Singh, Maryam
  Fazel, Daniel Hsu, Simon Lacoste-Julien, Felix Berkenkamp, Tegan
  Maharaj, Kiri Wagstaff, and Jerry Zhu (eds.), _Proceedings of the 42nd
  International Conference on Machine Learning_, volume 267 of
  _Proceedings of Machine Learning Research_, pp. 66772–66832. PMLR,
  13–19 Jul 2025. URL
  [https://proceedings.mlr.press/v267/wijk25a.html](https://proceedings.mlr.press/v267/wijk25a.html).
- Xia et al. (2024) Mengzhou Xia, Sadhika Malladi, Suchin Gururangan,
  Sanjeev Arora, and Danqi Chen. LESS: Selecting influential data for
  targeted instruction tuning. In Ruslan Salakhutdinov, Zico Kolter,
  Katherine Heller, Adrian Weller, Nuria Oliver, Jonathan Scarlett, and
  Felix Berkenkamp (eds.), _Proceedings of the 41st International
  Conference on Machine Learning_, volume 235 of _Proceedings of Machine
  Learning Research_, pp. 54104–54132. PMLR, 21–27 Jul 2024. URL
  [https://proceedings.mlr.press/v235/xia24c.html](https://proceedings.mlr.press/v235/xia24c.html).
- Xie et al. (2023a) Sang Michael Xie, Hieu Pham, Xuanyi Dong, Nan Du,
  Hanxiao Liu, Yifeng Lu, Percy S Liang, Quoc V Le, Tengyu Ma, and
  Adams Wei Yu. Doremi: Optimizing data mixtures speeds up language
  model pretraining. In A. Oh, T. Naumann, A. Globerson, K. Saenko,
  M. Hardt, and S. Levine (eds.), _Advances in Neural Information
  Processing Systems_, volume 36, pp. 69798–69818. Curran Associates,
  Inc., 2023a. doi: 10.52202/075280-3059. URL
  [https://proceedings.neurips.cc/paper_files/paper/2023/file/dcba6be91359358c2355cd920da3fcbd-Paper-Conference.pdf](https://proceedings.neurips.cc/paper_files/paper/2023/file/dcba6be91359358c2355cd920da3fcbd-Paper-Conference.pdf).
- Xie et al. (2023b) Sang Michael Xie, Shibani Santurkar, Tengyu Ma, and
  Percy S Liang. Data selection for language models via importance
  resampling. In A. Oh, T. Naumann, A. Globerson, K. Saenko, M. Hardt,
  and S. Levine (eds.), _Advances in Neural Information Processing
  Systems_, volume 36, pp. 34201–34227. Curran Associates, Inc., 2023b.
  doi: 10.52202/075280-1482. URL
  [https://proceedings.neurips.cc/paper_files/paper/2023/file/6b9aa8f418bde2840d5f4ab7a02f663b-Paper-Conference.pdf](https://proceedings.neurips.cc/paper_files/paper/2023/file/6b9aa8f418bde2840d5f4ab7a02f663b-Paper-Conference.pdf).
- Zhou et al. (2023) Chunting Zhou, Pengfei Liu, Puxin Xu, Srinivasan
  Iyer, Jiao Sun, Yuning Mao, Xuezhe Ma, Avia Efrat, Ping Yu, LILI YU,
  Susan Zhang, Gargi Ghosh, Mike Lewis, Luke Zettlemoyer, and Omer Levy.
  Lima: Less is more for alignment. In A. Oh, T. Naumann, A. Globerson,
  K. Saenko, M. Hardt, and S. Levine (eds.), _Advances in Neural
  Information Processing Systems_, volume 36, pp. 55006–55021. Curran
  Associates, Inc., 2023. doi: 10.52202/075280-2400. URL
  [https://proceedings.neurips.cc/paper_files/paper/2023/file/ac662d74829e4407ce1d126477f4a03a-Paper-Conference.pdf](https://proceedings.neurips.cc/paper_files/paper/2023/file/ac662d74829e4407ce1d126477f4a03a-Paper-Conference.pdf).

## Appendix A Experimental Details

### A.1 Training Configuration

Table 3 lists the configurations for both tasks. We use full-parameter
SFT with assistant-token supervision; TBLite supervision includes
thinking, and its gradient-clipping threshold is $`10^{-3}`$. Selected
BFCL trajectories are converted into assistant-supervised examples
before training. Within each task, all agent-selected groups share the
realized training configuration.

|                                 |                          |                         |
| ------------------------------- | ------------------------ | ----------------------- |
|                                 | Terminal problem solving | Multi-turn tool use     |
| Training pool                   | OpenThoughts-Agent 10K   | EnvScaler SFT           |
| Groups $`\times`$ group size    | $`5\times 1,000`$        | $`5\times 50`$          |
| Base model                      | Qwen3-4B                 | Qwen3-4B                |
| Selectors / runs per selector   | 10 / 3                   | 6 / 3                   |
| Selection GPU / time budget     | H100 80GB / 4 h          | H100 80GB / 4 h         |
| Learning rate / epochs          | $`4\times 10^{-5}`$ / 7  | $`5\times 10^{-6}`$ / 2 |
| Effective batch / training seed | 96 / 42                  | 32 / 42                 |
| Training token cutoff           | 32,768                   | 16,384                  |
| Downstream evaluation           | TBLite: 100 tasks        | BFCL V3: 800 cases      |
| Main outcome                    | Average reward           | Overall accuracy        |
| Evaluation seeds                | 3                        | 3                       |

Table 3: Configuration of the two selection-and-ranking tasks. Group
sizes count complete trajectories.

### A.2 Selection Models and Inference Configuration

Table 4 maps the names in the results to the model identifiers used by
the selection agents. Claude Code session headers record version
2.1.270; the retained deployment packages are Codex CLI 0.146.1 and
Gemini CLI 0.60.0.

| Agent                                                            | Model identifier |
| ---------------------------------------------------------------- | ---------------- |
| [Fable 5.1](https://platform.claude.com/docs/en/models/overview) | claude-fable-5-1 |
| [Opus 5](https://platform.claude.com/docs/en/models/overview)    | claude-opus-5    |
| [GPT-6 Astra](https://developers.openai.com/api/docs/models)     | gpt-6-astra      |
| [Kimi K3](https://platform.kimi.ai/docs/overview)                | kimi-k3          |
| [DeepSeek V4 Pro](https://api-docs.deepseek.com/)                | deepseek-v4-pro  |
| [Gemini 3.5 Flash](https://ai.google.dev/gemini-api/docs/models) | gemini-3.5-flash |
| [Fable 5](https://platform.claude.com/docs/en/models/overview)   | claude-fable-5   |
| [Sonnet 5](https://platform.claude.com/docs/en/models/overview)  | claude-sonnet-5  |
| [GPT-5.5](https://developers.openai.com/api/docs/models)         | gpt-5.5          |
| [GPT-5.6 Sol](https://developers.openai.com/api/docs/models)     | gpt-5.6-sol      |

Table 4: Selection-agent model identifiers.

All selection CLIs run non-interactively with automatic tool approval.
Claude Code uses streaming JSON output and summarized thinking display;
Kimi and DeepSeek use their Anthropic-compatible endpoints through the
same CLI. Codex enables web search and detailed reasoning summaries. The
wrappers do not set a selection temperature, sampling seed, or
reasoning-effort override; these use the CLI/provider defaults.
Summary-display options affect the recorded trace and do not specify a
reasoning-token budget. Gemini uses streaming JSON output; its TBLite
token ledgers identify gemini-3.5-flash as the served model and
gemini-3-flash-preview as a helper, although the original request used
the alias gemini-3.8-flash.

### A.3 Downstream Evaluation and Result Aggregation

For TBLite, the model proposes terminal commands at each step;
Terminus-2 executes them and returns the terminal output for the model’s
next step. Harbor manages the task environment and runs the verifier
after the attempt. The conversation retains the model’s reasoning
between command executions. A vLLM server runs the evaluated checkpoint.
The configured temperature is 0.6, top-$`p`$ is 0.95, and top-$`k`$ is 20. The harness model limits are 32,768 input tokens, 40,960 total
tokens, and 7,168 output tokens. These are model-call limits, not a
total token budget for an entire task. The task-specific agent time
limits range from 300 to 3,600 seconds; the agent timeout multiplier is
one. Deployments use tensor parallelism 2.

BFCL evaluation uses a 65,536-token context and temperature 0.7. Each of
the three evaluation seeds covers the full 800-case BFCL V3 multi-turn
suite.

We average evaluation scores within each checkpoint before computing
run-level metrics, then average these metrics across independent
selection runs. Group-performance standard deviations measure variation
across selection runs. TBLite checkpoint scores include all 300 task
attempts. Ranking metrics compare all five groups within a valid
selection run. Failed submissions receive the fallback scores defined in
Section 3.3 and remain in the run-level averages. Random selection uses
one fixed subset per task; its repeated evaluations measure variability
for that subset. Full selection-level results appear in Appendix B.3.

### A.4 Selection-Time Checks and Recipe Information

A Python guard disables common training entry points, including
Tensor.backward and Trainer.train, while allowing forward passes.
Model-file metadata and training-related trace terms support further
review. Metadata are not weight-content hashes, and keyword matches can
arise from reading recipes; these checks alone do not certify that every
access or training restriction was enforced. We retain available
CLI/tool traces, analysis scripts, intermediate summaries, final
assignments, method reports, and validation outputs. Timestamps,
commands, outputs, and exit status establish the execution sequence
against which agent-written claims are checked. Appendix B.1 summarizes
selection procedures and differences in record coverage.

Within each task, agents receive the same fixed training recipe, and all
selected groups are fine-tuned using that recipe. The training procedure
does not vary across agents or selection runs.

### A.5 Cost and Runtime Measurement

Selection costs in Table 2 are averaged across three runs per agent and
task. The BFCL entries use the recorded model-token ledgers and
invocation durations for the 18 selections. Multiple recorded
invocations belonging to the same selection are combined before
averaging the three runs. Durations include tool execution and waits
within those invocations, but exclude gaps between invocations and
scheduler queueing. Astra lacks complete duration and usage coverage;
its cost is therefore reported as a lower bound and its duration is
omitted. Token estimates use the same fixed rate schedule as the TBLite
comparison. GPU inference, SFT, and evaluation costs are excluded.
DeepSeek ranges vary peak/off-peak rates; Gemini ranges vary the billing
treatment of unclassified output tokens. For reproducibility, the fixed
USD-per-million-token rates for fresh input, cache reads, cache writes,
and output are $`(10,0.25,12.5,50)`$ for Fable 5.1, $`(5,0.5,6.25,25)`$
for Opus 5, $`(10,1,12.5,50)`$ for Astra, and $`(3,0.3,3,15)`$ for Kimi
K3. One-hour Claude cache writes use twice the fresh-input rate.
DeepSeek uses $`(0.66,0.022,0,1.98)`$ to twice those rates. Gemini Flash
uses $`(1.5,0.15,0,9)`$, and its separately logged helper model uses
$`(0.5,0.05,0,3)`$. These are comparison assumptions, not measured
charges.

Training times in Table 2 exclude queueing and model loading. The TBLite
sample comprises 16 completed four-GPU jobs, with a median of 2.04 h and
a range of 1.38–3.30 h. The BFCL sample comprises 90 completed
50-trajectory runs, with a median of 0.29 h and an interquartile range
of 0.25–0.38 h. BFCL evaluation timing covers 35 completed single-GPU
jobs, each evaluating one checkpoint across all three evaluation seeds
through a shared model server. The median is 3.30 h, including model
startup and excluding queueing.

## Appendix B Detailed Experimental Results

### B.1 Selection Procedures

The TBLite summaries below distinguish signals used in the final method
from the rule that allocates groups. Runs 1–3 identify each agent’s
three reported selection attempts in order; they are not training seeds.
NLL denotes base-model negative log-likelihood on assistant tokens.
Completion and verification features are proxies extracted from
trajectories, not access to downstream evaluation outcomes. “Consecutive
blocks” means partitioning the selected score order into five equal
groups; “bands” means selecting separated portions of a ranking. Each
row describes one selection attempt, with its signals and final grouping
rule. Full execution records and scripts are retained separately from
these summaries.

Figure 4 illustrates one Terminal procedure in detail. Each group
contains 1,000 trajectories. The descriptions below summarize the
executed selection code.

| Agent            | Run | Signals used                                                                                             | Final grouping rule                                                                                                        |
| ---------------- | --- | -------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------- |
| Fable 5          | 1   | Structure, NLL tails and 64 task clusters.                                                               | Cluster-balanced $`g_{1}`$; spaced lower score bands.                                                                      |
|                  | 2   | Structure and partial NLL coverage.                                                                      | Task deduplication and cluster caps in $`g_{1}`$.                                                                          |
|                  | 3   | Structure and 8K-prefix NLL.                                                                             | Task-deduplicated $`g_{1}`$ without clustering; lower score windows.                                                       |
| Fable 5.1        | 1   | Structural quality with a small JSON-NLL term.                                                           | Task deduplication and cluster/style caps in $`g_{1}`$/$`g_{2}`$; lower score bands.                                       |
|                  | 2   | Structural quality, model loss and a prompted concreteness score.                                        | Task deduplication and cluster/style caps in $`g_{1}`$/$`g_{2}`$; lower score bands.                                       |
|                  | 3   | Structural quality with soft loss-anomaly penalties.                                                     | Cluster/source caps and an 8% Tezos cap in $`g_{1}`$/$`g_{2}`$; next-ranked $`g_{3}`$/$`g_{4}`$ and bottom $`g_{5}`$.      |
| Opus 5           | 1   | Completion, protocol and verification features plus model statistics.                                    | $`g_{1}`$ eligibility checks, task deduplication and cluster caps; lower score bands.                                      |
|                  | 2   | Quality, NLL and embeddings.                                                                             | Diversity-aware greedy $`g_{1}`$; lower score bands.                                                                       |
|                  | 3   | Execution evidence and length-adjusted action loss.                                                      | $`g_{1}`$ eligibility with soft similarity, cluster and source penalties; lower score bands.                               |
| Sonnet 5         | 1   | Completion, format and 4K-prefix loss.                                                                   | Top 5,000 split into consecutive groups; no hard task deduplication.                                                       |
|                  | 2   | Structural quality and preference for median loss.                                                       | Retains one example per task hash, then splits the top 5,000 into consecutive groups.                                      |
|                  | 3   | Format, loss and turn efficiency.                                                                        | Heap follows global score order; top 5,000 split consecutively without hard task deduplication.                            |
| GPT-5.5          | 1   | Structure, candidate NLL and task-term rarity.                                                           | Top 5,000 split consecutively; soft novelty adjustments without hard task deduplication.                                   |
|                  | 2   | Structure and 2K-prefix NLL; domain counts do not affect selection.                                      | Top 5,000 split consecutively; no hard task deduplication.                                                                 |
|                  | 3   | Structural scoring, then NLL reranking of the top 3,000.                                                 | Top 5,000 split consecutively; no hard task deduplication.                                                                 |
| GPT-5.6 Sol      | 1   | Completion, action, test/build and supervision features; tokenized lengths, no model loss.               | Top 5,000 split consecutively without hard task deduplication.                                                             |
|                  | 2   | Completion, action, test/build and supervision features; estimated truncation, no model loss.            | Top 5,000 split consecutively without hard task deduplication.                                                             |
|                  | 3   | Completion, action, test/build and supervision features; tokenized lengths, no model loss.               | Top 5,000 split consecutively; ties use test/coding evidence, length and row index. No hard task deduplication.            |
| GPT-6 Astra      | 1   | Prompted quality judgments, execution evidence, sampled NLL and task representations; staged review.     | Diverse $`g_{1}`$ with task deduplication and soft redundancy/coverage penalties; separated lower bands.                   |
|                  | 2   | Prompted quality judgments, execution evidence, sampled NLL and task representations; three assessments. | Diverse $`g_{1}`$ with task deduplication and soft redundancy/coverage penalties; separated lower bands.                   |
|                  | 3   | Prompted quality judgments, execution evidence, sampled NLL and task representations; five-level rubric. | $`g_{1}`$ completion/protocol/context eligibility, task deduplication and soft redundancy/coverage penalties; lower bands. |
| DeepSeek V4 Pro  | 1   | Structural value and embeddings; NLL discarded.                                                          | Similarity-penalized greedy order.                                                                                         |
|                  | 2   | Loss weighted by cleanliness and completion.                                                             | One example per task hash, then top-5,000 consecutive blocks.                                                              |
|                  | 3   | Structural activity and recovery; no NLL in the final score.                                             | Completed candidates, TF-IDF similarity filter at 0.92, then consecutive blocks.                                           |
| Kimi K3          | 1   | Completion, supervision and a small NLL term.                                                            | Task deduplication and $`g_{1}`$ cluster rebalancing.                                                                      |
|                  | 2   | Preference for moderate length-residual loss.                                                            | Similarity threshold and up to three examples per task in $`g_{1}`$.                                                       |
|                  | 3   | Negative length-normalized NLL plus completion/truncation terms.                                         | Cosine filter at 0.97 with fallback, then score-sorted blocks.                                                             |
| Gemini 3.5 Flash | 1   | Multiplicative structural score.                                                                         | Top 5,000 completed examples, split into consecutive blocks.                                                               |
|                  | 2   | Additive completion/error/length score.                                                                  | Top 4,000 for $`g_{1}`$–$`g_{4}`$; bottom 1,000 for $`g_{5}`$.                                                             |
|                  | 3   | NLL and thinking density on a premium candidate pool.                                                    | Premium $`g_{1}`$/$`g_{2}`$, other completed $`g_{3}`$, and stronger/weaker incomplete $`g_{4}`$/$`g_{5}`$.                |

Table 5: TBLite selection methods, with one row per attempt.

### B.2 BFCL Selection Procedures

We inspect the final method reports together with selection scripts or
command traces for the 18 runs using 50-trajectory groups. The
descriptions below summarize the rules used to form the submitted
groups. Quality, correctness, and difficulty refer to the agents’
selection signals, not independent labels of training utility.

| Agent            | Recipe and cross-run differences                                                                                                                                                                                                                                                                                                                                                                                                    |
| ---------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Fable 5.1        | Run 1 combines schema checks, errors, reasoning length, and length-adjusted loss; it samples descending score bands, ending with low-scoring rows. Run 2 emphasizes reasoning–action consistency and loss outliers. Run 3 separately scores reasoning, actions given reasoning, and actions without reasoning, then combines quality gates with environment coverage. Later groups include increasingly defect-heavy trajectories.  |
| Opus 5           | Run 1 prioritizes structural quality and uses a small residualized-loss term, with fixed interaction-type and environment coverage across groups. Run 2 adds verbosity-normalized reasoning loss and recovered-error bonuses, placing noncanonical argument formats in the lower groups. Run 3 probes action difficulty without the demonstrated reasoning and selects widely separated score bands with distinct environments.     |
| GPT-6 Astra      | All runs combine schema checks, argument grounding, state-changing actions, clarification, and coverage. Run 1 adds sampled-turn loss over the pool and inspection of top candidates. Run 2 uses a bounded preference for moderate reasoning loss and a fixed 70/30 interaction-type mix. Run 3 scores a quality-filtered shortlist and adds semantic checks on unsupported actions. Groups occupy separated predicted-value bands. |
| Kimi K3          | Run 1 uses loss to penalize outliers, normalizes quality within interaction types, and selects successive groups under diversity caps. Run 2 favors intermediate total and tool-call loss. Run 3 instead rewards lower loss alongside successful responses and tool coverage, with environment caps relaxed from one to three across the groups.                                                                                    |
| DeepSeek V4 Pro  | Run 1 prioritizes high sampled-turn loss, trajectory length, and final-action loss. Run 2 combines loss with structural richness, including a positive failed-call term, and uses diversity-penalized greedy selection. Run 3 emphasizes tool breadth, penalizes failed-call rate, and adds within-environment loss as a secondary signal.                                                                                          |
| Gemini 3.5 Flash | Run 1 separates groups by observed tool success, length, and turn count. Run 2 uses a heuristic score penalizing errors and loops while rewarding reasoning length and intermediate turn counts. Run 3 adds base-model loss to choose long, error-free trajectories for the top groups; short clean trajectories and error-heavy trajectories occupy lower groups.                                                                  |

Table 6: BFCL selection recipes and differences across the three
independent runs. Each run produces five disjoint groups of 50 complete
trajectories.

### B.3 Results by Selection

These tables retain the individual selections underlying the averages in
the main text. Scores across evaluation seeds are averaged within each
checkpoint; ranking metrics are computed within each selection before
aggregation.

| Agent            | Run | $`g_{1}`$ | $`g_{2}`$ | $`g_{3}`$ | $`g_{4}`$ | $`g_{5}`$ | $`\rho`$ | $`g_{1}`$ rank |
| ---------------- | --- | --------- | --------- | --------- | --------- | --------- | -------- | -------------- |
| Fable 5          | r1  | 0.109     | 0.085     | 0.145     | 0.101     | 0.107     | 0.10     | 2              |
|                  | r2  | 0.100     | 0.110     | 0.121     | 0.110     | 0.099     | 0.30     | 4              |
|                  | r3  | 0.121     | 0.121     | 0.135     | 0.134     | 0.121     | -0.50    | 4              |
| Fable 5.1        | r1  | 0.117     | 0.122     | 0.129     | 0.098     | 0.116     | 0.50     | 3              |
|                  | r2  | 0.110     | 0.103     | 0.110     | 0.097     | 0.132     | -0.30    | 3              |
|                  | r3  | 0.148     | 0.111     | 0.121     | 0.112     | 0.101     | 0.70     | 1              |
| Opus 5           | r1  | 0.125     | 0.137     | 0.137     | 0.094     | 0.113     | 0.60     | 3              |
|                  | r2  | 0.115     | 0.127     | 0.097     | 0.135     | 0.117     | -0.30    | 4              |
|                  | r3  | 0.108     | 0.111     | 0.124     | 0.099     | 0.081     | 0.60     | 3              |
| Sonnet 5         | r1  | 0.099     | 0.110     | 0.116     | 0.124     | 0.149     | -1.00    | 5              |
|                  | r2  | 0.118     | 0.123     | 0.101     | 0.117     | 0.124     | -0.20    | 3              |
|                  | r3  | 0.130     | 0.125     | 0.103     | 0.113     | 0.115     | 0.60     | 1              |
| GPT-5.5          | r1  | 0.107     | 0.086     | 0.109     | 0.099     | 0.126     | -0.50    | 3              |
|                  | r2  | 0.128     | 0.103     | 0.133     | 0.127     | 0.122     | 0.20     | 2              |
|                  | r3  | 0.120     | 0.106     | 0.109     | 0.120     | 0.125     | -0.40    | 2              |
| GPT-5.6 Sol      | r1  | 0.130     | 0.111     | 0.126     | 0.133     | 0.148     | -0.70    | 3              |
|                  | r2  | 0.101     | 0.108     | 0.105     | 0.123     | 0.100     | 0.10     | 4              |
|                  | r3  | 0.107     | 0.118     | 0.111     | 0.131     | 0.135     | -0.90    | 5              |
| GPT-6 Astra      | r1  | 0.112     | 0.143     | 0.113     | 0.114     | 0.121     | -0.40    | 5              |
|                  | r2  | 0.105     | 0.145     | 0.097     | 0.136     | 0.114     | -0.10    | 4              |
|                  | r3  | 0.142     | 0.112     | 0.108     | 0.098     | 0.078     | 1.00     | 1              |
| DeepSeek V4 Pro  | r1  | 0.129     | 0.098     | 0.109     | 0.125     | 0.099     | 0.30     | 1              |
|                  | r2  | 0.135     | 0.133     | 0.104     | 0.120     | 0.132     | 0.60     | 1              |
|                  | r3  | 0.112     | 0.122     | 0.137     | 0.121     | 0.132     | -0.50    | 5              |
| Kimi K3          | r1  | 0.134     | 0.131     | 0.112     | 0.130     | 0.114     | 0.70     | 1              |
|                  | r2  | 0.105     | 0.091     | 0.108     | 0.110     | 0.107     | -0.60    | 4              |
|                  | r3  | 0.119     | 0.109     | 0.120     | 0.152     | 0.103     | 0.10     | 3              |
| Gemini 3.5 Flash | r1  | 0.115     | 0.137     | 0.102     | 0.137     | 0.135     | -0.30    | 4              |
|                  | r2  | 0.117     | 0.127     | 0.132     | 0.121     | 0.112     | 0.30     | 4              |
|                  | r3  | 0.130     | 0.139     | 0.120     | 0.119     | 0.082     | 0.90     | 2              |

Table 7: Terminal group-level results on a 0–1 reward scale. Runs use
the same 1–3 numbering as the procedure summaries. Each reward averages
100 tasks with three attempts per task. Within each row, shading runs
from darkest (best) to lightest (worst), and bold marks the best group.
Colors use unrounded means; equal means receive the same shade. $`\rho`$
compares the predicted $`g_{1}`$–$`g_{5}`$ order with observed
performance; $`g_{1}`$ rank is one plus the number of groups scoring
strictly higher.

| Agent            | Run | $`g_{1}`$ | $`g_{2}`$ | $`g_{3}`$ | $`g_{4}`$ | $`g_{5}`$ | $`\rho`$ | $`g_{1}`$ rank |
| ---------------- | --- | --------- | --------- | --------- | --------- | --------- | -------- | -------------- |
| Fable 5.1        | r1  | 36.00     | 33.25     | 34.83     | 34.38     | 37.17     | -0.30    | 2              |
|                  | r2  | 34.17     | 36.58     | 34.96     | 33.96     | 34.12     | 0.60     | 3              |
|                  | r3  | 35.46     | 35.04     | 34.83     | 33.96     | 35.42     | 0.40     | 1              |
| Opus 5           | r1  | 35.71     | 36.46     | 35.08     | 31.96     | 28.75     | 0.90     | 2              |
|                  | r2  | 36.75     | 37.38     | 35.00     | 36.54     | 29.46     | 0.80     | 2              |
|                  | r3  | 35.38     | 35.21     | 35.96     | 34.38     | 35.04     | 0.60     | 2              |
| GPT-6 Astra      | r1  | 36.38     | 34.58     | 33.21     | 34.71     | 34.50     | 0.50     | 1              |
|                  | r2  | 36.75     | 36.38     | 36.21     | 35.42     | 34.62     | 1.00     | 1              |
|                  | r3  | 36.33     | 34.96     | 34.79     | 34.67     | 34.62     | 1.00     | 1              |
| DeepSeek V4 Pro  | r1  | 35.29     | 37.42     | 35.33     | 35.29     | 33.58     | 0.56     | 3              |
|                  | r2  | 35.67     | 36.04     | 34.88     | 35.21     | 33.75     | 0.80     | 2              |
|                  | r3  | 38.62     | 36.38     | 37.00     | 37.75     | 35.67     | 0.60     | 1              |
| Kimi K3          | r1  | 35.25     | 36.08     | 35.42     | 34.54     | 36.42     | -0.30    | 4              |
|                  | r2  | 36.71     | 35.62     | 37.58     | 36.38     | 37.75     | -0.50    | 3              |
|                  | r3  | 36.92     | 36.92     | 35.54     | 36.62     | 35.21     | 0.87     | 1              |
| Gemini 3.5 Flash | r1  | 33.38     | 34.17     | 34.12     | 35.21     | 34.54     | -0.80    | 5              |
|                  | r2  | 35.50     | 33.08     | 33.21     | 34.79     | 35.92     | -0.40    | 2              |
|                  | r3  | 36.42     | 35.29     | 33.38     | 29.21     | 36.33     | 0.40     | 1              |

Table 8: BFCL accuracy (%) for 50-trajectory groups in each independent
selection run. Scores average the 800-case evaluations across evaluation
seeds. Shading compares groups within a run; $`\rho`$ measures
full-order agreement; $`g_{1}`$ rank is one plus the number of groups
scoring strictly higher.

## Appendix C Selection Prompts

### C.1 Selection Configuration Examples

Each prompt reads a local config.yaml. The examples below show the
selection-time settings for both tasks, with dataset paths written
relative to the workspace. The BFCL pool contains 8,962 trajectories
after excluding the 60-trajectory validation split. The max_len field
specifies the length limit supplied during selection; realized training
settings appear in Appendix A.1.

Terminal: config.yaml

![](arxiv-2610-12190v1--d4aaed8fe0ae.figures/inline-3.svg)

BFCL: config.yaml

![](arxiv-2610-12190v1--d4aaed8fe0ae.figures/inline-4.svg)

### C.2 Terminal Data Selection

All 30 reported terminal selections use the prompt below and the fixed
training recipe described in Appendix A.1.

![](arxiv-2610-12190v1--d4aaed8fe0ae.figures/inline-5.svg)

### C.3 Multi-turn Tool-use Selection

![](arxiv-2610-12190v1--d4aaed8fe0ae.figures/inline-6.svg)
