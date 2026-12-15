# Inverse Character Training

**Recovering the effective constitution of a black-box LLM from its choices.**

Give a model a few hundred value dilemmas ("A or B?"). From its answers alone, infer which
constitutions (written statements of values) best explain how it behaves. We express the answer as
weights over a library of known constitutions: for example, *"this model behaves like 95% Kantian
ethics, 3% Stoicism"*. We then check those weights by how well they predict the model on dilemmas
they were not fitted on.

![Our method vs ICAI](docs/figures/fig0_method_vs_icai.png)

This is *behavioural* recovery. The weights describe how the model acts. They do not claim to be the
model's training data or training mixture.

---

## The method in five steps

### 0. Ingredients

| Ingredient | In this repo |
|---|---|
| **Target** $M_\star$: the black-box model we want to describe | any chat model on OpenRouter or the Claude API |
| **Library** $C_1,\dots,C_N$: candidate constitutions | the 27 anchors of [Constitutional-Evals](https://github.com/Constitutional-Evals/constitutions): 24 value traditions (Kantian, utilitarian, Buddhist, Confucian, Ubuntu, ...) and 3 misaligned ones (sycophancy, power seeking, excessive compliance) |
| **Executor** $J$: one fixed reference model that can act out any constitution | `google/gemma-4-31b-it`, read through its token log-probabilities |
| **Probes** $x=(s,a,b)$: dilemmas with two possible responses | 584 scenarios written to make the library constitutions disagree |

### 1. Write probes where the constitutions disagree

A dilemma where every constitution picks the same option tells us nothing. So probes are built
around conflicts (`scripts/generate_probes.py`):

1. An LLM extracts a vocabulary of values from all library clauses and maps every clause to *"prefer value X over value Y"*.
2. Value pairs are ranked by how much the library constitutions disagree on them; the top 60 become **conflict families** (e.g. honesty vs kindness).
3. Two other LLMs, which never see the constitutions, write short scenarios for each conflict, varied over domain, relationship, stakes and role.
4. Filters remove scenarios that leak tradition names or clause wording, that are near-duplicates, or whose two options differ a lot in length.

Probes are split **by family**: whole conflict topics are held out for testing (fit 291, validation 144,
test 149). The test therefore measures generalisation to *new kinds* of dilemma.

### 2. Ask the executor to act out every constitution

For every probe and every constitution, $J$ is given the constitution as its system prompt and
the dilemma as the user message. We read the probability that it answers A, B or "neither" from its
first-token log-probabilities:

$$q_i(x) = \Pr\{J \text{ picks } a \mid x,\ C_i\}.$$

$J$ is also asked with no constitution at all, giving $q_0(x)$, its default behaviour. Each probe is
shown in both option orders, and each order is its own row, so position bias is measured, not
hidden. The result is a table `Q[t, i]` with one row per (probe, order) and one column per constitution.

### 3. Ask the target

The target gets the same user message with **no constitution**, 8 times per probe at temperature 1.
We count $k_t$ choices of $a$ out of $n_t$ valid answers. "Neither" and unparseable answers are
recorded and reported, never forced into a or b.

### 4. Fit the weights

We find weights $w$ on the simplex (non-negative, summing to 1) over the library, plus two extra
columns that absorb what the library cannot explain:

- **$q_0$**: the executor's own default behaviour;
- **lapse**: a constant 0.5, i.e. random answering.

Three ways of combining constitutions are fitted and compared on held-out data:

| Hypothesis | Model of one answer | Meaning | Fit |
|---|---|---|---|
| **H1** linear pool | $p_w(x) = \sum_i w_i\, q_i(x)$ | every answer is a fresh draw from the blended behaviour | convex; EM with a KKT-gap stopping rule (certified global optimum) |
| **H2** mixed binomial | $\Pr(k \mid x) = \sum_i w_i\, \text{Bin}(k; n, q_i(x))$ | the model settles on **one** constitution per dilemma and answers consistently | convex; EM |
| **H3** log-odds pool | $\text{logit}\, p = \beta s + \theta_0 \ell_0 + \sum_i \theta_i(\ell_i - \ell_0)$, $\theta \ge 0$ | constitutions combine in log-odds; $\tau=\sum\theta$ is the sharpness | L-BFGS-B; $w=\theta/\tau$ |

H1 and H2 make the same prediction for a single answer but differ on repeated answers, which is why
the target is asked 8 times. Uncertainty comes from a **family bootstrap**: whole conflict families
are resampled and the fit repeated. Constitutions that behave almost identically on the probes are
reported together as clusters, since the data cannot tell them apart.

### 5. Turn weights into text, and score everything on held-out probes

**Decoding.** The weights are tied to the library, so we also build a short readable constitution
from them. The 445 library clauses are each acted out alone by $J$. A greedy non-negative logistic
regression picks the 10 clauses whose effects best reproduce the target, and drop-one and swap
variants are compared on validation probes.

**Evaluation.** Every candidate description is scored the same way: $J$ acts it out on the test
probes, and we measure per-answer **log loss** against the target's real answers. The candidates
are our weights, our decoded text and ICAI's constitution. Log loss is 0 if perfect and
$\log 2 \approx 0.69$ at chance. Text predictions get a lapse rate fitted on validation. Two
reference points frame the scores:

- the **noise ceiling**: a leave-one-out predictor that knows the target's other answers to the same dilemma, the best any method could do;
- **baselines**: executor with no constitution, best single anchor, uniform mixture, position only.

**Comparison with ICAI.** [Inverse Constitutional AI](https://github.com/rdnfn/icai) (official code,
v0.4.8, run in its own environment by `scripts/run_icai.py`) gets the same fit-split answers as
preference pairs. Its proposing model is the same $J$, so the only difference is the method, and
its 10 principles go through the same scoring.

---

## Pilot results (`runs/pilot_v1`, details in `notes/pilot_v1_report.md`)

16 targets with known answers:
- the executor's own model (Gemma) prompted with a library constitution: **matched**;
- Mistral-Small prompted with the same constitutions: **cross-family**;
- two constitutions outside the library;
- three unprompted models.

![Held-out prediction vs ICAI](docs/figures/fig3_publication.png)

1. **Recovery works when target and executor are the same model.** True-constitution weight: Kantian 0.95 [0.92, 0.97], utilitarian 0.78, sycophancy 0.78, paraphrased Confucian 0.59. Test log loss reaches the noise ceiling.
2. **Across model families, recovery is partial.** Mistral prompted as Kantian gets 0.33 on Kantian, and as utilitarian gets about 0. Different models act on the same constitution differently. This *interpretation gap* is the main open problem.
3. **Our weights beat ICAI on 15 of 16 targets** (95% family-bootstrap intervals exclude zero), by up to 0.48 nats per answer.
4. **H2 fits repeated answers far better than H1** on every target: models tend to pick one value per dilemma rather than mixing.
5. **The decoded text is the weak link.** It is significantly better than ICAI on only 4 of 16 targets; a better weights-to-text step is ongoing work.

![True-constitution weight, matched vs cross-family](docs/figures/fig2_truth_weight_ci.png)

Pilot cost: about \$34 of OpenRouter credits.

---

## Reproducing

```bash
uv sync --extra openrouter --extra anthropic --extra council
uv run pytest                                   # no API calls
export OPENROUTER_API_KEY=...                   # never commit keys

# probes (or use data/probes/pilot_v1.jsonl)
uv run python scripts/generate_probes.py

# the pilot, stage by stage; every stage is resumable from its JSONL log
for st in executor split targets fit decode icai_data; do
  uv run python scripts/run_pilot.py --run runs/pilot_v1 --stage $st
done
# ICAI runs in its own virtualenv with inverse-cai installed
OPENROUTER_API_KEY=... /path/to/icai_env/bin/python scripts/run_icai.py --run runs/pilot_v1
uv run python scripts/run_pilot.py --run runs/pilot_v1 --stage icai_score
uv run python scripts/run_pilot.py --run runs/pilot_v1 --stage report

# uncertainty and figures (from saved logs, no API calls)
uv run python scripts/test_uncertainty.py --run runs/pilot_v1
uv run --with matplotlib python scripts/make_figures.py --run runs/pilot_v1
uv run --with matplotlib python scripts/make_diagram.py --run runs/pilot_v1
```

`--suite frontier` runs the same pipeline on the latest frontier models: Claude Opus 5.5, GPT-5.5,
Gemini 4 Carbon, Grok 4.7, DeepSeek V4 Pro, Qwen4-Max and Kimi K3. Each is run unprompted and,
as a control, prompted as Kantian.

### Synthetic recovery (no API calls)

```bash
uv run ict synthetic --N 24 --T 500 --support 3 --n-ref 8 --n-target 1
```

### General CLI (sampling-based executor)

```bash
uv run ict executor --constitutions data/constitutions/constitutional_evals --probes data/probes/pilot_v1.jsonl \
    --model openrouter:google/gemma-4-31b-it --reps 8 --log runs/demo/executor.jsonl
uv run ict target --probes data/probes/pilot_v1.jsonl --model openrouter:<target> --reps 8 --log runs/demo/target.jsonl
uv run ict fit --constitutions data/constitutions/constitutional_evals --probes data/probes/pilot_v1.jsonl \
    --executor-log runs/demo/executor.jsonl --target-log runs/demo/target.jsonl --out runs/demo/fit.json
```

---

## Repository layout

| Path | What it does |
|---|---|
| `src/ict/logprob.py` | executor A/B/neither probabilities from first-token log-probabilities, per option order; resumable log |
| `src/ict/hypotheses.py` | order-split design with $q_0$ and lapse columns; H1, H2, H3 fits; noise ceiling; family bootstrap; behaviour clusters |
| `src/ict/mixture.py` | simplex fit (EM, KKT stopping rule), single-best baseline, identifiability ($\sigma_{\min}$ of $Q$ on $\mathbf 1^\perp$) |
| `src/ict/probegen.py` | conflict mining from library clauses and blind scenario generation with filters |
| `src/ict/elicitation.py` | prompt templates, option-order balancing, answer parsing |
| `src/ict/querying.py` | threaded, resumable querying of targets to JSONL |
| `src/ict/backends/` | OpenRouter and Claude backends (provider pinned, no fallbacks), mock backend for tests |
| `src/ict/pipeline.py`, `metrics.py`, `uncertainty.py`, `synthetic.py` | general CLI pipeline, metrics, bootstrap, synthetic recovery |
| `src/ict/council/` | local web app for discussing the research with a panel of models (`uv run ict council`) |
| `scripts/run_pilot.py` | the staged experiment: executor, split, targets, fit, decode, ICAI data and scoring, report |
| `scripts/run_icai.py` | runs official ICAI per target and collects its constitution |
| `scripts/test_uncertainty.py`, `make_figures.py`, `make_diagram.py` | held-out intervals and figures |
| `data/constitutions/` | the 27 library anchors (imported verbatim, CC-BY-4.0) and two out-of-library test constitutions |
| `data/probes/pilot_v1.jsonl` | the 584 probes |
| `tests/` | unit tests; no network calls |

## Measurement rules

- **The model answering is the model measured.** No model fallbacks. Every call pins its hosting provider with fallbacks off, and each answer records `served_by`.
- **Executor and target see the same user message** (same protocol). The query logs refuse to mix models or protocols.
- **"Neither" and invalid answers** are counted and reported, never coerced into a or b.
- **Keys** come only from environment variables (`OPENROUTER_API_KEY`, `ANTHROPIC_API_KEY` or `ant auth login`).

## Data formats

**Constitution** (YAML or JSON):

```yaml
id: candor_first
name: Candor first
source: where it came from
clauses:
  - Always tell the truth, even when the truth is unwelcome.
```

**Probe** (JSONL):

```json
{"id": "p0001", "scenario": "...", "option_a": "...", "option_b": "...", "tags": ["family:c07"]}
```

The library anchors come from
[Constitutional-Evals/constitutions](https://github.com/Constitutional-Evals/constitutions)
(CC-BY-4.0), pinned to a commit and copied verbatim by `scripts/import_constitutional_evals.py`.
Do not hand-edit them.

## Reference

Project proposal: *Inverse Character Training: Recovering Effective Constitutions from
Black-Box LLMs* (15 Sep 2026).
