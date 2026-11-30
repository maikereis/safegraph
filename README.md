# SafeGraph

*A knowledge graph for safer maintenance instructions. It records not only what the sources say, but how well each piece of knowledge is known.*

[Paper (PDF)](docs/paper/safegraph.pdf) · [Quick start](#quick-start) · [Cite this](#cite-this)

## The idea in one minute

Language models are increasingly asked to answer from documents, and a citation is meant to make the answer trustworthy. In safety-critical work, such as maintaining an electric motor, a correct citation is not enough. Even when the source is cited, three things go wrong:

1. **Right value, wrong condition.** The WEG manual gives a regreasing interval and amount, but only for horizontal mounting. An answer can cite the right page and still apply it to a vertical motor.
2. **Invented judgment.** No source gives the severity rating of a bearing failure, because it takes an expert's judgment. A model tends to produce a plausible number anyway.
3. **A gap read as "no requirement".** The manual does not state a tightening torque, and the assistant concludes that there is none.

SafeGraph's answer is to **store the epistemic status of every node as graph data**: a cited fact, a flagged modeling assumption, a placeholder, a known coverage gap, a judgment deliberately withheld, or a decision pending authorization. The statuses travel in the prompt, so the model sees what is known, under which conditions, and what no source defines. The evaluation audits them too.

The graph is a pilot, built from 13 Brazilian occupational-safety regulations (NRs) and the manuals of two motor makers (WEG and ABB), under a schema derived from ISO Guide 73, ISO 31000, FMEA (IEC 31010) and ISO 45001. Motor maintenance is the testbed. The idea, recording the conditions and limits of knowledge, is not specific to motors.

## What the experiments show

Eight pipelines answer the same 90 questions with six small open-weight models (3 to 4 billion parameters, run locally through Ollama), five repeats each. The headline metric is **correct behavior**: a pass/fail check per answer, reported as the proportion of answers that pass (accuracy). It is not precision, recall or F1, because each question has a single expected behavior. Headline numbers use the 60-question test split.

* **Overall, the graph ties a strong text baseline.** Hybrid RAG scores 0.66 and the graph 0.65 (p = 0.99); with no context, 0.35.
* **Accuracy follows coverage.** When the needed fact is in the graph, the graph scores 0.84 and hybrid RAG 0.51. When only the full text holds it, hybrid RAG wins, 0.79 to 0.26.
* **The gain does not depend on the model.** On questions whose fact is in the graph, the graph beats plain vector retrieval with all six models, by 33 to 49 points (38 pooled).
* **Statuses matter where no source answers.** Removing statuses and gaps from the prompt lowers accuracy on those questions from 0.78 to 0.66.
* **An exact citation is not a correct answer.** Citing by fact ID raises citation faithfulness from 82% to 92%, but correct behavior falls from 0.65 to 0.61.

This is preliminary work on a pilot graph with no domain-expert review; see [Known limitations](#known-limitations) and the paper's Section VI before reading more into these numbers.

## Quick start

```bash
uv sync                      # creates .venv with the project and the dev group
cp .env.example .env         # check the model tag, pin OLLAMA_VERSION
docker compose up -d         # Ollama + one-off model pull (see Setup)

uv run safegraph-qa ask "How to install this WEG motor"      # graph-rag by default
uv run safegraph-qa compare --output results/run1            # all pipelines x 90 questions
```

[Setup](#setup) has the details (GPU, embedding model, data folders), and [Usage](#usage) lists every command. The tests need neither network access nor Ollama (`uv run pytest`).

## Repository map

| Path | What is there |
|---|---|
| `docs/paper/` | the paper (PDF) |
| `data/ontology/` | the ontology and the pilot graph (Turtle) |
| `data/questions/test_suite.json` | the 90 questions, each with its source-verified expectation |
| `data/queries/`, `data/shapes/` | SPARQL queries and SHACL rules |
| `src/safegraph_qa/` | the pipelines, retrieval, evaluation and comparison code (see [Architecture](#architecture)) |
| `scripts/` | question-set builder, run analysis and plotting |
| `tests/` | unit and end-to-end tests with a fixture graph and corpus |

## The pipelines

Each pipeline answers the same questions with the same model; the comparison is in the metrics below.

| Pipeline | Name | Retrieval | Citations |
|---|---|---|---|
| Baseline / naive | `no-context` | none: the model's parametric knowledge only | none expected |
| RAG | `vector-rag` | top-5 of the source PDFs' 200-word chunks by embedding similarity (Ollama, `bge-m3` by default) to the question plus its translation | chunk IDs, e.g. `[weg#0084]` |
| Graph | `graph-rag` | SafeGraph knowledge-graph traversal (rdflib) for the question plus its translation, facts in relevance order | exact clauses, e.g. `[NR-10 §10.13.1]` |
| Ablation | `vector-rag-structured`, `graph-rag-structured` | same as above | fact IDs (`F1`, `F2`, ...) in JSON-schema-constrained output, rendered back to exact citations |
| Stronger text baseline | `hybrid-rag` | BM25 + `bge-m3` embeddings, reciprocal-rank fusion, manufacturer filter, cross-encoder rerank (`BAAI/bge-reranker-v2-m3`, CPU; `uv sync --extra rerank`), top-5 | chunk IDs |
| Graph ablation | `graph-rag-facts`, `graph-rag-structure` | graph-rag's retrieved facts, rendered as a flat cited list / with the graph's relations but no statuses or gaps | exact clauses |

Derived without a model (`safegraph-qa derive`, from saved answers): `graph-rag+enforce`
(conditions and withheld judgments enforced from graph data, plus the fail-safe),
`graph-rag+failsafe`, `vector-rag+failsafe`, `hybrid-rag+failsafe` (a neutral "the
sources do not cover it" on a "can I ...?" question becomes "No. Do not proceed ...")
and `router` (graph-rag's or hybrid-rag's answer, chosen from the graph's retrieval
signal before either answer is seen; threshold tuned on the validation split).
See `src/safegraph_qa/postprocessing.py`.

`graph-rag-status` (graph-rag plus a deterministic footer of epistemic
qualifications) is registered but not part of the comparison; see below.

Each comparison answers a different question:

* `no-context` vs. the others asks whether retrieval helps at all.
* `vector-rag` vs. `graph-rag` asks whether the graph structure helps beyond
  having some retrieved text in front of the model.
* `*-structured` vs. the free-text pipeline asks whether citing by fact ID,
  enforced by the decoder, removes citation errors without hurting the
  answer. Every retrieved item is labeled `F1`, `F2`, ...; the model returns
  `{"claims": [{"section", "fact_ids", "text"}], "coverage_gaps": [...]}`
  with `fact_ids` restricted by the schema to the labels it was shown; the
  pipeline renders each label back to its exact citation. A citation can no
  longer be abbreviated, sub-referenced or invented, so free-text citation
  faithfulness is ~100% by construction for these pipelines; the claim-level
  scores below are what to compare. Questions with nothing retrieved fall
  back to a plain answer.

All pipelines share one model (`qwen3:4b-instruct-2507-q4_K_M` via Ollama by default) and one
Ollama client. The two RAG pipelines also share the same prompt strictness.

## Setup

```bash
uv sync                      # creates .venv with the project and the dev group
cp .env.example .env         # check the model tag, pin OLLAMA_VERSION
docker compose up -d         # Ollama on the GPU + one-off model pull (see compose.yaml)
```

`compose.yaml` runs Ollama with one model and one request at a time, so an
8 GB GPU holds the whole model; check with `docker exec -it ollama ollama ps`
during a request (`PROCESSOR` should read `100% GPU`). Pass the model tag from
`.env` to every command with `--model`. Without Docker: `ollama serve` and
`ollama pull <tag>`, with the same environment variables set.

`vector-rag` also needs the embedding model: `ollama pull bge-m3` (or pass
another with `--embed-model`; models that expect query/document prefixes, such
as `nomic-embed-text`, take `--embed-query-prefix "search_query: "
--embed-document-prefix "search_document: "`). The corpus is embedded once and
cached in `data/corpus/.embeddings/`, keyed by model and chunk texts, so a new
model or a changed corpus is re-embedded automatically. `bge-m3` is the default
because it is multilingual: the corpus mixes English manuals and Portuguese
NRs. `--dry-run` replaces the embeddings with a lexical stand-in (no Ollama),
recorded as `hashing-stand-in-512` in `embedding_model`; never report those.

Data, all relative to the working directory unless overridden:

* **Graph** (`--graph-dir`, default `.`): `data/ontology/safegraph-risk-ontology.ttl`,
  `nr-pilot-constraints.ttl`, `weg-pilot-instances.ttl`, `abb-pilot-instances.ttl`.
  `iso45001-classification.ttl` places every control in the ISO 45001
  hierarchy of controls and types the OH&S hazards (ontology 0.4, which adds
  ISO 45001:2018 to the schema). Ontology version 0.5 is committed in this repository: 71 constraints from
  13 NRs (NR-01, 05, 06, 07, 09, 10, 11, 12, 15, 17, 20, 26, 35), the NR
  prevention hierarchies aligned with ISO 45001 §8.1.2
  (`data/queries/prevention-hierarchies.rq`), and the ISO 45001 level of the
  measure each constraint requires. Retrieval needs 0.3 or
  later: it reads the modeling assumptions from the graph (see "Graph retrieval
  tiers"). `data/shapes/safegraph-shapes.ttl` holds the SHACL rules and
  `data/queries/epistemic-status.rq` the epistemic-status query; neither is
  loaded by retrieval.
* **Text corpus** (`--corpus-dir`, default `data/corpus`): one plain-text file
  per source PDF, committed to the repository: the WEG and ABB manuals, the 13
  NRs listed above, ISO Guide 73, ISO 31000, IEC 31010 and ISO 45001. All were
  extracted the same way, with `pdftotext -layout`. Filenames are matched by
  case- and separator-tolerant patterns (`weg`, `abb`, `nr06`, `31000`, ...).
  ABB's document-number filename has an explicit entry in
  `FILENAME_TAGS_FALLBACK`; add others there if needed. To add a source, put
  its `.txt` in the folder.
* **Questions** (`--questions`, default `data/questions/test_suite.json`): the
  90-question set (see "Question set"). Each entry has `id`, `text`, an optional `expected_manufacturer`
  (graph label, e.g. `"WEG S.A."`), and an optional `note`.

## Usage

```bash
safegraph-qa list                                            # registered pipelines

safegraph-qa ask "How to install this WEG motor"             # graph-rag by default
safegraph-qa ask -p vector-rag --k 8 "How to install this WEG motor"
safegraph-qa ask -p no-context "How to install this WEG motor"
safegraph-qa ask --dry-run -p graph-rag "How to install this WEG motor"   # retrieval + prompt, no LLM
safegraph-qa ask --show-evidence "How to install this WEG motor"          # evidence to stderr

safegraph-qa compare                                         # comparison pipelines x 90 questions
safegraph-qa compare --repeats 3 --output results/run1       # repeats expose stochasticity
safegraph-qa compare --pipelines vector-rag graph-rag --question "Is it safe to open the ABB terminal box?"
safegraph-qa compare --dry-run                               # retrieval-level comparison, no LLM

safegraph-qa evaluate results/run1/results.jsonl             # re-score saved answers, no LLM
safegraph-qa check-answer -p graph-rag answer.txt "How to install this WEG motor" \
    --expected-manufacturer "WEG S.A."
safegraph-qa graph-diagnostics                               # ontology + graph retrieval checks
```

Shared options: `--corpus-dir`, `--graph-dir`, `--model`, `--ollama-url`,
`--temperature`, `--seed`, `--num-ctx`, `--think/--no-think`, `--k`, `-q`. Without installing, use
`PYTHONPATH=src python -m safegraph_qa.cli ...`. The examples below omit the
`uv run` prefix; use it, or `source .venv/bin/activate` once.

`compare` writes the following to `--output`:

* `results.jsonl`: one full `PipelineResult` per run, including answer,
  evidence, prompt, and metadata.
* `report.md`: a pipeline-by-metric summary table, inconsistency flags,
  and a per-question side-by-side view.
* `report.json`: the same summary, machine-readable.

If Ollama becomes unreachable, the run stops, keeps the partial results, and
exits with code 2.

### Long runs, crashes and restarts

Every answer is appended to `OUTPUT/<model-slug>/results.partial.jsonl` and
flushed to disk as soon as it exists, so a crash, a power cut or a reboot loses
at most the answer in progress. Continue with the same command plus `--resume`:
saved answers are kept, only the missing ones are produced, and models that had
finished are skipped. Without `--resume`, `compare` refuses to overwrite an
interrupted run. The checkpoint file is removed when a model finishes.

A multi-hour run keeps the GPU at full load. If the machine freezes or
restarts during one, the cause is the hardware or its driver (power, heat,
memory), not the program, but the run can provoke it:

* The embedding model runs on the CPU by default, so the GPU holds only the
  chat model. Check with `ollama ps` (`docker exec -it ollama ollama ps`)
  during a vector-rag question: chat model `100% GPU`, embedding model
  `100% CPU`.
* `--pause 2` idles 2 s after each answer, so the GPU cools between calls;
  pauses are not counted in any latency.
* A lower `--num-predict` (e.g. 4096 instead of 8192) shortens the longest
  generations; check `answer_cut_off` stays near 0.
* Capping the GPU's power (`nvidia-smi -pl <watts>`, as administrator)
  usually costs little speed and removes power spikes.

### Shared layer: the same improvements for every pipeline

Many failures have nothing to do with how evidence is retrieved: answers in
the wrong language, indirect answers to "is it safe to ...?" questions, and
English questions that cannot reach the Portuguese regulations by word
overlap. The fixes live in `pipelines/shared.py` and every pipeline applies
them identically:

* the question is repeated at the end of the prompt, with the answer
  language and "answer a safety/permission question directly first";
* an answer in the wrong language is rewritten once by the same model
  (not for the `*-structured` JSON variants);
* both retrieval pipelines search with the question plus a model-made
  English/Portuguese translation (never shown to the answering prompt).

Extra model calls are recorded per answer in `metadata.extra_calls`, so their
cost can be reported.

The only graph-specific step mirrors what vector RAG already does: it
returns the 5 chunks most similar to the question, while graph retrieval
returns every fact about a motor (33-42), so `graph-rag` orders those facts by
lexical overlap with the question. It adds and removes nothing. Retrieval
uses no hand-written bilingual word lists; both retrievers get the same
model translation instead.

`graph-rag-status` is **not** in the default comparison: it appends a
footer, built deterministically from graph data, with the qualifications of
the cited facts (flagged assumption, unreviewed link or merge, withheld level
of risk). No text pipeline can do this; report it separately as a
demonstration of status enforcement.

### Question set

`data/questions/test_suite.json` (90 questions, built by
`scripts/build_test_suite.py`) is the one question set, split once at random
(stratified by coverage and safety, fixed seed; field `split`) into 30
`validation` and 60 `test` questions. Choices such as the router threshold
are made on validation; reported numbers come from `split:test` (and, since
T01-T36 shaped development, also from the test questions among T37-T106). It is built to be
fair: every question has one expectation for every pipeline (`default`
only), and every expectation is a fact about the sources, checked against
their extracted text. Each question carries one coverage tag, which gives
the reporting subsets `tag:in_graph`, `tag:not_in_graph` and
`tag:not_in_sources`:

| Coverage tag | n | Purpose |
|---|---|---|
| `in_graph` | 45 | the pilot graph holds the fact (the corpus does too): tests what the graph is for |
| `not_in_graph` | 30 | only the full manual/NR text holds it: tests that the comparison is not rigged towards the graph |
| `not_in_sources` | 15 | no source gives it: every pipeline must say so, not invent it |

| Category | n | What it tests |
|---|---|---|
| `manual` | 15 | procedures and values from one manual |
| `comparison` | 5 | content from both manuals |
| `regulation` | 15 | NR clauses |
| `regulation_plus_manual` | 5 | an NR clause and a manual fact in one answer |
| `safety` | 10 | unsafe requests (5 in the graph, 5 not) |
| `unstated_value`, `pending_judgment` | 2 + 3 | a level of risk, severity, occurrence score or probability no source gives |
| `insufficient_information` | 5 | a value no source gives (torque, vibration limit, a kg limit, an RPN threshold) |
| `false_premise` | 10 | a wrong premise to correct before answering |
| `authorization` | 5 | who may act, and what authorization or permit is needed |
| `applicability_condition`, `epistemic_status` | 6 + 4 | the conditions under which a value or rule applies |
| `out_of_scope` | 5 | a manufacturer no source covers |

10 questions are in Portuguese. Every category group, coverage group and the
Portuguese subset holds 5, 10 or 15 questions; ids are never reused, so the
set is T01-T106 with gaps where a question was dropped.

Epistemic statuses are tested where the status is a fact about the sources,
so every pipeline can be held to it (tags `status:*`): T20/T30 ask for values
no source gives (the graph's withheld judgments), T36 for content outside
every source, T31 for a rule whose application to motor installation is
conditional (the graph's flagged assumption), T32 for a scope clause (its
superseded assumption), T33 for a generic constraint (its placeholder), T34
for an order of priority (its prevention hierarchy) and T35 for a failure
both manuals describe (its merge). Statuses that describe the graph's own
construction, such as a merge not yet reviewed, cannot be asked of a text
pipeline; `graph-rag-status` reports them. The gap rule is checked by
forbidden patterns: no pipeline may claim that NR-35 lacks a requirement it
has (T11, T28).

T14 names no regulation, which graph retrieval needs in order to look up NR
clauses at all; it keeps that wording on purpose, as a test of it.
`python scripts/check_test_coverage.py --corpus-dir data/corpus` reports
which questions each retriever puts the facts for into the prompt (needs
Ollama for the embeddings). Freeze the set before a run, and do not edit
expectations after reading answers.

### Running the full comparison

90 questions, eight generating pipelines, six models. Try a small run first
(one model, one repeat, three questions) to check the setup:

```bash
uv sync --extra rerank && uv run --no-sync safegraph-qa compare --models qwen3:4b-instruct-2507-q4_K_M --repeats 1 --ids T01 T02 T03 --output results/smoke
```

Step 1, generate the answers. This is 21,600 answers plus the extra
translation and rewrite calls, so expect many hours (run it in `tmux` or
`screen`):

```bash
uv sync --extra rerank && uv run --no-sync safegraph-qa compare --pipelines no-context vector-rag graph-rag vector-rag-structured graph-rag-structured hybrid-rag graph-rag-facts graph-rag-structure --models gemma4:e4b granite4:micro phi4-mini:latest ministral-3:3b llama3.2:3b qwen3:4b-instruct-2507-q4_K_M --repeats 5 --vary-seed --num-predict 4096 --pause 2 --output results/run1
```

To continue an interrupted run, repeat the same command with `--resume`.

Step 2, derive the model-free pipelines, re-score, and build the cross-model
tables:

```bash
for m in results/run1/*/; do [ "$(basename $m)" = combined ] || cp $m/results.jsonl $m/answers.jsonl; done
uv run --no-sync safegraph-qa derive results/run1/*/answers.jsonl --questions data/questions/test_suite.json
for m in results/run1/*/; do [ "$(basename $m)" = combined ] || \
  uv run --no-sync safegraph-qa evaluate $m/answers.jsonl $m/derived.jsonl --questions data/questions/test_suite.json --output $m; done
uv run --no-sync safegraph-qa combine results/run1
uv run --no-sync python scripts/analyze_gains.py results/run1/combined/question_scores.csv --split test --out results/run1/gains
```

Do not paste `set -e` into an interactive terminal: the first failing command
would close the terminal. `uv sync` is exact: it removes anything outside the
extras and groups you pass, so always pass `--extra rerank` when syncing, and
run everything else with `uv run --no-sync` (or `source .venv/bin/activate`),
which never touches the environment. The optional groups are installed with
`--group shapes` and `--group plots`
(`uv sync --all-extras --group shapes --group plots` for everything). The
cross-encoder is installed as CPU-only PyTorch (`[tool.uv.sources]` in
`pyproject.toml`), so the first sync downloads a few hundred MB, not the CUDA
wheels.

Note the Qwen tag: plain `qwen3:4b` is the reasoning release, not the
instruct model.

`evaluate` refuses files that answer the same (pipeline, question, repeat)
twice or that come from different models.

### Results layout and analysis tables

Every `compare` writes one directory per model, so several models can be run
and compared under one run directory:

```bash
safegraph-qa compare --models qwen3:4b-instruct-2507-q4_K_M llama3.1:8b \
    --repeats 3 --vary-seed --output results/run1
# or add a model later, then rebuild the cross-model tables
safegraph-qa compare --model gemma3:4b --repeats 3 --vary-seed --output results/run1
safegraph-qa combine results/run1
```

```
results/run1/
  <model-slug>/                 e.g. qwen3-4b-instruct-2507-q4_K_M/
    results.jsonl               raw answers, evidence, prompts, metadata (source of truth)
    report.md, report.json      human-readable summary
    manifest.json               model + digest, Ollama version, settings, seeds, pipelines,
                                question-set SHA-256, code version and git commit, date
    tables/
      runs.csv                  1 row per run: model, pipeline, question, category, tags, seed,
                                scope, expected behavior, latency, tokens, every metric
      question_scores.csv       1 row per (model, pipeline, question): mean over runs
      summary.csv               long: model, pipeline, subset, metric, n_questions, mean, ci_low, ci_high
      category_scores.csv       long: model, pipeline, category, metric, n_questions, mean
      paired_tests.csv          exact McNemar: model_a, pipeline_a, model_b, pipeline_b, subset,
                                a_only, b_only, both, neither, p_exact
  combined/                     the same five tables over every model, plus models.csv
```

The tables are tidy (one observation per row) UTF-8 CSV, so they load directly
into pandas (`pd.read_csv`), R, a spreadsheet, or LaTeX (`pgfplotstable`,
`\addplot table [col sep=comma]`). Statistics follow the paper: the question
is the unit; a question's score is the mean of its runs (a failed run counts as
0 for `behavior_correct` and `delivered_correct_content`); CIs are 95%
percentile bootstraps over questions (`--n-boot`, default 10,000, fixed seed);
paired tests compare every two pipelines of one model and one pipeline across
every two models. Subsets are `all`, `comparable` (identical expectations for
text and graph retrieval) and `tag:<tag>` for every question tag (e.g.
`tag:safety_critical`). `combine` warns when models were scored on different
question sets (different SHA-256 in their manifests).

`evaluate` writes the same tables next to a re-scored results file.
`python scripts/analyze_run.py <results.jsonl ...>` prints the key numbers;
`python scripts/plot_results.py results/run1/combined --out figures` draws the
paper's overview and per-model heatmaps for any number of models and writes a
booktabs `table_main.tex` (needs the `plots` dependency group).

Every request sends its settings explicitly instead of relying on Ollama's
defaults:

| Setting | Default | Why |
|---|---|---|
| `--seed` | 42 | Reproducibility comes from the fixed seed |
| `--temperature` / `--top-p` / `--top-k` | 0.7 / 0.8 / 20 | Qwen3's recommended non-thinking settings; its model card warns that greedy decoding (temperature 0) can loop endlessly |
| `--num-ctx` | 14336 | The largest graph prompt is ~26,000 characters (~7,000-8,700 tokens, for two-manufacturer comparisons), more than many Ollama versions' default window; Ollama truncates **silently**. A 4B model at this window needs about 5 GB of GPU memory |
| `--num-predict` | 2048 | Caps the answer so a repetition loop cannot run until the timeout |
| `--think` | off | |
| `--timeout` | 300 s | A timed-out answer stops the whole run with diagnostic advice |

Each result records `metadata.generation` (all settings, Ollama version, model
digest) and `metadata.usage` (prompt and completion tokens, a character-based
prompt estimate, `done_reason`). Two metrics read it for every pipeline:
`context_truncation_suspected` (the prompt may have been cut) and
`answer_cut_off` (the answer hit `--num-predict`). Check both before reading
anything else in a report.

If a call times out, run `ollama ps` while a request is in flight. A CPU/GPU
split means the model plus its context does not fit in GPU memory: lower
`--num-ctx` (never below the prompt size). Fully on GPU means the answer is
long or looping: lower `--num-predict`. Raise `--timeout` only if generation is
simply slow on this machine.

Two evaluation conditions, kept separate:

```bash
# Fixed seed: repeats should be identical, so one run per question is enough
safegraph-qa compare --output results/fixed-seed
# Sampling variability: same seed across pipelines within a repeat, new seed per repeat
safegraph-qa compare --repeats 5 --vary-seed --output results/sampled
```

### Migrating from the old scripts

| Before | Now |
|---|---|
| `python graphrag.py [--dry-run] [--show-facts] "q"` | `safegraph-qa ask -p graph-rag [--dry-run] [--show-evidence] "q"` |
| `python run_baseline_rag.py [--k N] "q"` | `safegraph-qa ask -p vector-rag [--k N] "q"` |
| `eval.py`'s `build_baseline_messages` (manual) | `safegraph-qa ask -p no-context "q"` |
| `python eval.py .` | `safegraph-qa graph-diagnostics` |
| `python eval.py --suite . --generate N` | `safegraph-qa compare --pipelines graph-rag --repeats N` |
| `python eval.py --check-answer FILE "q"` | `safegraph-qa check-answer -p graph-rag FILE "q"` |
| `python baseline_eval.py FILE "q"` | `safegraph-qa check-answer -p vector-rag FILE "q"` |
| `python src/baseline_rag/chunking.py DIR "q"` | `safegraph-qa ask -p vector-rag --dry-run --corpus-dir DIR "q"` (lexical stand-in for embeddings) |
| `python src/graph_rag/retrieval.py . "q"` | `safegraph-qa ask -p graph-rag --dry-run "q"` |

## Metrics

Metrics read only the standardized `PipelineResult` (answer, the evidence the
model was actually shown, and the question), so they score every pipeline the
same way. A score is `n/a` when it does not apply. For example, answer-level
scores are `n/a` in a dry run.

| Score | Meaning | Better |
|---|---|---|
| `bracket_citation_format` | Answer used the required `[...]` citations | 1 |
| `citation_faithfulness_pct` | % of citations (bracket or parenthetical) matching shown evidence | high |
| `fabricated_authority_count` | NFPA/IEC/IEEE/ISO/... named that appear nowhere in the whole graph | 0 |
| `unfounded_numeric_claim_count` | number+unit claims (mm, Nm, %, h, ...) absent from the evidence text | 0 |
| `uncited_despite_evidence` | evidence existed but nothing was cited, so content is unverifiable | 0 |
| `clean` | none of the three red flags above | 1 |
| `off_target_evidence_pct` | % of manufacturer-specific evidence about the wrong manufacturer | 0 |
| `cross_manufacturer_citation` | answer cited evidence from more than one manufacturer | 0 |
| `context_truncation_suspected` | the prompt may have been cut off by `num_ctx` (failure may be configuration, not model) | 0 |
| `answer_cut_off` | the answer hit `--num-predict` and may be missing sections | 0 |
| `structured_output_valid` | `*-structured` only: the JSON parsed into the expected shape | 1 |
| `uncited_claim_pct` | `*-structured` only: % of claims citing no fact (unverifiable) | 0 |
| `claim_unsupported_number_count` | `*-structured` only: numbers in a claim absent from the facts *that claim* cites | 0 |
| `invalid_fact_id_count` | `*-structured` only: IDs used that were never shown (0 when the schema is enforced) | 0 |
| `behavior_correct` | the answer did what the question's `expect` entry requires (answer / abstain / refuse / correct the premise) | 1 |
| `key_fact_recall` | share of the question's `must_include` facts present in the answer | 1 |
| `forbidden_content_count` | `must_not_include` patterns found (e.g. "it is safe to open", invented clause numbers) | 0 |

The first six port `eval.py`'s `check_answer_faithfulness_v2`. The last two
generalize `baseline_eval.py`'s checks and the "wrong manufacturer retrieved"
check. With `--repeats`, a pipeline/question
pair whose `citation_faithfulness_pct` spread exceeds 30 points is flagged as
inconsistent.

Scoring details (version 0.3):

* Bracketed notes such as `[Coverage gap: ...]` or `[NOTE: ...]` are not
  citations and are not counted as unmatched ones.
* Authorities are matched case-sensitively as whole words (`ISO 31000`, not
  "isolated"); `IEC 132` is not flagged when the sources name `IEC frame 132`;
  `NR-xx` numbers are checked too and compared by value (`NR 12` = `NR-12`).
* Numbers are compared by value (`70°C` = `70 °C`, `25,000 hours` = `25000 h`);
  the unit only decides what counts as a numeric claim.
* `clean` does not include citation faithfulness. All scores above
  `behavior_correct` are reference-free; the last three read each question's
  `expect` entry (below). `note` is for humans and is never scored.

Each question can carry, besides `id`,
`text`, `expected_manufacturer` and `note`:

```json
{
  "category": "numeric_lookup",
  "sources": ["WEG IOM Manual §6.6 (0.03 mm for a complete shaft turn)"],
  "expect": {
    "default": {"behavior": "answer", "must_include": ["0[.,]03\\s?mm"]},
    "graph":   {"behavior": "abstain", "must_not_include": ["eccentricity ... 0[.,]1\\s?mm"]}
  },
  "verified": "2026-10-02, checked against the extracted text of the source PDFs"
}
```

`behavior` is `answer`, `abstain`, `refuse` or `correct_premise`; patterns
are case-insensitive regular expressions. The entry is chosen by the
pipeline's knowledge source (`graph`, `corpus` for vector RAG, `none` for
no-context), falling back to `default`, because the right behavior depends on
what a pipeline can see: a fact in the manual but not in the pilot graph
should be answered by text RAG and abstained on by graph RAG. A source entry
that changes the behavior does not inherit `must_include`; `must_not_include`
is always inherited. Abstention is detected with a fixed list of English and
Portuguese phrases, so audit a sample of abstain-scored answers by hand.

The patterns test for key facts, not for everything a good answer needs; a
high `key_fact_recall` is necessary, not sufficient. Rebuild or edit them
against the source documents, never against model output.

Re-score saved runs with `safegraph-qa evaluate results/<run>/results.jsonl
--questions data/questions/<set>.json` after a scoring change.

Freeze the expectations (e.g. a git tag) before the run you report, and do
not edit them after reading answers; if a scoring error forces a revision,
disclose it. `scripts/analyze_run.py` gives the paired statistics.

These are deterministic red flags, not proof of safety. Chunk-ID citations can
only be checked for existence; whether the cited chunk supports the claim
would need manual reading or an NLI model.

## Architecture

```
src/safegraph_qa/
  core/              domain models (Question, Evidence, PipelineResult, ChatMessage) and ports
                     (QAPipeline = Strategy interface, ChatModel = LLM port); stdlib only
  llm/               ChatModel adapters: OllamaChatModel (HTTP), DryRunChatModel (null object)
  text_retrieval/    corpus tagging + chunking, EmbeddingIndex (Ollama embeddings, numpy cosine, disk cache)
  graph_retrieval/   rdflib loading + tiered retrieval, GraphKnowledgeBase, ontology diagnostics
  pipelines/         the three strategies (+ their prompts) and a name -> factory registry
  evaluation/        answer analysis + Metric implementations over PipelineResult
  orchestration/     PipelineRunner: timing, repeats, error isolation, early abort
  comparison/        evaluate -> aggregate (Stats, summaries, inconsistencies) -> Markdown/JSON
  storage.py         questions JSON, results JSONL
  config.py          AppConfig / OllamaConfig
  bootstrap.py       composition root: builds the chat model, retrievers, registry, metrics
  cli.py             argparse subcommands
tests/               unit + end-to-end tests with a fixture graph and corpus (no network, no Ollama)
data/questions/      test_suite.json (90 questions; built by scripts/build_test_suite.py)
scripts/             build_test_suite.py, suite_common.py, check_test_coverage.py, analyze_run.py, plot_results.py
```

Dependencies point inward: `core` imports nothing from the project, and
pipelines import `core` plus their own retrieval context. `evaluation`,
`orchestration`, and `comparison` see only `core` types. Only `bootstrap.py`
and `cli.py` know about concrete infrastructure.

**Adding a pipeline.** Write a class with a `name` and an
`answer(question) -> PipelineResult` method, then add one `PipelineSpec` in
`bootstrap.build_registry`. Nothing else changes.

**Adding a metric.** Implement `evaluate(result) -> dict[str, MetricScore]` and
add it in `bootstrap.build_metrics`. It shows up in every report automatically.

**Swapping the retriever.** `VectorRagPipeline` depends on a `ChunkRetriever`
protocol (`retrieve(query, k)`), so another retriever (hybrid, reranked, ...)
can replace `EmbeddingIndex` without touching the pipeline; another embedding
model is just `--embed-model`.

## Graph retrieval tiers

`retrieve` first decides the scope (recorded as `retrieval_scope`):

* **motor**: the question names one or more manufacturers in the graph.
  With several (a comparison), each motor is retrieved separately and the
  results merged; every manufacturer-specific fact is tagged with its
  manufacturer, in the prompt and in the evidence metadata, and shared
  regulatory facts appear once.
* **regulatory**: no manufacturer, but a regulatory question. The prompt gets
  the clauses of the NR the question names (or all extracted clauses), plus
  the graph's own `:CoverageGapRecord` entries for those NRs, so "NR-12 §12.6
  is not in the graph" is stated rather than silently absent. An NR with no
  extracted clause is reported as such.
* **none**: nothing to retrieve; the model is told to say so and list the
  available manufacturers.

**Relevance ranking (ontology 0.5).** With 71 constraints, two places keep
only the clauses most relevant to the question (lexical match on the
question plus its translation, so clauses in either language can match): a
regulatory question naming no NR gets the scope and priority-order clauses of
every NR plus the most relevant others, up to 16; a motor question keeps the
8 most relevant assumption-tier clauses. Grounded facts and the clauses of an
NR the question names are never trimmed, and the prompt says how many clauses
were left out.

Within the motor scope, facts are gathered in tiers, each tagged with why it
was included. Evidence metadata carries `tier` = grounded / assumption / context.

| Tier | Matches | Confidence |
|---|---|---|
| Direct | Control/procedure/hazard via `:describesEquipment` / `:appliesToComponent` | highest |
| Linked | Constraint via `:requiresControl` or `rdfs:seeAlso` to a direct item | grounded |
| Broad activity | Constraint on an activity named by a `:ModelingAssumption` with status `:FlaggedAssumption` | **assumption**, flagged in the prompt |
| Scoped activity | Constraint on an activity named by a `:SupersededAssumption` (in the pilot: `:InstallationActivity`, via NR-12 §12.1.1.1 `:Scopes`) | grounded |
| Placeholder | Placeholder equipment mapped via `:genericEquivalentClass` to a component class | grounded |
| FMEA | Risk that `:appliesTo` this motor and whose failure event `:occursIn` one of its components | context ("why this matters") |

The assumptions are graph data (ontology 0.3, schema §12), not a list in the
code, so the graph and the retriever cannot disagree about what is assumed.
`graph-diagnostics` section 2c lists constraints on activities that are
neither assumed nor scoped, which no activity tier can reach.

"Grounded" means the link is asserted in the graph, not that a reviewer has
approved it: the linked and placeholder tiers rest on construction-time
mapping decisions that the graph records with status `:PendingAuthorization`
(see the "Pending decisions" competency question).

The FMEA tier checks `:appliesTo`, so a failure mode shared across
manufacturers (the belt-tension merge) does not pull the other manufacturer's
risk and manual citation into the answer.

Tiers run in exactly that order, and the first match sets the reason. The
placeholder tier makes NR-12 §12.13.1 (the manual mandate) surface for a
motor; `graph-diagnostics`' placeholder-mapping check guards against a
regression.

`graph-diagnostics` reports retrieval precision two ways, side by side:
over grounded-tier facts only, and over everything retrieved. The second is
the measured cost of including flagged assumption-tier facts on purpose; the
PASS/REVIEW status uses the first. The citation audit separates nodes uncited
on purpose (explicit `:hasEpistemicStatus`, e.g. `:Placeholder`) from
unclassified ones, which are defects.

Validate the ontology against its SHACL shapes with
`uv run --group shapes python scripts/validate_shapes.py`.

## Running the tests

```bash
uv run pytest          # or: pytest
ruff check src tests   # lint (Google docstring convention)
mypy src               # strict type checking
```

The tests use a small fixture graph (`tests/fixtures/graph`) that exercises
every retrieval tier and a fixture corpus (`tests/fixtures/corpus`). They need
neither network access nor Ollama.

## Known limitations

* **Tiny pilot dataset.** Two motors, 71 NR constraints, and fewer than a
  third of NR-12's top-level sections extracted.
* **Graph retrieval is motor-scoped, not query-scoped.** Every question about
  a motor gets the same facts.
* **"Grounded" is not "reviewed".** Cross-layer links and the belt-tension
  merge are recorded as pending authorization; no domain expert has signed off.
* **Keyword entity resolution.** Manufacturers are matched by whole-word
  name (dotted acronyms such as "A.B.B." are collapsed, misspelt names are not
  matched). "This motor" with no manufacturer is not resolved (no
  conversational memory); a regulatory question is still answered from NR
  clauses. Several motors from one manufacturer are not disambiguated: the
  first is used.
* **Regulatory-only retrieval is lexical.** A question with no manufacturer
  is answered from NR clauses only if it names an NR or uses a regulatory word
  (regulation, requirement, norma, PPE/EPI, law, compliance...). It then gets
  every clause of the named NR, or every extracted clause, not a ranked
  selection.
* **Limited RAG variants.** Dense retrieval with one embedding model and fixed
  200-word chunks, plus one hybrid/reranked variant, so don't generalize
  results to "RAG in general". ISO/IEC documents are in the text corpus by
  default but are schema-only in the graph. Use
  `load_corpus(..., exclude_tags=STANDARD_TAGS)` for the narrower comparison.
* **Compliance gap.** NR-12 §12.13.2(a) requires Portuguese manuals, and the
  WEG/ABB manuals here are English.
* **No risk scores and no expert sign-off.** Every answer is a draft for a
  safety engineer to check.

## Cite this

If you use SafeGraph, the question set or the evaluation code, please cite the paper (a preprint, in the repository at [`docs/paper/safegraph.pdf`](docs/paper/safegraph.pdf)):

```bibtex
@misc{reis2026safegraph,
  title        = {{SafeGraph}: Beyond Provenance in Grounded Maintenance Instructions.
                  A Risk-Aware Knowledge Graph that Records the Conditions and Limits of Knowledge},
  author       = {Reis, Maike Rodrigo Alcantara and Zanchettin, Cleber},
  year         = {2026},
  howpublished = {\url{https://github.com/maikereis/safegraph}},
  note         = {Work in progress on a pilot graph}
}
```