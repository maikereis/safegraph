"""Command-line entry point: ``safegraph-qa <command> ...``.

Commands:
    list               Show the registered pipelines.
    ask                Ask one pipeline one question (replaces graphrag.py and
                       run_baseline_rag.py).
    compare            Run several pipelines over a question set, then score,
                       aggregate and report (replaces eval.py --suite --generate).
    evaluate           Re-score a saved results file without calling the model.
    check-answer       Score one saved answer text for a pipeline/question
                       (replaces eval.py --check-answer and baseline_eval.py).
    graph-diagnostics  Ontology checks + graph resolution/precision suite
                       (replaces eval.py's default report).
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import logging
import sys
from collections.abc import Callable, Sequence
from pathlib import Path

from safegraph_qa.bootstrap import AppContext, build_metrics, build_registry
from safegraph_qa.comparison.aggregation import compare, evaluate_results
from safegraph_qa.comparison.report import render_markdown, report_to_dict
from safegraph_qa.config import AppConfig, EmbeddingConfig, OllamaConfig, RerankConfig
from safegraph_qa.core.models import PipelineResult, Question
from safegraph_qa.core.ports import ChatModelUnavailableError
from safegraph_qa.evaluation.metrics import ReferenceAnswerMetric
from safegraph_qa.graph_retrieval.diagnostics import render_diagnostics
from safegraph_qa.orchestration.runner import PipelineRunner, result_key
from safegraph_qa.pipelines.registry import UnknownPipelineError
from safegraph_qa.reporting import combine, model_slug, write_manifest, write_tables
from safegraph_qa.reporting.tables import model_of
from safegraph_qa.storage import ResultCheckpoint, load_questions, load_results, save_results

logger = logging.getLogger(__name__)

DEFAULT_QUESTIONS = Path("data/questions/test_suite.json")
DEFAULT_OUTPUT = Path("results")
PARTIAL_RESULTS = "results.partial.jsonl"  # every answer, appended as it is produced; removed when a model finishes


def _common_options() -> argparse.ArgumentParser:
    parent = argparse.ArgumentParser(add_help=False)
    parent.add_argument("--corpus-dir", type=Path, default=AppConfig.corpus_dir,
                        help="Directory of corpus .txt files for vector-rag (default: data/corpus)")
    parent.add_argument("--graph-dir", type=Path, default=AppConfig.graph_dir,
                        help="Directory containing data/ontology/*.ttl for graph-rag (default: .)")
    parent.add_argument("--model", default=OllamaConfig.model, help="Ollama model shared by all pipelines")
    parent.add_argument("--ollama-url", default=OllamaConfig.url, help="Ollama /api/chat URL")
    parent.add_argument("--temperature", type=float, default=OllamaConfig.temperature,
                        help="Sampling temperature (default %(default)s, Qwen3's recommendation; avoid 0, "
                             "which can loop -- reproducibility comes from --seed)")
    parent.add_argument("--top-p", type=float, default=OllamaConfig.top_p, help="Default %(default)s")
    parent.add_argument("--top-k", type=int, default=OllamaConfig.top_k, help="Default %(default)s")
    parent.add_argument("--seed", type=int, default=OllamaConfig.seed,
                        help="Sampling seed sent with every request (default %(default)s)")
    parent.add_argument("--num-ctx", type=int, default=OllamaConfig.num_ctx,
                        help="Context window in tokens, sent with every request so long prompts are not "
                             "silently truncated (default %(default)s)")
    parent.add_argument("--num-predict", type=int, default=OllamaConfig.num_predict,
                        help="Maximum answer tokens, so no call runs unbounded (default %(default)s)")
    parent.add_argument("--think", action=argparse.BooleanOptionalAction, default=OllamaConfig.think,
                        help="Enable the model's reasoning phase (default: off)")
    parent.add_argument("--timeout", type=float, default=OllamaConfig.timeout_seconds,
                        help="Seconds to wait for one answer before stopping the run (default %(default)s)")
    parent.add_argument("--k", type=int, default=AppConfig.top_k, help="Chunks retrieved by vector-rag (default 5)")
    parent.add_argument("--embed-model", default=EmbeddingConfig.model,
                        help="Ollama embedding model for vector-rag (default %(default)s, multilingual)")
    parent.add_argument("--embed-url", default=EmbeddingConfig.url, help="Ollama /api/embed URL")
    parent.add_argument("--embed-query-prefix", default="",
                        help='Text before each query, for models that need one (nomic-embed-text: "search_query: ")')
    parent.add_argument("--embed-document-prefix", default="",
                        help='Text before each chunk (nomic-embed-text: "search_document: ")')
    parent.add_argument("--embed-gpu", action=argparse.BooleanOptionalAction, default=EmbeddingConfig.on_gpu,
                        help="Run the embedding model on the GPU (default: CPU, leaving the GPU to the chat model)")
    parent.add_argument("--rerank-model", default=RerankConfig.model,
                        help="Cross-encoder for hybrid-rag (default %(default)s; needs the [rerank] extra)")
    parent.add_argument("--rerank-device", default=RerankConfig.device,
                        help="Device for the cross-encoder (default %(default)s, leaving the GPU to the chat model)")
    parent.add_argument("--embed-cache", type=Path, default=None,
                        help="Directory for cached chunk embeddings (default: <corpus-dir>/.embeddings)")
    parent.add_argument("--quiet", "-q", action="store_true", help="Only log warnings and errors")
    return parent


def build_parser() -> argparse.ArgumentParser:
    """Defines all subcommands and their options."""
    common = _common_options()
    parser = argparse.ArgumentParser(prog="safegraph-qa", description=__doc__.split("\n\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)

    commands.add_parser("list", parents=[common], help="List registered pipelines")

    ask = commands.add_parser("ask", parents=[common], help="Ask one pipeline one question")
    ask.add_argument("question")
    ask.add_argument("--pipeline", "-p", default="graph-rag", help="Pipeline name (default: graph-rag)")
    ask.add_argument("--dry-run", action="store_true", help="Skip the LLM; print the prompt instead")
    ask.add_argument("--show-evidence", action="store_true", help="Print retrieved evidence to stderr")

    run = commands.add_parser("compare", parents=[common], help="Run and compare pipelines on a question set")
    run.add_argument("--pipelines", nargs="+", help="Pipelines to run (default: every comparison pipeline; see `list`)")
    run.add_argument("--questions", type=Path, default=DEFAULT_QUESTIONS, help="Question-set JSON file")
    run.add_argument("--question", action="append", help="Ad-hoc question (repeatable); overrides --questions")
    run.add_argument("--ids", nargs="+",
                     help="Run only these question IDs from --questions (e.g. questions added after a run); merge "
                          "the results with the earlier ones using `evaluate` with several results files")
    run.add_argument("--repeats", type=int, default=1, help="Runs per pipeline/question (default 1)")
    run.add_argument("--vary-seed", action="store_true",
                     help="Use seed, seed+1, ... for successive repeats (same seed across pipelines within a "
                          "repeat). Without it, repeats share one seed and are expected to be identical.")
    run.add_argument("--models", nargs="+",
                     help="Run the whole comparison once per model, in turn (overrides --model). Each model "
                          "gets OUTPUT/<model-slug>/; OUTPUT/combined/ then holds tables over all of them.")
    run.add_argument("--output", type=Path, default=DEFAULT_OUTPUT,
                     help="Run directory (default: results/); results go to OUTPUT/<model-slug>/")
    run.add_argument("--dry-run", action="store_true", help="Retrieval + prompts only, no LLM calls")
    run.add_argument("--n-boot", type=int, default=10_000, help="Bootstrap resamples for CIs (default 10000)")
    run.add_argument("--resume", action="store_true",
                     help="Continue an interrupted run: keep the answers already saved in "
                          "OUTPUT/<model-slug>/results.partial.jsonl and run only the missing ones")
    run.add_argument("--pause", type=float, default=0.0,
                     help="Seconds to idle after each answer, to let the GPU cool during long runs (default 0)")

    evaluate = commands.add_parser("evaluate", parents=[common],
                                   help="Re-score saved results.jsonl files (several are merged into one report)")
    evaluate.add_argument("results", type=Path, nargs="+",
                          help="One or more results.jsonl files of the same model, e.g. a run and a later run of "
                               "added questions; a (pipeline, question, repeat) present twice is an error")
    evaluate.add_argument("--output", type=Path, help="Output directory (default: next to the first results file)")
    evaluate.add_argument("--questions", type=Path,
                          help="Re-read question metadata (expectations, notes) from this set, matched by id; "
                               "without it, the questions stored in the results file are used")
    evaluate.add_argument("--n-boot", type=int, default=10_000, help="Bootstrap resamples for CIs (default 10000)")

    derive_cmd = commands.add_parser(
        "derive", parents=[common],
        help="Post-process saved answers without a model: graph-rag+enforce, *+failsafe, router (graph-rag vs "
             "hybrid-rag); writes NAME next to each results file, to pass to `evaluate` with the originals")
    derive_cmd.add_argument("results", type=Path, nargs="+",
                            help="results.jsonl files, any number of models; the router threshold is tuned on all")
    derive_cmd.add_argument("--name", default="derived.jsonl", help="Output file name (default %(default)s)")
    derive_cmd.add_argument("--questions", type=Path,
                            help="Question set to read splits and expectations from (default: as stored)")
    derive_cmd.add_argument("--router-threshold", type=float,
                            help="Fix the router threshold instead of tuning it on the validation split")

    combined = commands.add_parser("combine", parents=[common],
                                   help="Rebuild RUN_DIR/combined/ tables from every RUN_DIR/<model>/tables/")
    combined.add_argument("run_dir", type=Path)
    combined.add_argument("--n-boot", type=int, default=10_000, help="Bootstrap resamples for CIs (default 10000)")

    check = commands.add_parser("check-answer", parents=[common], help="Score a saved answer text")
    check.add_argument("answer_file", type=Path)
    check.add_argument("question")
    check.add_argument("--pipeline", "-p", default="graph-rag")
    check.add_argument("--expected-manufacturer", help="Graph manufacturer label, e.g. 'WEG S.A.'")

    diagnostics = commands.add_parser("graph-diagnostics", parents=[common], help="Ontology and graph-retrieval checks")
    diagnostics.add_argument("--questions", type=Path, default=DEFAULT_QUESTIONS)
    return parser


def _config_from_args(args: argparse.Namespace, dry_run: bool = False) -> AppConfig:
    return AppConfig(
        corpus_dir=args.corpus_dir,
        graph_dir=args.graph_dir,
        top_k=args.k,
        dry_run=dry_run,
        ollama=OllamaConfig(
            model=args.model,
            url=args.ollama_url,
            temperature=args.temperature,
            think=args.think,
            seed=args.seed,
            num_ctx=args.num_ctx,
            num_predict=args.num_predict,
            top_p=args.top_p,
            top_k=args.top_k,
            timeout_seconds=args.timeout,
        ),
        embedding=EmbeddingConfig(
            model=args.embed_model,
            url=args.embed_url,
            query_prefix=args.embed_query_prefix,
            document_prefix=args.embed_document_prefix,
            cache_dir=args.embed_cache,
            on_gpu=args.embed_gpu,
        ),
        rerank=RerankConfig(model=args.rerank_model, device=args.rerank_device),
    )


def _print_evidence(result: PipelineResult) -> None:
    for key in ("motor", "manufacturer", "coverage_gaps"):
        if key in result.metadata:
            print(f"{key}: {result.metadata[key]}", file=sys.stderr)
    print(f"--- Evidence ({len(result.evidence)}) ---", file=sys.stderr)
    for item in result.evidence:
        score = f" score={item.score:.3f}" if item.score is not None else ""
        print(f"[{item.citation}]{score} {item.text[:160]}", file=sys.stderr)


class CliError(Exception):
    """A user-facing error: printed without a traceback, exit code 1."""


def _load_questions(path: Path) -> list[Question]:
    if not path.exists():
        raise CliError(f"Question file not found: {path} (pass --questions or --question)")
    return load_questions(path)


def cmd_list(args: argparse.Namespace) -> int:
    """Prints registered pipelines."""
    for name, description in build_registry(AppContext(_config_from_args(args))).describe():
        print(f"{name:12} {description}")
    return 0


def cmd_ask(args: argparse.Namespace) -> int:
    """Answers one question with one pipeline."""
    context = AppContext(_config_from_args(args, dry_run=args.dry_run))
    pipeline = build_registry(context).create(args.pipeline)
    result = PipelineRunner().run_one(pipeline, Question(args.question))
    if args.show_evidence or args.dry_run:
        _print_evidence(result)
    if not result.succeeded:
        print(f"ERROR: {result.error}", file=sys.stderr)
        return 1
    if args.dry_run:
        print("\n--- Prompt that would be sent to the model ---\n")
        for message in result.prompt:
            print(f"[{message.role.upper()}]\n{message.content}\n")
    else:
        print("\n" + result.answer)
    return 0


def _write_report(results: list[PipelineResult], context: AppContext, output: Path, title: str,
                  n_boot: int = 10_000, manifest_extra: dict[str, object] | None = None,
                  model: str | None = None) -> str:
    """Writes report.md/json, the analysis tables (tables/*.csv) and manifest.json under ``output``."""
    evaluated = evaluate_results(results, build_metrics(context))
    report = compare(evaluated)
    markdown = render_markdown(report, title=title)
    output.mkdir(parents=True, exist_ok=True)
    (output / "report.md").write_text(markdown, encoding="utf-8")
    (output / "report.json").write_text(json.dumps(report_to_dict(report), indent=2, ensure_ascii=False),
                                        encoding="utf-8")
    write_tables(evaluated, output, n_boot=n_boot, model=model)
    write_manifest(evaluated, output, manifest_extra)
    return markdown


def _seed_schedule(args: argparse.Namespace, context: AppContext) -> Callable[[int], None] | None:
    """Per-repeat seed callback for ``--vary-seed``, or ``None``."""
    if not args.vary_seed:
        return None
    set_seed = getattr(context.chat_model, "set_seed", None)
    if set_seed is None or args.seed is None:
        logger.warning("--vary-seed ignored: the model adapter has no seed, or --seed is unset")
        return None
    base = args.seed
    return lambda run_index: set_seed(base + run_index)


def cmd_compare(args: argparse.Namespace) -> int:
    """Runs pipelines over a question set, once per model, and writes results, reports and tables.

    Each model's output goes to ``OUTPUT/<model-slug>/``; ``OUTPUT/combined/``
    is then rebuilt over every model directory found under ``OUTPUT`` (including
    models run earlier), so models can be added to a run one at a time.
    """
    questions = [Question(text) for text in args.question] if args.question else _load_questions(args.questions)
    if args.ids:
        unknown = set(args.ids) - {q.id for q in questions}
        if unknown:
            raise CliError(f"Unknown question id(s) in --ids: {', '.join(sorted(unknown))}")
        questions = [q for q in questions if q.id in set(args.ids)]
    for model in args.models or [args.model]:
        model_args = argparse.Namespace(**{**vars(args), "model": model})
        context = AppContext(_config_from_args(model_args, dry_run=args.dry_run))
        registry = build_registry(context)
        pipelines = registry.create_many(args.pipelines or registry.default_names)
        output = args.output / model_slug(model)
        checkpoint = ResultCheckpoint(output / PARTIAL_RESULTS)
        if args.resume and (output / "results.jsonl").exists() and not checkpoint.path.exists():
            logger.info("%s already finished (results.jsonl, no checkpoint); skipping it", model)
            continue
        done = {}
        if args.resume:
            done = {result_key(r): r for r in checkpoint.load() if r.succeeded}
            logger.info("Resuming %s: %d answers already saved", model, len(done))
        elif checkpoint.path.exists():
            raise CliError(f"{checkpoint.path} holds answers of an interrupted run: add --resume to continue it, "
                           "or delete the file to start again")
        batch = PipelineRunner(before_repeat=_seed_schedule(model_args, context), on_result=checkpoint,
                               pause_seconds=args.pause).run(pipelines, questions, repeats=args.repeats, done=done)
        save_results(batch.results, output / "results.jsonl")
        if batch.aborted_reason is None:
            checkpoint.path.unlink(missing_ok=True)
        title = f"Pipeline comparison: {model}" + (" (dry run: retrieval only, no answers)" if args.dry_run else "")
        markdown = _write_report(batch.results, context, output, title, args.n_boot,
                                 {"command": "compare", "requested_model": model, "dry_run": args.dry_run,
                                  "question_file": str(args.questions)}, model=model)
        print(markdown)
        print(f"Wrote {output}/: results.jsonl, report.md, report.json, manifest.json, tables/*.csv",
              file=sys.stderr)
        if batch.aborted_reason:
            print(f"ABORTED EARLY ({model}): {batch.aborted_reason}", file=sys.stderr)
            _combine_quietly(args.output, args.n_boot)
            return 2
    _combine_quietly(args.output, args.n_boot)
    return 0


def _combine_quietly(run_dir: Path, n_boot: int) -> None:
    paths = combine(run_dir, n_boot=n_boot)
    print(f"Wrote {paths['summary'].parent}/: tables over every model in {run_dir}", file=sys.stderr)


def cmd_combine(args: argparse.Namespace) -> int:
    """Rebuilds the cross-model tables of a run directory."""
    try:
        paths = combine(args.run_dir, n_boot=args.n_boot)
    except FileNotFoundError as exc:
        raise CliError(str(exc)) from exc
    for name, path in paths.items():
        print(f"{name}: {path}")
    return 0


def cmd_evaluate(args: argparse.Namespace) -> int:
    """Re-scores saved results with the current metrics."""
    context = AppContext(_config_from_args(args, dry_run=True))
    output = args.output or args.results[0].parent
    results = [r for path in args.results for r in load_results(path)]
    seen: set[tuple[str, str, int]] = set()
    for result in results:
        key = result_key(result)
        if key in seen:
            raise CliError(f"{key} appears more than once in {', '.join(map(str, args.results))}")
        seen.add(key)
    if len({model_of(r) for r in results}) > 1:
        raise CliError("The results files hold answers from different models; evaluate one model at a time")
    if args.questions:
        results = _refresh_questions(results, load_questions(args.questions))
    print(_write_report(results, context, output, "Pipeline comparison (re-evaluated)", args.n_boot,
                        {"command": "evaluate", "results_files": [str(p) for p in args.results],
                         "question_file": str(args.questions) if args.questions else None},
                        model=model_of(results[0]) if results else None))
    print(f"Wrote {output}/: report.md, report.json, manifest.json, tables/*.csv", file=sys.stderr)
    return 0


def cmd_derive(args: argparse.Namespace) -> int:
    """Writes the post-processed variants of saved answers (no model calls)."""
    from safegraph_qa.postprocessing import derive

    by_file = {path: load_results(path) for path in args.results}
    if args.questions:
        questions = load_questions(args.questions)
        by_file = {path: _refresh_questions(results, questions) for path, results in by_file.items()}
    metric = ReferenceAnswerMetric()

    def behavior(result: PipelineResult) -> float | None:
        return metric.evaluate(result)["behavior_correct"].value

    try:
        derived, summary = derive([r for rs in by_file.values() for r in rs], args.router_threshold, behavior)
    except ValueError as exc:
        raise CliError(str(exc)) from exc
    for path, results in by_file.items():
        models = {model_of(r) for r in results}
        target = path.parent / args.name
        save_results([r for r in derived if model_of(r) in models], target)
        print(f"Wrote {target}", file=sys.stderr)
    print(json.dumps(summary, indent=2))
    return 0


def _refresh_questions(results: list[PipelineResult], questions: list[Question]) -> list[PipelineResult]:
    """Swaps each result's stored question for the current version with the same id.

    Expectations live on the question, and results store the question as it was
    when they were generated; re-scoring after editing expectations needs this.
    """
    by_id = {q.id: q for q in questions}
    missing = sorted({r.question.id for r in results} - set(by_id))
    if missing:
        logger.warning("No current version of %d question(s), keeping the stored ones: %s", len(missing), missing)
    return [dataclasses.replace(r, question=by_id.get(r.question.id, r.question)) for r in results]


def cmd_check_answer(args: argparse.Namespace) -> int:
    """Scores one saved answer against the evidence its pipeline would show."""
    context = AppContext(_config_from_args(args, dry_run=True))
    pipeline = build_registry(context).create(args.pipeline)
    question = Question(args.question, expected_manufacturer=args.expected_manufacturer)
    result = dataclasses.replace(pipeline.answer(question), answer=args.answer_file.read_text(encoding="utf-8"))
    scores = evaluate_results([result], build_metrics(context))[0].scores
    print(json.dumps({name: dataclasses.asdict(score) for name, score in scores.items()}, indent=2,
                     ensure_ascii=False))
    return 0


def cmd_graph_diagnostics(args: argparse.Namespace) -> int:
    """Prints the ontology and graph-retrieval diagnostics report."""
    context = AppContext(_config_from_args(args, dry_run=True))
    print(render_diagnostics(context.knowledge_base.graph, _load_questions(args.questions)))
    return 0


COMMANDS = {
    "list": cmd_list,
    "ask": cmd_ask,
    "compare": cmd_compare,
    "evaluate": cmd_evaluate,
    "derive": cmd_derive,
    "combine": cmd_combine,
    "check-answer": cmd_check_answer,
    "graph-diagnostics": cmd_graph_diagnostics,
}


def main(argv: Sequence[str] | None = None) -> int:
    """Parses arguments, configures logging and dispatches to a command.

    Returns:
        Process exit code.
    """
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.WARNING if args.quiet else logging.INFO,
                        format="[%(levelname)s] %(message)s", stream=sys.stderr)
    try:
        return COMMANDS[args.command](args)
    except (CliError, UnknownPipelineError) as exc:
        print(f"ERROR: {exc.args[0]}", file=sys.stderr)
        return 1
    except ChatModelUnavailableError as exc:  # unreachable backend or a timed-out generation
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
