import json
from pathlib import Path

import pytest

from safegraph_qa import cli

FIXTURES = Path(__file__).parent / "fixtures"
COMMON = ["--corpus-dir", str(FIXTURES / "corpus"), "--graph-dir", str(FIXTURES / "graph"), "-q"]


def test_list(capsys):
    assert cli.main(["list"]) == 0
    assert "graph-rag" in capsys.readouterr().out


def test_ask_dry_run_prints_prompt(capsys):
    assert cli.main(["ask", "-p", "graph-rag", "--dry-run", *COMMON, "How to install this WEG motor"]) == 0
    out = capsys.readouterr()
    assert "[SYSTEM]" in out.out and "EQUIPMENT: WEG W22 motor" in out.out
    assert "--- Evidence" in out.err


def test_compare_dry_run_writes_outputs_and_reevaluates(tmp_path, capsys):
    """Runs the eight comparison pipelines end to end, as `compare` does, without an LLM."""
    out_dir = tmp_path / "run"
    args = ["compare", "--dry-run", *COMMON, "--output", str(out_dir), "--n-boot", "50",
            "--question", "How to install this WEG motor", "--question", "Siemens?"]
    assert cli.main(args) == 0
    assert "| metric | no-context | vector-rag | graph-rag |" in capsys.readouterr().out
    model_dir = out_dir / "qwen3-4b-instruct-2507-q4_K_M"
    assert len((model_dir / "results.jsonl").read_text().splitlines()) == 16
    assert json.loads((model_dir / "report.json").read_text())["pipelines"] == [
        "no-context", "vector-rag", "graph-rag", "vector-rag-structured", "graph-rag-structured", "hybrid-rag",
        "graph-rag-facts", "graph-rag-structure"]
    for table in ("runs", "question_scores", "summary", "category_scores", "paired_tests"):
        assert (model_dir / "tables" / f"{table}.csv").exists()
        assert (out_dir / "combined" / f"{table}.csv").exists()
    assert json.loads((model_dir / "manifest.json").read_text())["n_runs"] == 16

    assert cli.main(["evaluate", *COMMON, str(model_dir / "results.jsonl"), "--output", str(tmp_path / "re"),
                     "--n-boot", "50"]) == 0
    assert (tmp_path / "re" / "report.md").exists() and (tmp_path / "re" / "tables" / "summary.csv").exists()


def test_compare_runs_each_model_into_its_own_directory_and_combines_them(tmp_path):
    out_dir = tmp_path / "run"
    assert cli.main(["compare", "--dry-run", *COMMON, "--output", str(out_dir), "--n-boot", "20",
                     "--pipelines", "graph-rag", "--question", "How to install this WEG motor",
                     "--models", "model-a:4b", "model-b"]) == 0
    assert (out_dir / "model-a-4b" / "results.jsonl").exists() and (out_dir / "model-b" / "results.jsonl").exists()
    assert "model-b" in (out_dir / "combined" / "models.csv").read_text()
    summary = (out_dir / "combined" / "summary.csv").read_text()
    assert "model-a:4b,graph-rag" in summary and "model-b,graph-rag" in summary  # models kept apart
    assert cli.main(["combine", str(out_dir), "--n-boot", "20"]) == 0
    assert cli.main(["combine", str(tmp_path / "empty")]) == 1


def test_check_answer_scores_saved_text(tmp_path, capsys):
    answer = tmp_path / "a.txt"
    answer.write_text("Disconnect power [WEG IOM Manual §3 SAFETY INSTRUCTIONS]. Use NFPA 70E.")
    assert cli.main(["check-answer", *COMMON, str(answer), "How to install this WEG motor"]) == 0
    scores = json.loads(capsys.readouterr().out)
    assert scores["citation_faithfulness_pct"]["value"] == 100.0
    assert scores["fabricated_authority_count"]["value"] == 1.0


def test_graph_diagnostics(capsys):
    questions = Path(__file__).parents[1] / "data/questions/test_suite.json"
    assert cli.main(["graph-diagnostics", *COMMON, "--questions", str(questions)]) == 0
    assert "COMPETENCY QUESTION" in capsys.readouterr().out


def test_user_errors_exit_cleanly(tmp_path, capsys):
    assert cli.main(["ask", "-p", "nope", *COMMON, "q"]) == 1
    assert cli.main(["compare", *COMMON, "--questions", str(tmp_path / "missing.json")]) == 1
    err = capsys.readouterr().err
    assert "Unknown pipeline 'nope'" in err and "Question file not found" in err


def test_generation_flags_reach_the_config():
    args = cli.build_parser().parse_args(
        ["ask", "--seed", "7", "--num-ctx", "8192", "--think", "--temperature", "0.7", "q"]
    )
    ollama = cli._config_from_args(args).ollama
    assert (ollama.seed, ollama.num_ctx, ollama.think, ollama.temperature) == (7, 8192, True, 0.7)
    defaults = cli._config_from_args(cli.build_parser().parse_args(["ask", "q"])).ollama
    assert (defaults.temperature, defaults.top_p, defaults.top_k, defaults.think) == (0.7, 0.8, 20, False)
    assert (defaults.num_ctx, defaults.num_predict, defaults.timeout_seconds) == (14336, 2048, 300.0)
    tuned = cli._config_from_args(cli.build_parser().parse_args(
        ["ask", "--num-predict", "512", "--timeout", "900", "--top-k", "40", "q"])).ollama
    assert (tuned.num_predict, tuned.timeout_seconds, tuned.top_k) == (512, 900.0, 40)


def test_ask_reports_a_timeout_without_a_traceback(monkeypatch, capsys):
    from safegraph_qa.llm.ollama import ChatModelTimeoutError, OllamaChatModel

    def time_out(self, messages):
        raise ChatModelTimeoutError("Ollama did not answer within 300 s")

    monkeypatch.setattr(OllamaChatModel, "complete", time_out)
    assert cli.main(["ask", *COMMON, "How to install this WEG motor"]) == 2
    err = capsys.readouterr().err
    assert "did not answer within 300 s" in err and "Traceback" not in err


def test_interrupted_compare_resumes_from_its_checkpoint(tmp_path, monkeypatch):
    from safegraph_qa.orchestration import runner as runner_module

    out_dir = tmp_path / "run"
    args = ["compare", "--dry-run", *COMMON, "--output", str(out_dir), "--n-boot", "20",
            "--pipelines", "no-context", "graph-rag", "--question", "How to install this WEG motor",
            "--question", "Siemens?"]
    original = runner_module.PipelineRunner.run_one
    calls = {"n": 0}

    def crash_after_three(self, pipeline, question, run_index=0):
        calls["n"] += 1
        if calls["n"] == 4:
            raise KeyboardInterrupt  # stands in for the machine going down
        return original(self, pipeline, question, run_index)

    monkeypatch.setattr(runner_module.PipelineRunner, "run_one", crash_after_three)
    with pytest.raises(KeyboardInterrupt):
        cli.main(args)
    model_dir = out_dir / "qwen3-4b-instruct-2507-q4_K_M"
    partial = model_dir / "results.partial.jsonl"
    assert len(partial.read_text().splitlines()) == 3 and not (model_dir / "results.jsonl").exists()
    assert cli.main(args) == 1  # refuses to overwrite the interrupted run without --resume

    monkeypatch.setattr(runner_module.PipelineRunner, "run_one", original)
    calls["n"] = 0
    counting = []
    monkeypatch.setattr(runner_module.PipelineRunner, "run_one",
                        lambda self, *a, **k: counting.append(a) or original(self, *a, **k))
    assert cli.main([*args, "--resume"]) == 0
    assert len(counting) == 1  # only the missing answer was produced
    assert len((model_dir / "results.jsonl").read_text().splitlines()) == 4 and not partial.exists()


def test_added_questions_can_be_run_alone_and_merged_with_an_earlier_run(tmp_path):
    from safegraph_qa.storage import load_results

    questions = Path(__file__).parents[1] / "data/questions/test_suite.json"
    common = ["--dry-run", *COMMON, "--questions", str(questions), "--n-boot", "20", "--pipelines", "no-context"]
    assert cli.main(["compare", *common, "--ids", "T01", "T02", "--output", str(tmp_path / "a")]) == 0
    assert cli.main(["compare", *common, "--ids", "T36", "--output", str(tmp_path / "b")]) == 0
    model = "qwen3-4b-instruct-2507-q4_K_M"
    first, second = tmp_path / "a" / model / "results.jsonl", tmp_path / "b" / model / "results.jsonl"
    assert {r.question.id for r in load_results(second)} == {"T36"}
    out = tmp_path / "merged" / model
    assert cli.main(["evaluate", *COMMON, str(first), str(second), "--questions", str(questions),
                     "--output", str(out), "--n-boot", "20"]) == 0
    assert (out / "tables" / "question_scores.csv").read_text().count("\ndry-run,") == 3
    assert cli.main(["evaluate", *COMMON, str(first), str(first), "--output", str(tmp_path / "x")]) == 1
    assert cli.main(["compare", *common, "--ids", "T999", "--output", str(tmp_path / "c")]) == 1
