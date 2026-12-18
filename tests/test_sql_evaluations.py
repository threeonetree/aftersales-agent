import json
from pathlib import Path

from evals.run_sql_evals import evaluate_cases, results_equal
from services.user_data_service import UserDataService


def test_reference_benchmark_checks_fixed_expected_results(tmp_path):
    root = Path(__file__).resolve().parents[1]
    cases = json.loads((root / "evals/sql/cases.json").read_text(encoding="utf-8"))["cases"]
    data = UserDataService(root / "data/external/users.json", root / "data/external/records.csv", tmp_path / "data.sqlite3")
    summary = evaluate_cases(cases, data, mode="reference", output_dir=tmp_path / "results")
    assert summary["evaluation_scope"] == "reference_plan_pipeline_only"
    assert summary["passed"] == summary["turns"] == 26
    assert summary["trace_complete"] == 26


def test_result_comparison_handles_numbers_nulls_and_order():
    assert results_equal([[85.5, None]], [[85.50000001, None]])
    assert not results_equal([[None]], [[0]])
    assert not results_equal([[1], [2]], [[2], [1]])
    assert results_equal([[1], [2]], [[2], [1]], ordered=False)


def test_user_authored_questions_and_stale_data_scenarios(tmp_path):
    root = Path(__file__).resolve().parents[1]
    cases = json.loads((root / "evals/sql/user_questions_v1.json").read_text(encoding="utf-8"))["cases"]
    data = UserDataService(root / "data/external/users.json", root / "data/external/records.csv", tmp_path / "data.sqlite3")
    summary = evaluate_cases(cases, data, mode="reference", output_dir=tmp_path / "results")
    assert summary["passed"] == summary["turns"] == 9
    assert summary["trace_complete"] == 9
    assert summary["model_calls"] == 8  # The unsupported prediction uses a policy evidence query.


def test_user_eval_does_not_pass_with_wrong_period_despite_empty_results(tmp_path):
    root = Path(__file__).resolve().parents[1]
    cases = json.loads((root / "evals/sql/user_questions_v1.json").read_text(encoding="utf-8"))["cases"]
    case = next(c for c in cases if c["id"] == "user-brush-current-missing")
    # Empty results alone cannot distinguish the requested year from another empty year.
    case["turns"][0]["reference_plan"].update(start_month="2027-12", end_month="2027-12")
    case["turns"][0]["reference_plan"]["params"].update(start_month="2027-12", end_month="2027-12")
    data = UserDataService(root / "data/external/users.json", root / "data/external/records.csv", tmp_path / "data.sqlite3")
    summary = evaluate_cases([case], data, mode="reference", output_dir=tmp_path / "results")
    assert summary["passed"] == 0
