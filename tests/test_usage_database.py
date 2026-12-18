import csv
import json
import sqlite3
from concurrent.futures import ThreadPoolExecutor

import pytest

from services.usage_database import extract_metrics, import_usage_database
from services.user_data_service import UserDataService


@pytest.fixture
def usage_data(tmp_path):
    profiles = tmp_path / "users.json"
    profiles.write_text(json.dumps({"1001": {"city": "Beijing"}, "1002": {"city": "Shanghai"}}), encoding="utf-8")
    records = tmp_path / "records.csv"
    with records.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["用户ID", "时间", "清洁效率", "耗材"])
        writer.writeheader()
        writer.writerows([
            {"用户ID": "1001", "时间": "2025-01", "清洁效率": "覆盖率:85% 日均清扫:45㎡", "耗材": "主刷寿命:剩余60天 HEPA滤网:剩余40%"},
            {"用户ID": "1001", "时间": "2025-02", "清洁效率": "覆盖率:86%", "耗材": "滤网急需更换"},
            {"用户ID": "1001", "时间": "2025-03", "清洁效率": "暂无覆盖率", "耗材": "主刷寿命:剩余0天"},
            {"用户ID": "1002", "时间": "2025-01", "清洁效率": "覆盖率:99%", "耗材": ""},
        ])
    return UserDataService(profiles, records, tmp_path / "database.sqlite3")


def test_import_is_idempotent_and_preserves_original(usage_data):
    first = import_usage_database(usage_data.profiles_path, usage_data.records_path, usage_data.database_path)
    second = import_usage_database(usage_data.profiles_path, usage_data.records_path, usage_data.database_path)
    assert first == second
    assert first["records"] == 4
    assert first["metric_counts"]["coverage_pct"] == 3
    record = usage_data.get_usage_record("1001", "2025-02")
    assert record["耗材"] == "滤网急需更换"
    rows, _ = usage_data.monthly_rows("1001")
    assert len(rows) == 3
    assert rows[1]["hepa_remaining_pct"] is None
    assert rows[2]["coverage_pct"] is None
    assert rows[2]["main_brush_remaining_days"] == 0


@pytest.mark.parametrize("bad", ["覆盖率:101%", "覆盖率:-1%", "主刷寿命:剩余-2天"])
def test_invalid_metric_is_rejected(bad):
    with pytest.raises(ValueError, match="Out-of-range"):
        extract_metrics({"清洁效率": bad})


def test_bad_import_does_not_replace_valid_database(usage_data):
    usage_data.ensure_database()
    before = usage_data.database_path.read_bytes()
    with usage_data.records_path.open("a", encoding="utf-8") as f:
        f.write('"1001","2025-01","覆盖率:50%",""\n')
    with pytest.raises(ValueError, match="Duplicate"):
        import_usage_database(usage_data.profiles_path, usage_data.records_path, usage_data.database_path)
    assert usage_data.database_path.read_bytes() == before


def test_source_change_invalidates_database(usage_data):
    assert "85%" in usage_data.get_usage_record("1001", "2025-01")["清洁效率"]
    text = usage_data.records_path.read_text(encoding="utf-8").replace("85%", "84%")
    usage_data.records_path.write_text(text, encoding="utf-8")
    assert usage_data.monthly_rows("1001")[0][0]["coverage_pct"] == 84


def test_concurrent_readers_keep_user_scope(usage_data):
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(lambda u: usage_data.monthly_rows(u)[0], ["1001", "1002"] * 5))
    assert all(len(rows) == (3 if index % 2 == 0 else 1) for index, rows in enumerate(results))


def test_persistent_database_has_unique_user_month(usage_data):
    with sqlite3.connect(usage_data.ensure_database()) as c:
        with pytest.raises(sqlite3.IntegrityError):
            c.execute("INSERT INTO usage_monthly SELECT * FROM usage_monthly LIMIT 1")
