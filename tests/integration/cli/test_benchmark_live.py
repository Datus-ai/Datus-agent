"""Run the benchmark CLI and evaluate the resulting SQL against a gold query."""

import json
import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest
import yaml


@pytest.mark.nightly
@pytest.mark.timeout(600)
def test_benchmark_and_eval_score_generated_sql(tmp_path):
    source = Path(__file__).resolve().parents[2] / "conf/agent.yml"
    config = yaml.safe_load(source.read_text())
    agent = config["agent"]
    agent.update(home=str(tmp_path), project_root=str(tmp_path), project_name="nightly_benchmark")
    db = tmp_path / "orders.sqlite"
    with sqlite3.connect(db) as connection:
        connection.executescript("CREATE TABLE orders(amount INTEGER); INSERT INTO orders VALUES (13),(71),(52);")
    agent["services"]["datasources"] = {"orders": {"type": "sqlite", "uri": str(db), "default": True}}
    questions = tmp_path / "questions.csv"
    questions.write_text(
        "id,question,gold_sql\n1,What is the total amount across all orders?,SELECT SUM(amount) FROM orders\n"
    )
    agent["benchmark"] = {
        "orders": {
            "benchmark_path": str(tmp_path),
            "question_file": questions.name,
            "question_key": "question",
            "question_id_key": "id",
            "gold_sql_path": questions.name,
            "gold_sql_key": "gold_sql",
        }
    }
    config_path = tmp_path / "agent.yml"
    config_path.write_text(yaml.safe_dump(config))
    flags = ["--config", str(config_path), "--datasource", "orders", "--benchmark", "orders"]
    report = tmp_path / "evaluation.json"
    for command in (
        ["benchmark", *flags, "--workflow", "gen_sql_agentic", "--benchmark_task_ids", "1"],
        ["eval", *flags, "--task_ids", "1", "--output_file", str(report)],
    ):
        subprocess.run([sys.executable, "-m", "datus.main", *command], cwd=tmp_path, timeout=270, check=True)
    evidence = json.loads(report.read_text())
    assert evidence["status"] == "success"
    assert evidence["task_ids"]["matched_task_ids"] == "1"
