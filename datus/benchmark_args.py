# Copyright 2025-present DatusAI, Inc.
# Licensed under the Apache License, Version 2.0.
# See http://www.apache.org/licenses/LICENSE-2.0 for details.

"""Shared command-line arguments for multi-round benchmarks."""

import argparse


def setup_base_parser_args(parser: argparse.ArgumentParser):
    parser.add_argument("--datasource", required=True, help="Datasource to benchmark, e.g. bird_sqlite.")
    parser.add_argument("--benchmark", required=True, help="Benchmark name, e.g. bird_dev.")
    parser.add_argument("--workflow", default="fixed", help="Workflow plan to execute (default: fixed)")
    parser.add_argument(
        "--max_steps", "--max-steps", type=int, default=30, help="Maximum steps per workflow execution (default: 30)"
    )
    parser.add_argument(
        "--round",
        "--max_round",
        "--max-round",
        type=int,
        default=4,
        help="Number of benchmark iterations to run (default: 4)",
    )
    parser.add_argument(
        "--group_name",
        "--group-name",
        type=str,
        help="The name of the integration test group. If it is empty, the name of the workflow will be used.",
    )
    parser.add_argument(
        "--task_ids",
        "--task-ids",
        nargs="*",
        default=None,
        help="Explicit task ids to benchmark and evaluate (space/comma separated)",
    )
    parser.add_argument(
        "--workers",
        "--max_workers",
        "--max-workers",
        type=int,
        default=1,
        help="Number of parallel workers for task execution (default: 1)",
    )
    parser.add_argument(
        "--summary_report_file",
        "--summary-report-file",
        type=str,
        default=None,
        help="Path to summary report file. Reports will be appended to this file for each round.",
    )
    parser.add_argument(
        "--delete_history",
        "--delete-history",
        action="store_true",
        help="Delete existing round output directory before each round starts",
    )
    parser.add_argument(
        "--plan-mode",
        "--plan_mode",
        dest="plan_mode",
        action="store_true",
        help="Enable plan mode for benchmark execution (generates plan then auto-executes without confirmation)",
    )
