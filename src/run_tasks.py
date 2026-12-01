"""Run JEV task files with bounded concurrency and resumable output.

Usage:
    python src/run_tasks.py --tasks tasks/swissmetro_val_pilot_bundle.jsonl \
        --out runs/pilot_sm --concurrency 4
    python src/run_tasks.py --tasks ... --dry-run

The output is append-only JSONL.  Successful request ids are skipped on rerun;
failed requests are retried.  No key is needed for ``--dry-run``.
"""

from __future__ import annotations

import argparse
import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean
from typing import Any

import numpy as np

from jev_client import DEFAULT_BASE_URL, DEFAULT_MODEL, JevClient, JevError


def load_dotenv(path: Path = Path(".env")) -> None:
    """Minimal .env loader so users do not have to export keys manually."""
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and value and key not in os.environ:
            os.environ[key] = value


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, 1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise SystemExit(f"{path}:{line_no}: invalid JSON: {exc}") from exc
    return rows


def load_done(path: Path) -> set[str]:
    if not path.exists():
        return set()
    done: set[str] = set()
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if row.get("status") == "ok" and row.get("request_id"):
                done.add(row["request_id"])
    return done


def validate_task(task: dict[str, Any]) -> None:
    for key in ("request_id", "payload", "meta"):
        if key not in task:
            raise SystemExit(f"Task missing {key!r}: {str(task)[:200]}")
    payload = task["payload"]
    for key in ("model", "state", "questions"):
        if key not in payload:
            raise SystemExit(f"Payload missing {key!r} in {task['request_id']}")
    if not payload["questions"]:
        raise SystemExit(f"No questions in {task['request_id']}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--model", default=None)
    parser.add_argument("--base-url", default=DEFAULT_BASE_URL)
    parser.add_argument("--api-key-env", default=None,
                        help="explicit environment variable holding the API key "
                             "(default: chosen from --base-url)")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    task_path = Path(args.tasks)
    tasks = read_jsonl(task_path)
    if args.limit:
        tasks = tasks[: args.limit]
    for task in tasks:
        validate_task(task)

    n_questions = sum(len(t["payload"]["questions"]) for t in tasks)
    print(
        f"Loaded {len(tasks)} requests / {n_questions} questions from {task_path}"
    )

    if args.dry_run:
        sizes = [len(json.dumps(t["payload"], ensure_ascii=False)) for t in tasks]
        est_tokens = sum(s for s in sizes) / 4
        print(
            "Dry run OK. "
            f"payload chars mean={mean(sizes):.0f} max={max(sizes)}; "
            f"estimated input tokens={est_tokens:.0f}; "
            f"estimated cost=${est_tokens / 1_000_000 * 0.042:.4f}"
        )
        print("Sample request ids:")
        for task in tasks[:3]:
            print(" ", task["request_id"], list(task["payload"]["questions"]))
        return

    load_dotenv()
    # Key selection follows the endpoint: the OpenRouter Decisions endpoint needs
    # the OpenRouter key, and a TypeSafe key sent there is rejected with 401.
    if args.api_key_env:
        api_key = os.environ.get(args.api_key_env)
    elif "openrouter" in (args.base_url or "").lower():
        api_key = os.environ.get("OPENROUTER_API_KEY")
    else:
        api_key = (
            os.environ.get("TYPESAFE_API_KEY")
            or os.environ.get("JEV_API_KEY")
        )
    if not api_key:
        raise SystemExit(
            "No API key for this endpoint. Set TYPESAFE_API_KEY (TypeSafe) or "
            "OPENROUTER_API_KEY (OpenRouter decisions), or use --dry-run."
        )

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    responses_path = out_dir / "responses.jsonl"
    done = load_done(responses_path)
    todo = [t for t in tasks if t["request_id"] not in done]
    print(f"Already done: {len(done)}; to run: {len(todo)}")

    write_lock = threading.Lock()
    local = threading.local()

    def get_client() -> JevClient:
        client = getattr(local, "client", None)
        if client is None:
            client = JevClient(
                api_key=api_key,
                base_url=args.base_url,
                model=args.model or DEFAULT_MODEL,
            )
            local.client = client
        return client

    def run_one(task: dict[str, Any]) -> dict[str, Any]:
        payload = task["payload"]
        if args.model:
            payload = {**payload, "model": args.model}
        started = time.time()
        try:
            response = get_client().ask(payload)
            return {
                "request_id": task["request_id"],
                "status": "ok",
                "answers": response.answers,
                "usage": response.usage,
                "model": response.model,
                "raw": response.raw,
                "elapsed_ms": response.elapsed_ms,
                "client_elapsed_ms": int((time.time() - started) * 1000),
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "meta": task["meta"],
            }
        except JevError as exc:
            return {
                "request_id": task["request_id"],
                "status": "error",
                "error_type": type(exc).__name__,
                "error": str(exc)[:2000],
                "client_elapsed_ms": int((time.time() - started) * 1000),
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "meta": task["meta"],
            }

    if not todo:
        print("Nothing to do.")
    else:
        completed = 0
        with responses_path.open("a", encoding="utf-8") as fh:
            with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
                futures = {pool.submit(run_one, t): t for t in todo}
                for future in as_completed(futures):
                    result = future.result()
                    with write_lock:
                        fh.write(json.dumps(result, ensure_ascii=False) + "\n")
                        fh.flush()
                    completed += 1
                    if completed % 25 == 0 or completed == len(todo):
                        print(f"  {completed}/{len(todo)} done")

    summarise(responses_path, out_dir / "summary.json")


def summarise(responses_path: Path, summary_path: Path) -> None:
    raw_rows = read_jsonl(responses_path)
    # Keep the latest row per request id: a rerun may append a success after
    # an earlier validation error, and the summary should reflect that.
    latest: dict[str, dict[str, Any]] = {}
    for row in raw_rows:
        if row.get("request_id"):
            latest[row["request_id"]] = row
    rows = list(latest.values())
    ok = [r for r in rows if r.get("status") == "ok"]
    errors = [r for r in rows if r.get("status") != "ok"]

    def usage_number(key: str) -> float:
        vals = []
        for r in ok:
            value = (r.get("usage") or {}).get(key)
            if isinstance(value, (int, float)):
                vals.append(float(value))
        return float(sum(vals))

    latencies = [r["elapsed_ms"] for r in ok if isinstance(r.get("elapsed_ms"), int)]

    def pct(values: list[int], q: float) -> float | None:
        return float(np.percentile(values, q)) if values else None

    input_tokens = int(usage_number("input_tokens"))
    api_cost = usage_number("cost")
    # TypeSafe's official response reports usage but not a dollar cost.
    # Its published price is $0.042 per million input tokens; output is free.
    estimated_cost = round(input_tokens / 1_000_000 * 0.042, 6)
    summary = {
        "responses": len(rows),
        "ok": len(ok),
        "errors": len(errors),
        "success_rate": round(len(ok) / len(rows), 4) if rows else None,
        "input_tokens": input_tokens,
        "output_tokens": int(usage_number("output_tokens")),
        "api_cost_usd": round(api_cost, 6),
        "estimated_cost_usd": estimated_cost,
        "cost_note": "api_cost_usd is provider-reported; estimated_cost_usd uses $0.042/M input tokens",
        "latency_ms_p50": pct(latencies, 50),
        "latency_ms_p95": pct(latencies, 95),
        "latency_ms_mean": round(float(np.mean(latencies)), 1) if latencies else None,
        "error_types": {
            k: sum(1 for r in errors if r.get("error_type") == k)
            for k in sorted({r.get("error_type") for r in errors})
        },
    }
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
