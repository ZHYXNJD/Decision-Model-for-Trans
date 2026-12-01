"""Run an LLM on Swissmetro Predict tasks (bundle of choice questions)."""

from __future__ import annotations

import argparse
import json
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent / "control"))
from llm_client import OpenRouterClient, resolve_reasoning


def read_jsonl(path: Path):
    return [json.loads(l) for l in path.open() if l.strip()]


def extract_json(text: str) -> dict:
    text = text.strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    m = re.search(r"\{.*\}", text, re.DOTALL)
    if m:
        return json.loads(m.group(0))
    raise ValueError(f"no JSON in response: {text[:200]!r}")


def build_prompt(task: dict) -> list[dict[str, str]]:
    state = task["payload"]["state"]
    questions = task["payload"]["questions"]
    blocks = []
    for qid, q in questions.items():
        blocks.append(
            f"Question id: {qid}\nInstructions: {q['instructions']}\n"
            f"Options: {json.dumps(q['criteria'], ensure_ascii=False)}"
        )
    user = (
        "State:\n" + json.dumps(state, ensure_ascii=False)
        + "\n\nQuestions:\n" + "\n\n".join(blocks)
        + "\n\nReturn only a JSON object mapping each question id to the chosen "
        "alternative name. Example: {\"qid\":\"TRAIN\"}. Do not explain."
    )
    return [
        {
            "role": "system",
            "content": (
                "You are answering a stated-preference survey. Return only a JSON "
                "object mapping every question id to one alternative name. No explanation."
            ),
        },
        {"role": "user", "content": user},
    ]


def parse_answers(text: str, task: dict) -> dict[str, str]:
    obj = extract_json(text)
    out = {}
    for qid, q in task["payload"]["questions"].items():
        choice = obj.get(qid)
        if choice not in q["criteria"]:
            raise ValueError(f"{qid}: invalid choice {choice!r}")
        out[qid] = choice
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--reasoning", default="off", choices=["off", "minimal", "low", "medium", "high", "auto"])
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()

    tasks = read_jsonl(Path(args.tasks))
    if args.limit:
        tasks = tasks[: args.limit]
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "responses.jsonl"
    done = set()
    if path.exists():
        for row in read_jsonl(path):
            if row.get("status") == "ok":
                done.add(row["request_id"])
    todo = [t for t in tasks if t["request_id"] not in done]
    print(f"Loaded {len(tasks)} tasks; done {len(done)}; todo {len(todo)}")

    reasoning = resolve_reasoning(args.reasoning, args.model)
    client = OpenRouterClient(model=args.model, timeout=120, reasoning=reasoning)
    lock = threading.Lock()

    def run_one(task):
        started = time.time()
        prompt = build_prompt(task)
        last_error = None
        for attempt in range(2):
            try:
                r = client.chat(prompt, max_tokens=1024)
                answers = parse_answers(r["text"], task)
                return {
                    "request_id": task["request_id"],
                    "status": "ok",
                    "task": task,
                    "answers": answers,
                    "usage": {"input_tokens": r["input_tokens"], "output_tokens": r["output_tokens"], "cost_usd": r["cost_usd"]},
                    "elapsed_ms": r["elapsed_ms"],
                    "raw_response": r["text"][:1000],
                }
            except Exception as exc:
                last_error = exc
                prompt = prompt + [{"role": "user", "content": f"Invalid answer: {exc}. Return only the JSON object."}]
        return {"request_id": task["request_id"], "status": "error", "error": repr(last_error), "task": task}

    with path.open("a") as fh, ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        futures = {pool.submit(run_one, t): t for t in todo}
        for i, fut in enumerate(as_completed(futures), 1):
            rec = fut.result()
            with lock:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                fh.flush()
            if i % 50 == 0 or i == len(todo):
                print(f"{i}/{len(todo)}")

    rows = read_jsonl(path)
    ok = [r for r in rows if r.get("status") == "ok"]
    print(json.dumps({
        "responses": len(rows),
        "ok": len(ok),
        "errors": len(rows) - len(ok),
        "cost_usd": round(sum(r.get("usage", {}).get("cost_usd", 0) for r in ok), 6),
        "p50_ms": round(sorted(r.get("elapsed_ms", 0) for r in ok)[len(ok)//2], 0) if ok else None,
    }, indent=2))


if __name__ == "__main__":
    main()
