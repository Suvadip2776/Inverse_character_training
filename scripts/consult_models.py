"""Send one briefing prompt to several models through OpenRouter, in parallel, and save each answer.

Usage:
    export OPENROUTER_API_KEY=...
    uv run python scripts/consult_models.py notes/consultations/<dir>/prompt.md \
        --models openai/gpt-6.3-astra anthropic/claude-fable-5.2 ...

Each answer is streamed and written to <dir>/<model-slug>.md as soon as that
model finishes, so one slow or hung model never holds back the others.
Models whose answer file already exists are skipped (use --force to redo).
A stream that sends nothing for --idle-timeout seconds is abandoned.
Run metadata (tokens, cost, errors) is merged into <dir>/_meta.json.
"""

from __future__ import annotations

import argparse
import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import openai

_lock = threading.Lock()


def slug(model: str) -> str:
    return model.replace("/", "__")


def consult(client: openai.OpenAI, model: str, prompt: str, max_tokens: int, effort: str, max_seconds: float) -> dict:
    t0 = time.time()
    parts: list[str] = []
    usage = None
    finish = None
    served_by = None
    try:
        stream = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=max_tokens,
            stream=True,
            extra_body={"reasoning": {"effort": effort}, "usage": {"include": True}},
        )
        for chunk in stream:
            served_by = served_by or (chunk.model_extra or {}).get("provider")
            if chunk.choices:
                delta = chunk.choices[0].delta
                if delta and delta.content:
                    parts.append(delta.content)
                if chunk.choices[0].finish_reason:
                    finish = chunk.choices[0].finish_reason
            if chunk.usage:
                usage = chunk.usage.model_dump()
            if time.time() - t0 > max_seconds:
                stream.close()
                return {"model": model, "error": f"exceeded {max_seconds:.0f} s", "content": "".join(parts),
                        "seconds": round(time.time() - t0, 1)}
    except openai.APIStatusError as e:
        return {"model": model, "error": f"{e.status_code}: {e.message}", "seconds": round(time.time() - t0, 1)}
    except (openai.APIConnectionError, openai.APITimeoutError) as e:
        return {"model": model, "error": f"connection/timeout: {e}", "content": "".join(parts),
                "seconds": round(time.time() - t0, 1)}
    return {"model": model, "served_by": served_by, "finish_reason": finish, "content": "".join(parts),
            "usage": usage, "seconds": round(time.time() - t0, 1)}


def save(out_dir: Path, r: dict) -> None:
    with _lock:
        if r.get("content") and not r.get("error"):
            header = (f"# {r['model']}\n\nServed by: {r.get('served_by')}; finish: {r.get('finish_reason')}; "
                      f"{r['seconds']} s\n\n---\n\n")
            (out_dir / f"{slug(r['model'])}.md").write_text(header + r["content"])
        elif r.get("content"):  # partial answer: keep it, clearly marked
            (out_dir / f"{slug(r['model'])}.partial.md").write_text(r["content"])
        meta_path = out_dir / "_meta.json"
        meta = json.loads(meta_path.read_text()) if meta_path.exists() else []
        meta = [m for m in meta if m.get("model") != r["model"]]
        meta.append({k: v for k, v in r.items() if k != "content"})
        meta_path.write_text(json.dumps(meta, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("prompt", type=Path)
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--max-tokens", type=int, default=32000)
    ap.add_argument("--effort", default="high")
    ap.add_argument("--idle-timeout", type=float, default=300, help="seconds without any streamed data")
    ap.add_argument("--max-seconds", type=float, default=1800, help="hard cap per model")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    prompt = args.prompt.read_text()
    out_dir = args.prompt.parent
    models = [m for m in args.models if args.force or not (out_dir / f"{slug(m)}.md").exists()]
    skipped = sorted(set(args.models) - set(models))
    if skipped:
        print("Already answered, skipping:", ", ".join(skipped))
    if not models:
        return
    client = openai.OpenAI(
        base_url="https://openrouter.ai/api/v1",
        api_key=os.environ["OPENROUTER_API_KEY"],
        timeout=openai.Timeout(args.idle_timeout, connect=30.0),
        max_retries=1,
    )
    with ThreadPoolExecutor(max_workers=len(models)) as pool:
        futs = {pool.submit(consult, client, m, prompt, args.max_tokens, args.effort, args.max_seconds): m
                for m in models}
        for fut in as_completed(futs):
            r = fut.result()
            save(out_dir, r)
            u = r.get("usage") or {}
            print(f"{r['model']:40s} {r.get('error') or 'ok'}  {r['seconds']}s "
                  f"out={u.get('completion_tokens')} cost=${u.get('cost')}", flush=True)


if __name__ == "__main__":
    main()
