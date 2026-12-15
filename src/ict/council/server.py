"""Local web server for the model council. Binds to 127.0.0.1 only; the OpenRouter key stays server-side."""

from __future__ import annotations

import asyncio
import json
import threading
import time
import urllib.request
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from ict.council.engine import BudgetError, Council

STATIC = Path(__file__).parent / "static"

DEFAULT_PANEL = [
    "openai/gpt-6.3-astra",
    "anthropic/claude-fable-5.2",
    "google/gemini-4-carbon",
    "x-ai/grok-4.7",
    "deepseek/deepseek-v4-pro-0813",
    "qwen/qwen4-max",
]
DEFAULT_MODERATOR = "anthropic/claude-fable-5.2"


class _ModelCache:
    def __init__(self, ttl: float = 3600):
        self.ttl, self._t, self._data, self._lock = ttl, 0.0, [], threading.Lock()

    def get(self) -> list[dict]:
        with self._lock:
            if time.time() - self._t > self.ttl or not self._data:
                try:
                    with urllib.request.urlopen("https://openrouter.ai/api/v1/models", timeout=20) as r:
                        raw = json.load(r)["data"]
                    self._data = sorted(
                        ({"id": m["id"], "name": m.get("name", m["id"]), "created": m.get("created", 0),
                          "context": m.get("context_length"),
                          "in": float(m.get("pricing", {}).get("prompt") or 0),
                          "out": float(m.get("pricing", {}).get("completion") or 0),
                          "max_out": (m.get("top_provider") or {}).get("max_completion_tokens")} for m in raw),
                        key=lambda m: -m["created"])
                    self._t = time.time()
                except Exception:
                    pass  # keep stale data; estimates fall back to 0
            return self._data

    def pricing(self) -> dict[str, tuple[float, float]]:
        return {m["id"]: (m["in"], m["out"]) for m in self.get()}

    def limits(self) -> dict[str, int]:
        return {m["id"]: m["max_out"] for m in self.get() if m.get("max_out")}

    def names(self) -> dict[str, str]:
        # "OpenAI: GPT-6.3 Astra" -> "GPT-6.3 Astra"
        return {m["id"]: m["name"].split(": ", 1)[-1] for m in self.get()}


class CreateReq(BaseModel):
    title: str
    brief: str
    panel: list[str]
    moderator: str
    budget_usd: float = Field(gt=0)
    effort: str = "high"
    max_tokens: int = 64000
    chat_effort: str = "medium"
    chat_max_tokens: int = 16000
    seed_dir: str | None = None


class SendReq(BaseModel):
    kind: str
    message: str | None = None
    targets: list[str] | None = None
    force: bool = False


class RunReq(BaseModel):
    force: bool = False


class PatchReq(BaseModel):
    budget_usd: float | None = Field(default=None, gt=0)
    chat_effort: str | None = None
    effort: str | None = None


def create_app(data_dir: str | Path, default_brief_path: str | Path | None = None,
               default_seed_dir: str | Path | None = None, council: Council | None = None) -> FastAPI:
    models = _ModelCache()
    c = council or Council(data_dir, pricing=models.pricing, limits=models.limits)
    app = FastAPI(title="ICT model council")
    app.mount("/static", StaticFiles(directory=STATIC), name="static")

    def get(did: str):
        if did not in c.debates:
            raise HTTPException(404, "No such debate")
        return c.debates[did]

    def view(d) -> dict:
        seq = c.event_count(d.id)  # read first: streamed deltas carry offsets, so overlap is harmless
        names = models.names()
        members = list(dict.fromkeys(d.panel + [d.moderator]))
        return {**d.to_dict(), "busy": c.is_busy(d.id), "convergence": c.convergence(d), "event_seq": seq,
                "names": {m: names.get(m, m.split("/")[-1]) for m in members}}

    def budget_response(e: BudgetError):
        return JSONResponse(status_code=402, content={"detail": str(e), "quote": e.quote})

    @app.get("/")
    def index():
        return FileResponse(STATIC / "index.html")

    @app.get("/api/defaults")
    def defaults():
        brief = Path(default_brief_path).read_text() if default_brief_path and Path(default_brief_path).exists() else ""
        return {"brief": brief, "panel": DEFAULT_PANEL, "moderator": DEFAULT_MODERATOR,
                "seed_dir": str(default_seed_dir) if default_seed_dir else None}

    @app.get("/api/models")
    def list_models():
        return models.get()

    @app.get("/api/debates")
    def list_debates():
        return [{"id": d.id, "title": d.title, "created": d.created, "spent": d.spent, "rounds": len(d.rounds),
                 "busy": c.is_busy(d.id)} for d in sorted(c.debates.values(), key=lambda d: -d.created)]

    @app.post("/api/debates")
    def create(req: CreateReq):
        if req.seed_dir and not Path(req.seed_dir).is_dir():
            raise HTTPException(400, f"Seed folder not found: {req.seed_dir}")
        try:
            d = c.create(req.title, req.brief, req.panel, req.moderator, req.budget_usd, req.effort,
                         req.max_tokens, req.seed_dir, req.chat_effort, req.chat_max_tokens)
        except ValueError as e:
            raise HTTPException(400, str(e))
        return view(d)

    @app.get("/api/debates/{did}")
    def show(did: str):
        return view(get(did))

    @app.patch("/api/debates/{did}")
    def patch(did: str, req: PatchReq):
        d = get(did)
        if req.budget_usd is not None:
            d.budget_usd = req.budget_usd
        if req.chat_effort:
            d.chat_effort = req.chat_effort
        if req.effort:
            d.effort = req.effort
        c.save(d)
        return view(d)

    @app.post("/api/debates/{did}/estimate")
    def estimate(did: str, req: SendReq):
        get(did)
        try:
            return c.estimate_new(did, req.kind, req.message, req.targets)
        except ValueError as e:
            raise HTTPException(400, str(e))

    @app.post("/api/debates/{did}/send")
    def send(did: str, req: SendReq):
        get(did)
        try:
            return c.send(did, req.kind, req.message, req.targets, force=req.force)
        except BudgetError as e:
            return budget_response(e)
        except (ValueError, RuntimeError) as e:
            raise HTTPException(400, str(e))

    @app.get("/api/debates/{did}/quote")
    def quote(did: str):
        get(did)
        return c.quote(did)

    @app.post("/api/debates/{did}/run")
    def run(did: str, req: RunReq):
        get(did)
        try:
            c.run_pending(did, force=req.force)
        except BudgetError as e:
            return budget_response(e)
        except (ValueError, RuntimeError) as e:
            raise HTTPException(400, str(e))
        return {"ok": True}

    @app.post("/api/debates/{did}/skip")
    def skip(did: str):
        get(did)
        try:
            c.skip_pending(did)
        except RuntimeError as e:
            raise HTTPException(400, str(e))
        return {"ok": True}

    @app.post("/api/debates/{did}/stop")
    def stop(did: str):
        get(did)
        c.stop(did)
        return {"ok": True}

    @app.delete("/api/debates/{did}/rounds/{index}")
    def delete_round(did: str, index: int):
        get(did)
        try:
            c.delete_round(did, index)
        except (ValueError, RuntimeError) as e:
            raise HTTPException(400, str(e))
        return {"ok": True}

    @app.get("/api/debates/{did}/contributions/{cid}/prompt")
    def prompt(did: str, cid: str):
        get(did)
        try:
            return c.prompt_for(did, cid)
        except KeyError:
            raise HTTPException(404, "No such reply")

    @app.get("/api/debates/{did}/export", response_class=PlainTextResponse)
    def export(did: str):
        get(did)
        return c.export_markdown(did)

    @app.get("/api/debates/{did}/events")
    async def events(did: str, since: int = 0):
        get(did)

        async def gen():
            seq, last = since, time.time()
            while True:
                evs = c.events_since(did, seq)
                for ev in evs:
                    yield f"data: {json.dumps(ev)}\n\n"
                seq += len(evs)
                if time.time() - last > 15:
                    yield ": keep-alive\n\n"
                    last = time.time()
                await asyncio.sleep(0.15)

        return StreamingResponse(gen(), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

    app.state.council = c
    return app
