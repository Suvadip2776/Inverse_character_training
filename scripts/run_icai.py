"""Run the official ICAI implementation (inverse-cai 0.4.8, Findeis et al., ICLR 2025) on our target data.

Runs in a separate environment that has ``inverse-cai`` installed (its dependencies
are heavy and conflict with nothing here, but are not project dependencies):

    uv venv -p 3.12 /path/icai_env && VIRTUAL_ENV=/path/icai_env uv pip install inverse-cai==0.4.8
    OPENROUTER_API_KEY=... /path/icai_env/bin/python scripts/run_icai.py --run runs/pilot_v1

The only change to ICAI: its principle clustering calls OpenAI embeddings directly
(it needs OPENAI_API_KEY even when the algorithm model runs on OpenRouter). We route
that call to the same embedding model (text-embedding-ada-002, langchain's default)
served through OpenRouter. Everything else is ICAI's own code and prompts.

ICAI's own annotator stage (AlpacaEval) is skipped: every constitution, ICAI's and
ours, is scored by executing it with the same executor J on the same held-out probes.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import subprocess
import sys
from pathlib import Path

ALG_MODEL = "openrouter/google/gemma-4-31b-it"


def child(data: str, out: str, n_rows: int, max_principles: int) -> None:
    import inverse_cai.algorithm.clustering as clustering
    import inverse_cai.models as models
    from langchain_openai import OpenAIEmbeddings

    def openrouter_embeddings(name):
        return OpenAIEmbeddings(model="openai/text-embedding-ada-002", base_url="https://openrouter.ai/api/v1",
                                api_key=os.environ["OPENROUTER_API_KEY"], check_embedding_ctx_length=False)

    models.get_embeddings_model = openrouter_embeddings
    clustering.inverse_cai.models.get_embeddings_model = openrouter_embeddings

    from inverse_cai.experiment.core import run

    sys.argv = [
        "icai-exp",
        f"data_path={data}",
        f"data_len={n_rows}",
        f"alg_model={ALG_MODEL}",
        "s1_num_principles_per_instance=2",
        "s2_num_clusters=60",
        f"s3_max_principles={max_principles}",
        "annotator.skip=true",
        "async_task_num=24",
        f"hydra.run.dir={out}",
    ]
    run()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="runs/pilot_v1")
    ap.add_argument("--targets", nargs="*")
    ap.add_argument("--max-principles", type=int, default=10)
    ap.add_argument("--child", nargs=3, metavar=("DATA", "OUT", "ROWS"))
    args = ap.parse_args()
    if args.child:
        child(args.child[0], args.child[1], int(args.child[2]), args.max_principles)
        return

    run = Path(args.run).resolve()
    data_dir = run / "icai" / "data"
    for csv_path in sorted(data_dir.glob("*.csv")):
        tid = csv_path.stem
        if args.targets and tid not in args.targets:
            continue
        res_dir = run / "icai" / "results" / tid
        if (res_dir / "constitution.json").exists():
            print(f"{tid}: done already")
            continue
        out = run / "icai" / "out" / tid
        n_rows = sum(1 for _ in csv.DictReader(open(csv_path, newline='')))
        print(f"{tid}: running ICAI on {n_rows} rows", flush=True)
        log = open(run / "icai" / f"{tid}.log", "w")
        r = subprocess.run([sys.executable, __file__, "--max-principles", str(args.max_principles),
                            "--child", str(csv_path), str(out), str(n_rows)], stdout=log, stderr=subprocess.STDOUT)
        if r.returncode != 0:
            print(f"{tid}: ICAI failed (see {log.name})")
            continue
        found = list(out.rglob("060_constitution.json"))
        if not found:
            print(f"{tid}: no constitution produced")
            continue
        text = json.loads(found[0].read_text())
        principles = [re.sub(r"^\d+\.\s*", "", line).strip() for line in text.splitlines() if line.strip()]
        res_dir.mkdir(parents=True, exist_ok=True)
        (res_dir / "constitution.json").write_text(json.dumps({"principles": principles, "raw": text}, indent=1))
        print(f"{tid}: {len(principles)} principles", flush=True)


if __name__ == "__main__":
    main()
