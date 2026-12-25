#!/usr/bin/env python3
"""Run the AgentRisk dev pipeline from scratch using the local `omp` CLI as the LLM backend.

Reuses the production runners (llm_agentrisk.py / llm_agentrisk_fs.py / llm_agentrisk_drv.py /
assemble.py) with their LLM call sites monkeypatched to `omp -p`, so prompts, checkpoints,
resume behavior and output filenames are identical to the MiniMax-API pipeline.

Deviations vs the historical API runs (recorded for honesty):
- multi-turn few-shot is flattened into one transcript ("EXAMPLE USER/ASSISTANT" blocks);
- thinking level: effort=high -> `--thinking high`, everything else -> `--thinking low`
  (the API runs used the platform default effort, which is not exactly reproducible here);
- model id: minimax-code-cn/DeepSeek-Flash via this machine's omp subscription.

Usage:
  python run_dev_via_omp.py --steps all [--limit 0] [--concurrency 4]
Steps: zs (v2) -> fs (fs9) -> fshi (fs9 effort=high) -> stage1 -> drv -> final
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

MODEL = "minimax-code-cn/DeepSeek-Flash"
FAKE_ENV = {"ONSO_FORECAST_MODEL": MODEL, "ONSO_LLM_BASE_URL": "omp://local", "ONSO_LLM_API_KEY": "omp"}


def flatten_messages(messages: list[dict]) -> str:
    """Flatten an OpenAI-style message list into one transcript for `omp -p`."""
    msgs = list(messages)
    parts: list[str] = []
    if msgs and msgs[0].get("role") == "system":
        parts.append("SYSTEM INSTRUCTIONS:\n" + msgs[0]["content"])
        msgs = msgs[1:]
    for m in msgs[:-1]:
        role = "EXAMPLE USER" if m.get("role") == "user" else "EXAMPLE ASSISTANT"
        parts.append(f"{role}:\n{m['content']}")
    if msgs:
        parts.append("USER:\n" + msgs[-1]["content"])
    return "\n\n".join(parts) + "\n\nASSISTANT (return only the JSON object):"


def omp_llm(messages, effort=None, timeout=300):
    text = flatten_messages(messages)
    fd, path = tempfile.mkstemp(suffix=".txt", text=True)
    out_path = path + ".out"
    err_path = path + ".err"
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
        cmd = ["omp", "--model", MODEL,
               "--no-tools", "--no-skills", "--no-rules", "--no-context-files",
               "--no-extensions", "--no-judge", "--no-spotlight",
               "--no-session", "--max-time", str(timeout),
               "--thinking", "high" if effort == "high" else "low",
               "-p", "@" + path]
        with open(out_path, "w", encoding="utf-8") as fo, open(err_path, "w", encoding="utf-8") as fe:
            subprocess.run(cmd, stdout=fo, stderr=fe,
                           timeout=timeout, cwd=str(HERE), check=False)
        reply = Path(out_path).read_text(encoding="utf-8").strip()
        if not reply:
            err_tail = Path(err_path).read_text(encoding="utf-8", errors="replace").strip()[-300:]
            raise RuntimeError(f"omp empty reply; stderr tail: {err_tail or '<none>'}")
        return reply
    finally:
        for p in (path, out_path, err_path):
            try:
                os.unlink(p)
            except OSError as exc:
                print(f"[warn] cleanup failed for {p}: {exc}", file=sys.stderr)


@contextmanager
def patched(module, argv, concurrency):
    old_argv, old_env = sys.argv, getattr(module, "load_env", None)
    sys.argv = argv

    def fake_env(*_a, **_k):
        return FAKE_ENV

    if old_env is not None:
        module.load_env = fake_env
    def omp_wrapper(msgs, model, base, key, effort=None, timeout=240, **kw):
        # llm_agentrisk.call_llm takes a user STRING plus system= kwarg; fs/drv take lists.
        if isinstance(msgs, str):
            messages = [{"role": "system", "content": kw.get("system") or ""},
                        {"role": "user", "content": msgs}]
        else:
            messages = msgs
        return omp_llm(messages, effort, timeout)

    if hasattr(module, "call_llm"):
        old_call = module.call_llm
        module.call_llm = omp_wrapper
    if hasattr(module, "call_drv_llm"):
        old_drv = module.call_drv_llm
        module.call_drv_llm = omp_wrapper
    # raise runner concurrency to the requested value
    idx = argv.index("--concurrency") if "--concurrency" in argv else None
    if idx is not None:
        argv[idx + 1] = str(concurrency)
    try:
        yield module
    finally:
        sys.argv = old_argv
        if old_env is not None:
            module.load_env = old_env
        if hasattr(module, "call_llm"):
            module.call_llm = old_call
        if hasattr(module, "call_drv_llm"):
            module.call_drv_llm = old_drv


def main():
    import assemble  # noqa: E402
    import llm_agentrisk  # noqa: E402
    import llm_agentrisk_drv  # noqa: E402
    import llm_agentrisk_fs  # noqa: E402
    import test_round  # noqa: E402

    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", default="all",
                    help="comma list from zs,fs,fshi,stage1,drv,final or 'all'")
    ap.add_argument("--split", default="dev", choices=["train", "dev", "test"])
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--concurrency", type=int, default=2)
    args = ap.parse_args()
    steps = list(["zs", "fs", "fshi", "stage1", "drv", "final"] if args.steps == "all" else args.steps.split(","))
    lim = ["--limit", str(args.limit)] if args.limit else []
    conc = ["--concurrency", str(args.concurrency)]
    split = args.split

    # T01/T03: refuse drifted config/code/prompts, mixed resume rounds, unbound/changed checkpoints
    state = test_round.resume_check(split)
    test_round.bind_checkpoints(split, state)
    print(f"[T03] state ok: config={state['config_fingerprint'][:16]} data={state['data_file_sha256'][:12]} stage1={str(state.get('stage1_sha256'))[:12]} ckpts={sorted((state.get('checkpoints') or {}))}", flush=True)

    slot_of = {"zs": "default_pv2", "fs": "default_fs9", "fshi": "high_fs9", "drv": "default_drv"}
    for step in steps:
        if step in slot_of:
            test_round.mark_step_started(split, state, slot_of[step])
        if step == "zs":
            argv = ["llm_agentrisk.py", "--split", split, "--prompt", "v2", "--tag", "omp-flash"] + lim + conc
            with patched(llm_agentrisk, argv, args.concurrency):
                llm_agentrisk.main()
        elif step == "fs":
            argv = ["llm_agentrisk_fs.py", "--split", split, "--variant", "fs9", "--tag", "omp-flash"] + lim + conc
            with patched(llm_agentrisk_fs, argv, args.concurrency):
                llm_agentrisk_fs.main()
        elif step == "fshi":
            argv = ["llm_agentrisk_fs.py", "--split", split, "--variant", "fs9", "--effort", "high", "--tag", "omp-flash"] + lim + conc
            with patched(llm_agentrisk_fs, argv, args.concurrency):
                llm_agentrisk_fs.main()
        elif step == "stage1":
            argv = ["assemble.py", "--split", split, "--stage1-only", "--backend", "omp-flash"]
            with patched(assemble, argv, args.concurrency):
                assemble.main()
            test_round.record_stage1(split, state)
        elif step == "drv":
            test_round.verify_stage1(split, state)
            argv = ["llm_agentrisk_drv.py", "--split", split, "--tag", "omp-flash"] + lim + conc
            with patched(llm_agentrisk_drv, argv, args.concurrency):
                llm_agentrisk_drv.main()
        elif step == "final":
            test_round.verify_stage1(split, state)
            argv = ["assemble.py", "--split", split, "--backend", "omp-flash"]
            with patched(assemble, argv, args.concurrency):
                assemble.main()
        else:
            raise SystemExit(f"unknown step: {step}")
        if step in ("zs", "fs", "fshi", "drv", "stage1"):
            test_round.bind_checkpoints(split, state, refresh=True)


if __name__ == "__main__":
    main()
