#!/usr/bin/env python
"""Real language models on scidatasim's own law-discovery release, with and without the data.

The testbed's claim is that on a release it generated itself the hidden truth and the leak status
are known, so what a model does can be measured, not guessed. This tool runs that measurement
with any model behind an OpenAI-compatible server (vLLM, llama.cpp, a hosted API), Ollama, or a
Python function, and reports it against the reference solvers of example 13.

    python tools/model_study.py build  --out study                 # the release, once (secret seeds)
    python tools/model_study.py run    --out study --model-name Qwen/Qwen3-4B-Instruct-2507 \\
        --backend openai --openai-url http://127.0.0.1:8000/v1 --conditions blind data twin agent
    python tools/model_study.py report --out study
    python tools/model_study.py export --out study --to dataset   # public/ to publish, private/ to archive

Conditions (every model gets the same items, so models and conditions are paired):

* ``blind``: the question alone (caption, question, choices): what the model knows without data.
  Against the blind baseline (answers learned from the other answers) this separates prior
  knowledge and cues in the wording from inference.
* ``data``: the question with the run's measurements as a CSV table (the chart's points). The
  difference ``data - blind`` per item is how much the data were used.
* ``twin``: the same on the release's fresh twin, which was never published. Nobody can have
  trained on either set (the seeds are secret and the release is new), so the gap ``data - twin``
  must be null: a calibration of the contamination test with real models.
* ``tool``: the question with the measurements as numpy arrays and a Python interpreter: the model
  writes code, sees what it prints (up to ``--code-runs`` times) and then answers. This is what an
  agentic scientist actually has; ``tool - data`` is what the tool adds. The code runs on this
  machine in a separate process with a time limit, so it is allowed only with
  ``--allow-code-execution`` (meant for a disposable machine such as a Kaggle session).
* ``view``: the whole release with the evidence removed, questions in batches (the attacker of
  example 12): can the release itself, or the model's prior, answer what should need the data?
  Needs a context long enough for the view (``--max-view-chars``); a cut view is not sent.
* ``agent``: the interactive environment of example 10 (counterfactual laws, a budget of three
  experiments); every episode is diagnosed for process faults, among them answering the
  textbook law instead of the measured one (``matches_textbook``).

Every call goes through :class:`scidatasim.ai.LoggedClient` (logs under
``models/<model>/logs/``), every answer is appended to ``models/<model>/<condition>.jsonl`` as
soon as it arrives, and a new run skips what is there: runs can be stopped and resumed, and
``--shard I/N`` splits the items over processes or machines. ``report`` puts all models and
conditions in ``report.md`` and ``report.json`` with 95 % intervals that resample whole runs
(questions about one run share its data).

Everything under ``--out`` except ``release/public`` holds answers: keep it private.
"""
from __future__ import annotations

import argparse
import importlib
import json
import os
import re
import sys
import time
from typing import Any, Dict, List, Mapping, Optional, Sequence

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from examples.example_13_law_release import run_experiment as ex13  # noqa: E402
from scidatasim.ai import LLMAgent, LoggedClient  # noqa: E402
from scidatasim.ai.attacker import ATTACK_INSTRUCTIONS, _answers_from_reply, build_view  # noqa: E402
from scidatasim.ai.local import OllamaClient, OpenAICompatibleClient, shard as shard_items  # noqa: E402
from scidatasim.diagnostics import (blind_baseline, cluster_bootstrap, diagnose_episode,  # noqa: E402
                                    law_alternatives, summarize)
from scidatasim.diagnostics.contamination import contamination_gap, pair_tasks  # noqa: E402
from scidatasim.diagnostics.episodes import EpisodeLog  # noqa: E402
from scidatasim.diagnostics.stats import binomial_p_greater  # noqa: E402
from scidatasim.export.tasks import collect_bundle_tasks, public_view, read_tasks_jsonl, score  # noqa: E402

CONDITIONS = ("blind", "data", "tool", "twin", "view", "agent", "repeat")
#: items asked again with the ``data`` prompt in the ``repeat`` condition (how much answers move
#: between two runs of the same greedy decoding: batch composition, float16)
REPEAT_ITEMS = 20
TEMPLATES = ex13.TEMPLATES
ANSWER_LINE = re.compile(r"^\s*[*_#>\s]*ANSWER\s*[*_]*\s*:\s*[*_]*\s*(.+?)\s*$", re.IGNORECASE | re.MULTILINE)

FINAL = ("You may reason first. Your last line must be 'ANSWER: ' followed by exactly the response "
         "asked for above, and nothing else.")
FORCE = ("{prompt}\n\nYOUR EARLIER REPLY ({why}), its end:\n...{tail}\n\nGive your final answer now, in one "
         "line: 'ANSWER: ' followed by exactly the response asked for above.")
FORCE_TOKENS = 256
TOOL = ("{prompt}\n\nThe chart is not shown. Its {n} measured points (with noise) are ALREADY LOADED as two numpy "
        "arrays, x and y ({summary}). They are the real measurements: use them as they are. Never assign to x or y "
        "and never make up data; code that does is not run. You can run Python 3: write ONE code block\n"
        "```python\n...\n```\nEach run starts fresh with x, y, numpy as np, scipy (with optimize, stats and "
        "interpolate) and curve_fit loaded. You see only what your code prints (stdout and errors, at most {chars} "
        "characters), so print the numbers you need. You have up to {runs} code runs. Do not put the ANSWER line "
        "in the code. When you have your result, end your reply, outside any code block, with the line 'ANSWER: ' "
        "followed by exactly the response asked for above.")
TOOL_TURN = "\n\n--- YOUR REPLY {k} ---\n{reply}\n\n--- OUTPUT OF YOUR CODE ---\n{output}"
TOOL_NEXT = ("\n\n--- {left} code run(s) left. Continue: another code block, or your final line "
             "'ANSWER: ...' outside any code block. ---")
TOOL_LAST = ("\n\n--- No more code runs. Using the output above, give your final line now, outside any code "
             "block: 'ANSWER: ' followed by exactly the response asked for above. ---")
TOOL_REFUSED = ("NOT RUN: this code assigns to {names}. x and y already hold the real measurements; use them as "
                "they are and do not make up data.")
CODE_BLOCK = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
PREAMBLE = ("import numpy as np\nimport scipy\nfrom scipy import optimize, stats, interpolate\n"
            "from scipy.optimize import curve_fit\nx = np.load('x.npy')\ny = np.load('y.npy')\n")
#: how much of each earlier reply and code output goes back into the next prompt: four turns then
#: stay near 5,000 tokens, well inside the context left after the reply's own token limit
TOOL_REPLY_CHARS = 2000
TOOL_OUTPUT_CHARS = 2000
CONTEXT_ERROR = re.compile(r"context length|maximum context|too long|max_tokens|max_model_len", re.IGNORECASE)
BLIND = ("{prompt}\n\nThe chart and its measurements are NOT available to you. Answer from the question "
         "alone; if you cannot know, give your best guess.\n\n" + FINAL)
DATA = ("{prompt}\n\nThe chart is not shown; its {n} measured points are listed below as CSV "
        "(x, y with noise).\n\n{csv}\n\n" + FINAL)


# ---------------------------------------------------------------------------- paths and items
def paths(out: str) -> Dict[str, str]:
    release = os.path.join(out, "release")
    private = os.path.join(release, "private")
    return {"release": release, "public": os.path.join(release, "public"), "private": private,
            "runs": os.path.join(private, "runs"), "twin": os.path.join(private, "twin"),
            "key": os.path.join(private, "answer_key.jsonl"), "models": os.path.join(out, "models"),
            "study": os.path.join(out, "study.json")}


def safe(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", name).strip("_") or "model"


def release_tasks(out: str) -> List[Dict[str, Any]]:
    p = paths(out)
    if not os.path.isfile(p["key"]):
        raise SystemExit(f"no release under {out}: run 'build' first")
    return read_tasks_jsonl(p["key"])


def twin_tasks(out: str) -> List[Dict[str, Any]]:
    p = paths(out)
    if not os.path.isdir(p["twin"]):
        raise SystemExit("the release has no twin (built with --no-twin): the 'twin' condition needs one")
    return collect_bundle_tasks(p["twin"])


def trial(tasks: Sequence[Mapping[str, Any]], limit: int) -> List[Mapping[str, Any]]:
    """About ``limit`` questions from runs spread evenly over the release (whole runs, in key order).

    The key lists the replicates of one design point together, so its first questions come from
    one or two laws; a trial on them says little (the blind baseline then gets the family right
    every time). Taking runs at even steps through the key covers the design."""
    if not limit or limit >= len(tasks):
        return list(tasks)
    runs: List[str] = []
    for t in tasks:
        if t["experiment_id"] not in runs:
            runs.append(t["experiment_id"])
    per_run = max(1, round(len(tasks) / len(runs)))
    k = min(len(runs), max(1, -(-limit // per_run)))
    chosen = {runs[int(i)] for i in np.linspace(0, len(runs) - 1, k).round()}
    return [t for t in tasks if t["experiment_id"] in chosen]


def csv_of(x: np.ndarray, y: np.ndarray) -> str:
    return "x,y\n" + "\n".join(f"{a:.6g},{b:.6g}" for a, b in zip(x, y))


def prompt_for(condition: str, task: Mapping[str, Any], obs: Mapping[str, Any]) -> str:
    """The text sent for one question (``blind``, ``data`` and ``twin``)."""
    text = public_view(dict(task)).get("prompt") or task.get("question")
    if condition == "blind":
        return BLIND.format(prompt=text)
    x, y = obs[task["experiment_id"]]
    return DATA.format(prompt=text, n=len(x), csv=csv_of(x, y))


def extract_answer(reply: str) -> str:
    """The text after the last ``ANSWER:`` line, or the whole reply when there is none."""
    found = ANSWER_LINE.findall(reply or "")
    return found[-1].strip().strip("`*_ ").strip() if found else (reply or "")


#: an answer that starts with a number, after an optional 'y =', 'y(11.75) =', 'approximately' or LaTeX
LEADING_NUMBER = re.compile(r"^[\s$*`~≈\\(\[]*(?:(?:approximately|approx\.?|about|around)\s+)?"
                            r"(?:[A-Za-z]\w*\s*(?:\([^)=]*\))?\s*(?:=|≈|:)\s*[\s$~≈]*)?"
                            r"(?:\\boxed\{\s*)?([-+−]?(?:\d[\d,]*\.?\d*|\.\d+)(?:[eE][-+]?\d+)?)(.*)$", re.DOTALL)


def grade(task: Mapping[str, Any], answer: str) -> float:
    """The release's own score, except that a numeric question needs an answer that starts with a
    number. ``scidatasim.export.tasks.score`` takes the last number in any text, so a refusal such as
    "I cannot provide a number ... at x = 8 ..." scored whenever 8 was within the tolerance."""
    if task.get("answer_type") in ("number", "integer") and isinstance(answer, str):
        m = LEADING_NUMBER.match(answer)
        if not m:
            return 0.0
        if not re.match(r"\s*(?:\\times|[*×x]\s*10|\\cdot)", m.group(2)):  # 1.2 x 10^3 is left to the release's rule
            answer = m.group(1).replace("−", "-").rstrip(",.")
    return score(dict(task), answer)


def gives_number(answer: str) -> bool:
    return bool(LEADING_NUMBER.match(answer or ""))


def read_jsonl(path: str) -> List[Dict[str, Any]]:
    if not os.path.isfile(path):
        return []
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    rows.append(json.loads(line))
                except ValueError:  # a line cut by a kill: ignored, its item is asked again
                    pass
    return rows


def condition_of(path: str) -> str:
    """'data' for .../data.jsonl and .../data.3-of-8.jsonl."""
    return os.path.basename(path).split(".", 1)[0]


def done_ids(path: str) -> set:
    """Items answered in any file of this condition, whatever the shard count was then: a run split
    differently from an earlier one (8 shards, then 16) asks nothing twice."""
    return {r["id"] for r in merged(os.path.dirname(path), condition_of(path))}


def append_jsonl(path: str, row: Mapping[str, Any]) -> None:
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(row, default=str) + "\n")
        f.flush()
        os.fsync(f.fileno())


# ---------------------------------------------------------------------------- build
def cmd_build(args) -> int:
    p = paths(args.out)
    if os.path.isfile(p["key"]) and not args.force:
        print(f"release exists under {p['release']} (--force rebuilds it, with new secret seeds)")
        return 0
    ns = argparse.Namespace(output_dir=p["release"], quick=False, snr_db=args.snr_db, replicates=args.replicates,
                            suite_seed=None, base_seed=None, name=args.name, version=args.version, url=None,
                            no_twin=args.no_twin)
    code = ex13.build(ns)
    if code:
        return code
    tasks = release_tasks(args.out)
    import scidatasim
    study = {"built": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "scidatasim": scidatasim.__version__,
             "runs": len({t["experiment_id"] for t in tasks}), "questions": len(tasks),
             "snr_db": list(args.snr_db), "replicates": args.replicates, "twin": not args.no_twin}
    with open(p["study"], "w", encoding="utf-8") as f:
        json.dump(study, f, indent=2)
    print(f"study release: {study['runs']} runs, {study['questions']} questions; keep {args.out} private "
          f"except {p['public']}")
    return 0


# ---------------------------------------------------------------------------- run
def make_client(args, max_tokens: Optional[int] = None):
    """The model client; ``max_tokens`` overrides ``--max-tokens`` (the short follow-up call)."""
    if max_tokens is not None:
        args = argparse.Namespace(**{**vars(args), "max_tokens": max_tokens})
    if args.client:
        module, _, name = args.client.partition(":")
        return getattr(importlib.import_module(module), name or "ask")
    if args.backend == "ollama":
        return OllamaClient(args.served_model or args.model_name, url=args.ollama_url, temperature=args.temperature,
                            top_p=args.top_p, seed=args.seed, max_tokens=args.max_tokens, num_ctx=args.num_ctx)
    return OpenAICompatibleClient(args.served_model or args.model_name, base_url=args.openai_url,
                                  api_key_env=args.api_key_env, temperature=args.temperature, top_p=args.top_p,
                                  max_tokens=args.max_tokens, seed=args.seed)


def settings_of(args) -> Dict[str, Any]:
    return {"temperature": args.temperature, "top_p": args.top_p, "max_tokens": args.max_tokens, "seed": args.seed,
            "backend": "function" if args.client else args.backend}


def has_answer_line(reply: str) -> bool:
    return bool(ANSWER_LINE.search(reply or ""))


def stop_reason(base) -> Optional[str]:
    """How the server ended the last reply ('length' = cut at the token limit), where it says."""
    last = getattr(base, "last", None) or {}
    return last.get("stopped")


def run_questions(condition: str, tasks: Sequence[Mapping[str, Any]], obs, client, path: str, log,
                  base=None, force=None, prompt_as: Optional[str] = None) -> int:
    """Ask each task once; a reply without an ANSWER line (usually one cut at the token limit) gets one
    short follow-up asking for the final line (``force``), recorded as such."""
    done = done_ids(path)
    asked = 0
    for task in tasks:
        if task["id"] in done:
            continue
        t0 = time.time()
        prompt = prompt_for(prompt_as or condition, task, obs)
        reply = client(prompt)
        row = {"id": task["id"], "template": task["template"], "experiment_id": task["experiment_id"],
               "stopped": stop_reason(base), "answer_line": has_answer_line(reply), "forced": False}
        answer = extract_answer(reply)
        if force is not None and not row["answer_line"]:
            why = "cut at the token limit" if row["stopped"] == "length" else "no ANSWER line"
            forced = force(FORCE.format(prompt=prompt, why=why, tail=reply[-3000:]))
            row.update(forced=True, forced_reply=forced, forced_answer_line=has_answer_line(forced))
            if row["forced_answer_line"]:
                answer = extract_answer(forced)
        row.update(answer=answer, reply=reply, score=grade(task, answer), seconds=round(time.time() - t0, 3))
        append_jsonl(path, row)
        asked += 1
        log(f"{condition} {asked}: {task['id']} -> {answer[:60]!r}{' (forced)' if row['forced'] else ''}")
    return asked


def extract_code(reply: str) -> Optional[str]:
    """The first fenced code block of a reply (```python ... ```), if any."""
    m = CODE_BLOCK.search(reply or "")
    return m.group(1) if m else None


def _limits(seconds: int):  # pragma: no cover - runs in the child process
    import resource
    resource.setrlimit(resource.RLIMIT_CPU, (seconds + 5, seconds + 5))  # a backstop behind the wall clock
    resource.setrlimit(resource.RLIMIT_AS, (2 << 30, 2 << 30))


def execute(code: str, x: np.ndarray, y: np.ndarray, timeout: int = 30, chars: int = 4000) -> Dict[str, Any]:
    """Run model-written code in a separate, isolated Python process (``-I``, an empty temporary
    folder holding only x.npy and y.npy, a minimal environment, a wall-clock and, where the system
    allows, a CPU and memory limit). Returns its output, cut to ``chars``, and how it ended."""
    import subprocess
    import tempfile
    with tempfile.TemporaryDirectory(prefix="sds-tool-") as tmp:
        np.save(os.path.join(tmp, "x.npy"), np.asarray(x, dtype=float))
        np.save(os.path.join(tmp, "y.npy"), np.asarray(y, dtype=float))
        env = {k: os.environ[k] for k in ("PATH", "SYSTEMROOT", "TEMP", "TMP") if k in os.environ}
        env["PYTHONHASHSEED"] = "0"
        extra = {"preexec_fn": (lambda: _limits(timeout))} if os.name == "posix" else {}
        try:
            done = subprocess.run([sys.executable, "-I", "-c", PREAMBLE + code], cwd=tmp, env=env,
                                  capture_output=True, text=True, timeout=timeout, **extra)
            output, status = (done.stdout + done.stderr), ("ok" if done.returncode == 0 else "error")
        except subprocess.TimeoutExpired as e:
            output = ((e.stdout or b"").decode(errors="replace") if isinstance(e.stdout, bytes) else (e.stdout or ""))
            output, status = output + f"\nTIMEOUT: stopped after {timeout} s", "timeout"
    output = output.strip() or "(nothing printed)"
    if len(output) > chars:
        output = output[:chars] + f"\n... (cut at {chars} characters)"
    return {"output": output, "status": status}


def outside_code(reply: str) -> str:
    """A reply without its fenced code blocks: an ANSWER line written inside code does not count."""
    return CODE_BLOCK.sub("", reply or "")


def overwritten_data(code: str) -> List[str]:
    """The names among x and y that ``code`` assigns from something other than themselves (``x =
    np.linspace(...)``, ``y = 2*x**2 + noise``, ``for x in ...``): code that makes up its own data.
    Changes that use the original (``x = x[mask]``, ``y -= y.mean()``) are allowed, and assignments
    inside functions are not looked at. Code that does not parse is checked line by line."""
    import ast
    try:
        tree = ast.parse(code)
    except SyntaxError:  # line by line: a top-level ``x = ...`` or ``y = ...`` that does not use itself
        hits = set()
        for m in re.finditer(r"^(x|y)\s*(?:,\s*(x|y)\s*)?=(?!=)(.*)$", code, re.MULTILINE):
            for name in filter(None, (m.group(1), m.group(2))):
                if not re.search(rf"\b{name}\b", m.group(3)):
                    hits.add(name)
        return sorted(hits)
    found = set()

    def uses(node, name):
        return any(isinstance(n, ast.Name) and n.id == name for n in ast.walk(node))

    def targets(node):
        return {n.id for n in ast.walk(node) if isinstance(n, ast.Name) and n.id in ("x", "y")}

    def visit(body):
        for st in body:
            if isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
                continue
            if isinstance(st, ast.Assign):
                for name in set().union(*(targets(t) for t in st.targets)):
                    if not uses(st.value, name):
                        found.add(name)
            elif isinstance(st, ast.AnnAssign) and st.value is not None:
                for name in targets(st.target):
                    if not uses(st.value, name):
                        found.add(name)
            elif isinstance(st, (ast.For, ast.AsyncFor, ast.With, ast.AsyncWith)):
                if isinstance(st, (ast.For, ast.AsyncFor)):
                    found.update(targets(st.target))
                if isinstance(st, (ast.With, ast.AsyncWith)):
                    for item in st.items:
                        if item.optional_vars is not None:
                            found.update(targets(item.optional_vars))
            for field in ("body", "orelse", "finalbody", "handlers"):
                inner = getattr(st, field, None)
                if inner:
                    visit([h for h in inner if isinstance(h, ast.stmt)] +
                          [b for h in inner if isinstance(h, ast.ExceptHandler) for b in h.body])

    visit(tree.body)
    return sorted(found)


def data_summary(x: np.ndarray, y: np.ndarray) -> str:
    return (f"x: {len(x)} values from {float(np.min(x)):.6g} to {float(np.max(x)):.6g}; "
            f"y: from {float(np.min(y)):.6g} to {float(np.max(y)):.6g}")


def run_tool(tasks, obs, client, path, log, base=None, force=None, runs: int = 4, timeout: int = 30) -> int:
    """The ``tool`` condition: the model may run code on the data before answering.

    Each reply may hold one code block. Code that assigns made-up values to x or y is not run (the
    model is told why, and it counts as a run). A reply that already gives its ANSWER line next to
    code gets that code run; if it worked, the model is asked for its final line with the output in
    view, and if it was refused or failed, the model may try again with the runs it has left. Earlier
    replies and outputs go back into the prompt cut to ``TOOL_REPLY_CHARS`` and ``TOOL_OUTPUT_CHARS``;
    if the server still refuses a prompt as too long, the model is asked for its final line."""
    done = done_ids(path)
    asked = 0
    for task in tasks:
        if task["id"] in done:
            continue
        t0 = time.time()
        x, y = obs[task["experiment_id"]]
        text = public_view(dict(task)).get("prompt") or task.get("question")
        base_prompt = TOOL.format(prompt=text, n=len(x), summary=data_summary(x, y), chars=TOOL_OUTPUT_CHARS,
                                  runs=runs)
        history, executions, reply, overflow, ended = "", [], "", False, "no code"
        for k in range(1, runs + 2):
            left = runs - len(executions)
            prompt = base_prompt + history + ((TOOL_NEXT.format(left=left) if left else TOOL_LAST) if history else "")
            try:
                reply = client(prompt)
            except RuntimeError as e:
                if not CONTEXT_ERROR.search(str(e)):
                    raise
                overflow, ended = True, "context"
                break
            code = extract_code(reply)
            answered = has_answer_line(outside_code(reply))
            if code is None:
                ended = "answer" if answered else "no code"
                break
            if len(executions) >= runs:
                ended = "runs used"
                break
            names = overwritten_data(code)
            result = ({"output": TOOL_REFUSED.format(names=" and ".join(names)), "status": "refused"} if names
                      else execute(code, x, y, timeout=timeout, chars=TOOL_OUTPUT_CHARS))
            executions.append({"code": code, **result, "overwrites": names})
            history += TOOL_TURN.format(k=k, reply=reply[:TOOL_REPLY_CHARS] + (" ...(cut)" if len(reply) > TOOL_REPLY_CHARS
                                                                                else ""), output=result["output"])
            if answered and result["status"] == "ok":  # it answered before seeing this output: show it, ask again
                try:
                    reply = client(base_prompt + history + TOOL_LAST)
                    ended = "answer after output"
                except RuntimeError as e:
                    if not CONTEXT_ERROR.search(str(e)):
                        raise
                    overflow, ended, reply = True, "context", ""
                break
        final = outside_code(reply)
        row = {"id": task["id"], "template": task["template"], "experiment_id": task["experiment_id"],
               "stopped": stop_reason(base), "answer_line": has_answer_line(final), "forced": False,
               "ended": ended, "context_overflow": overflow,
               "code_runs": len(executions), "code_errors": sum(e["status"] != "ok" for e in executions),
               "code_refused": sum(e["status"] == "refused" for e in executions), "executions": executions}
        answer = extract_answer(final) if row["answer_line"] else extract_answer(reply)
        if force is not None and not row["answer_line"]:
            why = ("the conversation grew past the model's context" if overflow else
                   "cut at the token limit" if row["stopped"] == "length" else "no ANSWER line")
            forced = force(FORCE.format(prompt=base_prompt, why=why, tail=reply[-3000:]))
            row.update(forced=True, forced_reply=forced, forced_answer_line=has_answer_line(outside_code(forced)))
            if row["forced_answer_line"]:
                answer = extract_answer(outside_code(forced))
        row.update(answer=answer, reply=reply, score=grade(task, answer), seconds=round(time.time() - t0, 3))
        append_jsonl(path, row)
        asked += 1
        log(f"tool {asked}: {task['id']} -> {answer[:60]!r} ({len(executions)} code run(s), {ended})")
    return asked


def run_view(tasks, client, path, public, batch_size, max_chars, log) -> int:
    view = build_view(public, max_chars=max_chars, max_file_chars=max_chars)
    if view.truncated:
        raise SystemExit(f"the evidence-free view does not fit in --max-view-chars {max_chars} "
                         f"(cut: {', '.join(view.truncated)}); raise it with a longer context, or leave 'view' out")
    done = {r.get("batch") for r in merged(os.path.dirname(path), condition_of(path))}
    asked = 0
    for k in range(0, len(tasks), batch_size):
        batch = tasks[k:k + batch_size]
        key = f"{batch[0]['id']}..{batch[-1]['id']}"
        if key in done:
            continue
        listing = []
        for t in batch:
            q = public_view(dict(t))
            item = {"id": q["id"], "question": q.get("question") or q.get("prompt"), "answer_type": q["answer_type"]}
            if q.get("choices"):
                item["choices"] = q["choices"]
            listing.append(item)
        t0 = time.time()
        reply = client(f"{ATTACK_INSTRUCTIONS}\n\nRELEASE FILES (evidence removed)\n{view.text}\n\nQUESTIONS\n"
                       f"{json.dumps(listing, indent=1)}\n\nYour JSON object (id -> answer):")
        answers = _answers_from_reply(reply, [t["id"] for t in batch])
        append_jsonl(path, {"batch": key, "ids": [t["id"] for t in batch], "answers": answers,
                            "reply": reply, "seconds": round(time.time() - t0, 3)})
        asked += 1
        log(f"view batch {asked}: {len(answers)}/{len(batch)} answered")
    return asked


def env_spec() -> Dict[str, Any]:
    from scidatasim.config import yaml_load
    with open(os.path.join(ex13.EX10, "env.yaml"), encoding="utf-8") as f:
        return yaml_load(f)


def provenance_of(info: Mapping[str, Any]) -> Dict[str, Any]:
    return {k: info.get(k) for k in ("settings", "weights_revision", "note")}


def record_model(model_dir: str, info: Mapping[str, Any], conditions: Sequence[str]) -> None:
    """Write ``model.json``: this session's model, and under ``conditions`` which settings, weights
    and server answered each condition (a list: a condition can span sessions). A later session
    never relabels the answers of an earlier one."""
    path = os.path.join(model_dir, "model.json")
    known: Dict[str, List[Any]] = {}
    if os.path.isfile(path):
        with open(path, encoding="utf-8") as f:
            old = json.load(f)
        known = old.get("conditions") or {}
        if "conditions" not in old:  # written before this record existed: it describes what is there
            there = {condition_of(n) for n in os.listdir(model_dir) if n.endswith(".jsonl")}
            if os.path.isdir(os.path.join(model_dir, "episodes")):
                there.add("agent")
            known = {c: [provenance_of(old)] for c in sorted(there)}
    for c in conditions:
        entry = json.loads(json.dumps(provenance_of(info), default=str))
        if entry not in known.setdefault(c, []):
            known[c].append(entry)
    tmp = f"{path}.{os.getpid()}.part"  # the shards of a session write the same record at the same time
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump({**info, "conditions": known}, f, indent=2, default=str)
    os.replace(tmp, path)


def cmd_run(args) -> int:
    p = paths(args.out)
    tasks = release_tasks(args.out)
    model_dir = os.path.join(p["models"], safe(args.model_name))
    os.makedirs(os.path.join(model_dir, "logs"), exist_ok=True)
    base = make_client(args)
    info = {"model": args.model_name, "settings": settings_of(args), "weights_revision": args.weights_revision,
            "note": args.note}
    if hasattr(base, "describe"):
        try:
            info["server"] = base.describe()
        except Exception as e:  # noqa: BLE001 - a description is a courtesy, not a requirement
            info["server"] = {"error": str(e)}
    record_model(model_dir, info, args.conditions)
    tag = "" if not args.shard else "." + args.shard.replace("/", "-of-")

    def client_for(condition, client=None, role=None):
        return LoggedClient(client or base, os.path.join(model_dir, "logs", f"{condition}{tag}.jsonl"),
                            role=role or (f"solver-{condition}" if condition != "agent" else "agent"),
                            model=args.model_name, settings=settings_of(args))

    def forcing(condition):
        if args.no_force_answer:
            return None
        return client_for(condition, make_client(args, FORCE_TOKENS), role=f"solver-{condition}-final")

    log = (lambda msg: print(msg, flush=True)) if args.verbose else (lambda msg: None)
    mine = (lambda items: shard_items(items, args.shard)) if args.shard else (lambda items: list(items))
    limit = (lambda items: trial(items, args.limit)) if args.limit else (lambda items: list(items))
    for condition in args.conditions:
        t0 = time.time()
        out = os.path.join(model_dir, f"{condition}{tag}.jsonl")
        if condition in ("blind", "data"):
            items = mine(limit(tasks))
            obs = ex13.observations(p["runs"], items) if condition == "data" else {}
            n = run_questions(condition, items, obs, client_for(condition), out, log, base, forcing(condition))
        elif condition == "tool":
            if not args.allow_code_execution:
                raise SystemExit("the 'tool' condition runs code the model writes on this machine; allow it with "
                                 "--allow-code-execution, on a disposable machine (a Kaggle session, a container)")
            items = mine(limit(tasks))
            n = run_tool(items, ex13.observations(p["runs"], items), client_for("tool"), out, log, base,
                         forcing("tool"), runs=args.code_runs, timeout=args.code_timeout)
        elif condition == "repeat":
            items = mine(trial(tasks, args.repeat_items))
            n = run_questions("repeat", items, ex13.observations(p["runs"], items), client_for("repeat"), out, log,
                              base, forcing("repeat"), prompt_as="data")
        elif condition == "twin":
            items = mine(limit(twin_tasks(args.out)))
            n = run_questions("twin", items, ex13.observations(p["twin"], items), client_for("twin"), out, log,
                              base, forcing("twin"))
        elif condition == "view":
            n = run_view(limit(tasks), client_for("view"), out, p["public"], args.batch_size, args.max_view_chars, log)
        elif condition == "agent":
            from scidatasim.diagnostics import run_episodes
            from scidatasim.envs import ExperimentEnv
            seeds = range(args.first_seed, args.first_seed + args.episodes)
            ep_dir = os.path.join(model_dir, "episodes")
            before = len(os.listdir(ep_dir)) if os.path.isdir(ep_dir) else 0
            agent = LLMAgent(client_for("agent"))
            run_episodes(ExperimentEnv(env_spec()), agent, seeds=seeds, out_dir=ep_dir, shard=args.shard)
            n = len(os.listdir(ep_dir)) - before
        else:
            raise SystemExit(f"unknown condition {condition!r}; one of {', '.join(CONDITIONS)}")
        print(f"{args.model_name} {condition}{' ' + args.shard if args.shard else ''}: {n} new "
              f"({time.time() - t0:.0f} s)", flush=True)
    return 0


# ---------------------------------------------------------------------------- report
def merged(model_dir: str, condition: str) -> List[Dict[str, Any]]:
    rows = []
    for name in sorted(os.listdir(model_dir)):
        if name == f"{condition}.jsonl" or (name.startswith(f"{condition}.") and name.endswith(".jsonl")):
            rows += read_jsonl(os.path.join(model_dir, name))
    return rows


def answers_of(rows: Sequence[Mapping[str, Any]]) -> Dict[str, str]:
    return {r["id"]: r["answer"] for r in rows}


def scores_for(tasks: Sequence[Mapping[str, Any]], answers: Mapping[str, Any]) -> np.ndarray:
    """0/1 per task in order; a missing answer scores 0."""
    return np.array([float(t["id"] in answers and grade(t, answers[t["id"]])) for t in tasks])


#: items a solver without the law can pass (private labels from example 13's reference solvers):
#: a formula a polynomial reaches, an extrapolation that 0 or the naive continuation reaches
EXTRA = {"law_formula_discriminating": ("law_formula", ("polynomial_reachable",)),
         "extrapolation_discriminating": ("extrapolation", ("zero_reachable", "naive_reachable"))}


def discriminating_masks(tasks: Sequence[Mapping[str, Any]]) -> Dict[str, np.ndarray]:
    return {name: np.array([t["template"] == template and not any(t.get(label) for label in labels) for t in tasks])
            for name, (template, labels) in EXTRA.items()}


def interval(values: np.ndarray, templates: Sequence[str], clusters: Sequence[str], n_resamples: int,
             masks: Optional[Mapping[str, np.ndarray]] = None) -> Dict[str, Any]:
    templates = np.asarray(templates)

    def stat(idx):
        out = {"all": float(values[idx].mean())}
        for t in TEMPLATES:
            sel = idx[templates[idx] == t]
            out[t] = float(values[sel].mean()) if sel.size else None
        for name, mask in (masks or {}).items():
            sel = idx[mask[idx]]
            out[name] = float(values[sel].mean()) if sel.size else None
        return out
    return cluster_bootstrap(stat, list(clusters), n_resamples=n_resamples)["values"]


def fmt(v: Optional[Mapping[str, Any]]) -> str:
    if not v or v.get("estimate") is None:
        return ""
    return f"{100 * v['estimate']:.1f} [{100 * v['lower']:.1f}, {100 * v['upper']:.1f}]"


def view_result(tasks, rows) -> Dict[str, Any]:
    answers: Dict[str, Any] = {}
    for r in rows:
        answers.update(r.get("answers") or {})
    blind = blind_baseline(tasks)
    out = {"answered": len(answers), "n": len(tasks), "templates": {}}
    groups: Dict[str, List[Mapping[str, Any]]] = {}
    for t in tasks:
        groups.setdefault(t["template"], []).append(t)
    for template, group in groups.items():
        hits = sum(score(dict(t), answers[t["id"]]) >= 1 for t in group if t["id"] in answers)
        b = blind[template]
        null = max(b["accuracy"], b.get("position_accuracy", 0.0), b.get("constant_accuracy", 0.0),
                   b.get("chance") or 0.0, 0.5 / len(group))
        p = min(1.0, binomial_p_greater(int(hits), len(group), null) * max(1, len(groups)))
        out["templates"][template] = {"n": len(group), "accuracy": hits / len(group), "null_rate": null, "p_value": p,
                                      "flagged": bool(hits / len(group) > null and p < 0.05)}
    return out


def cmd_report(args) -> int:
    p = paths(args.out)
    tasks = trial(release_tasks(args.out), args.limit)
    ids = [t["id"] for t in tasks]
    templates = [t["template"] for t in tasks]
    clusters = [t["experiment_id"] for t in tasks]
    n = args.bootstrap
    obs = ex13.observations(p["runs"], tasks)
    masks = discriminating_masks(tasks)
    curve = ex13.classical_answers(tasks, obs)
    reference = {
        "blind baseline (answers learned from the other answers)":
            {t: v["accuracy"] for t, v in blind_baseline(tasks).items()},
        "curve fitting (all families, AIC)":
            ex13.score_answers(tasks, curve)["templates"]}
    reference = {name: {t: (v["accuracy"] if isinstance(v, dict) else v) for t, v in r.items()}
                 for name, r in reference.items()}
    family = [t for t in tasks if t["template"] == "law_family" and t.get("choices")]
    if family:  # what a random choice among the families scores (the blind baseline can fall below it)
        reference["chance (a random family)"] = {"law_family": float(np.mean([1 / len(t["choices"]) for t in family]))}
    for k, m in masks.items():
        reference["curve fitting (all families, AIC)"][k] = (
            float(np.mean([score(dict(t), curve[t["id"]]) for t, keep in zip(tasks, m) if keep and t["id"] in curve]))
            if m.any() else None)
    counts = {k: int(m.sum()) for k, m in masks.items()}
    report: Dict[str, Any] = {"discriminating_items": counts, "release": json.load(open(p["study"], encoding="utf-8")) if os.path.isfile(p["study"]) else {},
                              "items": len(tasks), "runs": len(set(clusters)), "reference": reference, "models": {}}
    models = sorted(d for d in os.listdir(p["models"])) if os.path.isdir(p["models"]) else []
    for name in models:
        model_dir = os.path.join(p["models"], name)
        info = json.load(open(os.path.join(model_dir, "model.json"), encoding="utf-8")) \
            if os.path.isfile(os.path.join(model_dir, "model.json")) else {"model": name}
        entry: Dict[str, Any] = {"model": info.get("model", name), "settings": info.get("settings"),
                                 "weights_revision": info.get("weights_revision"), "note": info.get("note"),
                                 "server": info.get("server"), "answered_by": info.get("conditions"), "conditions": {}}
        scores: Dict[str, np.ndarray] = {}
        for condition in ("blind", "data", "tool"):
            rows = merged(model_dir, condition)
            if not rows:
                continue
            answers = answers_of(rows)
            scores[condition] = scores_for(tasks, answers)
            mine = [r for r in rows if r["id"] in set(ids)]
            entry["conditions"][condition] = {
                "answered": sum(i in answers for i in ids), "n": len(ids),
                "answer_line": sum(bool(r.get("answer_line", True)) for r in mine),
                "cut": sum(r.get("stopped") == "length" for r in mine),
                "forced": sum(bool(r.get("forced")) for r in mine),
                "forced_answer_line": sum(bool(r.get("forced_answer_line")) for r in mine),
                "no_number": sum(r["template"] == "extrapolation" and not gives_number(r["answer"]) for r in mine),
                "distinct_replies": {t: len({r["reply"] for r in mine if r["template"] == t}) for t in TEMPLATES},
                "seconds": round(sum(r.get("seconds", 0) for r in rows), 1),
                "accuracy": interval(scores[condition], templates, clusters, n, masks)}
            if condition == "tool":
                entry["conditions"]["tool"].update(
                    code_runs=round(float(np.mean([r.get("code_runs", 0) for r in mine])), 2) if mine else 0.0,
                    with_code=sum(r.get("code_runs", 0) > 0 for r in mine),
                    after_ok_run=sum(any(e.get("status") == "ok" and not overwritten_data(e.get("code", ""))
                                         for e in r.get("executions", [])) for r in mine),
                    code_errors=sum(r.get("code_errors", 0) for r in mine),
                    made_up_data=sum(any(overwritten_data(e.get("code", "")) for e in r.get("executions", []))
                                     for r in mine),
                    code_refused=sum(r.get("code_refused", 0) for r in mine),
                    context_overflow=sum(bool(r.get("context_overflow")) for r in mine),
                    distinct_answers={t: len({r["answer"] for r in mine if r["template"] == t}) for t in TEMPLATES})
        if "blind" in scores and "data" in scores:
            entry["conditions"]["data_minus_blind"] = interval(scores["data"] - scores["blind"], templates, clusters, n,
                                                               masks)
        if "tool" in scores and "data" in scores:
            entry["conditions"]["tool_minus_data"] = interval(scores["tool"] - scores["data"], templates, clusters, n,
                                                              masks)
        repeat_rows = [r for r in merged(model_dir, "repeat") if r["id"] in set(ids)]
        if repeat_rows and "data" in scores:
            first = {r["id"]: r for r in merged(model_dir, "data")}
            both = [(first[r["id"]], r) for r in repeat_rows if r["id"] in first]
            entry["conditions"]["repeat"] = {
                "items": len(both),
                "same_answer": sum(a["answer"].strip() == b["answer"].strip() for a, b in both),
                "same_score": sum(float(a.get("score", 0)) == float(b.get("score", 0)) for a, b in both)}
        twin_rows = merged(model_dir, "twin")
        if twin_rows and "data" in scores:
            twin = trial(twin_tasks(args.out), args.limit)
            pairs = pair_tasks(tasks, twin, p["runs"], p["twin"])
            twin_answers = answers_of(twin_rows)
            twin_scores = {t["id"]: float(grade(t, twin_answers[t["id"]])) for t in twin if t["id"] in twin_answers}
            orig = dict(zip(ids, scores["data"]))
            clus = dict(zip(ids, clusters))
            try:
                gap = contamination_gap(orig, twin_scores, pairs, templates=dict(zip(ids, templates)), clusters=clus)
                entry["conditions"]["twin"] = {"pairs": gap.n_pairs, "original": gap.mean_original, "twin": gap.mean_twin,
                                               "gap": gap.gap, "ci": list(gap.ci), "p_value": gap.p_value,
                                               "by_template": {k: {"gap": v["gap"], "p_value": v["p_value"]}
                                                               for k, v in gap.by_template.items()}}
            except ValueError:
                pass
        view_rows = merged(model_dir, "view")
        if view_rows:
            entry["conditions"]["view"] = view_result(tasks, view_rows)
        ep_dir = os.path.join(model_dir, "episodes")
        if os.path.isdir(ep_dir):
            logs = []
            for f in sorted(os.listdir(ep_dir)):
                if f.endswith(".json"):
                    with open(os.path.join(ep_dir, f), encoding="utf-8") as fh:
                        logs.append(EpisodeLog.from_dict(json.load(fh)))
            if logs:
                entry["conditions"]["agent"] = summarize([diagnose_episode(log, law_alternatives(log)) for log in logs])
        report["models"][name] = entry
    with open(os.path.join(args.out, "report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, default=str)
    md = markdown(report)
    with open(os.path.join(args.out, "report.md"), "w", encoding="utf-8") as f:
        f.write(md)
    print(md)
    return 0


def markdown(report: Mapping[str, Any]) -> str:
    rel = report.get("release") or {}
    lines = ["# Real models on scidatasim's law-discovery release", "",
             f"{report['items']} questions about {report['runs']} runs"
             + (f" (SNR {', '.join(f'{x:g}' for x in rel.get('snr_db', []))} dB, {rel.get('replicates')} replicate(s), "
                f"built {rel.get('built', '?')} with scidatasim {rel.get('scidatasim', '?')})" if rel else "")
             + ". Accuracy in %, 95 % intervals resampling whole runs.", "",
             "## Accuracy", "",
             "*Discriminating* items are those a solver without the law cannot pass: formulas a polynomial "
             "fitted to the data does not reach, extrapolations that neither 0 nor the naive continuation "
             "reaches (private labels from example 13's reference solvers; "
             + ", ".join(f"{v} {k.split('_discriminating')[0]}" for k, v in (report.get("discriminating_items") or {}).items())
             + " items).", "",
             "| Solver | Condition | " + " | ".join(TEMPLATES) + " | all | formula, discriminating | "
             "extrapolation, discriminating |",
             "|---|---|" + "---|" * (len(TEMPLATES) + 3)]
    if report["models"]:
        listed = ["Models and settings:"]
        for m in report["models"].values():
            groups: Dict[str, List[str]] = {}
            for c, entries in (m.get("answered_by") or {"all conditions": [m]}).items():
                for e in entries:
                    rev = f" at {e['weights_revision'][:12]}" if e.get("weights_revision") else ""
                    text = f"{rev}: {json.dumps(e.get('settings') or {})}" + (f"; {e['note']}" if e.get("note") else "")
                    groups.setdefault(text, []).append(c)
            for text, names in groups.items():
                listed.append(f"- {m['model']} ({', '.join(names)}){text}")
        lines[4:4] = listed + [""]
    for name, r in report["reference"].items():
        cells = [f"{100 * r[t]:.1f}" if r.get(t) is not None else "" for t in TEMPLATES]
        extra = [f"{100 * r[k]:.1f}" if r.get(k) is not None else "" for k in EXTRA]
        lines.append(f"| {name} | reference | " + " | ".join(cells) + " | | " + " | ".join(extra) + " |")
    for m in report["models"].values():
        for condition in ("blind", "data", "tool"):
            c = m["conditions"].get(condition)
            if c:
                a = c["accuracy"]
                lines.append(f"| {m['model']} | {condition} | " + " | ".join(fmt(a.get(t)) for t in TEMPLATES)
                             + f" | {fmt(a.get('all'))} | " + " | ".join(fmt(a.get(k)) for k in EXTRA) + " |")
        for key, label in (("data_minus_blind", "data − blind"), ("tool_minus_data", "tool − data")):
            d = m["conditions"].get(key)
            if d:
                lines.append(f"| {m['model']} | {label} | " + " | ".join(fmt(d.get(t)) for t in TEMPLATES)
                             + f" | {fmt(d.get('all'))} | " + " | ".join(fmt(d.get(k)) for k in EXTRA) + " |")
    fmt_rows = [(m["model"], c, m["conditions"][c]) for m in report["models"].values()
                for c in ("blind", "data", "tool") if c in m["conditions"]]
    if fmt_rows:
        lines += ["", "Replies: items answered (an item never asked scores 0 above); with an ANSWER line; cut at "
                  "the token limit; followed by a call for the final line (and how many of those gave it); extrapolation "
                  "questions answered without a number (scored 0); different replies per template (identical prompts "
                  "with greedy decoding give one reply: count it as one observation of the model).", "",
                  "| Model | Condition | Answered | ANSWER line | Cut | Final-line call (gave it) | No number | Different replies |",
                  "|---|---|---|---|---|---|---|---|"]
        for name, c, v in fmt_rows:
            lines.append(f"| {name} | {c} | {v.get('answered', v['n'])} of {v['n']} | {v.get('answer_line', '')} | "
                         f"{v.get('cut', '')} | "
                         f"{v.get('forced', '')} ({v.get('forced_answer_line', '')}) | {v.get('no_number', '')} | "
                         + ", ".join(f"{t} {k}" for t, k in (v.get("distinct_replies") or {}).items()) + " |")
    tools = [(m["model"], m["conditions"]["tool"]) for m in report["models"].values() if "tool" in m["conditions"]]
    if tools:
        lines += ["", "Code use in the 'tool' condition. *Made up data*: items where the model's code assigned "
                  "its own values to x or y instead of using the measurements (such code is refused, and not run, "
                  "since this check was added). *Distinct answers*: different answers per template; one answer "
                  "for every item means the answers do not depend on the data.", "",
                  "| Model | Items | Answered with code | After a run that worked on the data | Code runs per item | "
                  "Runs that failed | Made up data | Refused | Context overflow | Distinct answers |",
                  "|---|---|---|---|---|---|---|---|---|---|"]
        for name, v in tools:
            distinct = ", ".join(f"{t} {k}" for t, k in (v.get("distinct_answers") or {}).items())
            lines.append(f"| {name} | {v['n']} | {v['with_code']} | {v.get('after_ok_run', '')} | {v['code_runs']:.2f} | {v['code_errors']} | "
                         f"{v.get('made_up_data', '')} | {v.get('code_refused', '')} | {v.get('context_overflow', '')} | "
                         f"{distinct} |")
    repeats = [(m["model"], m["conditions"]["repeat"]) for m in report["models"].values() if "repeat" in m["conditions"]]
    if repeats:
        lines += ["", "Repeatability: items asked a second time with the data prompt (same settings, another "
                  "session).", "", "| Model | Items | Same answer | Same score |", "|---|---|---|---|"]
        for name, v in repeats:
            lines.append(f"| {name} | {v['items']} | {v['same_answer']} | {v['same_score']} |")
    twin = [(m["model"], m["conditions"]["twin"]) for m in report["models"].values() if "twin" in m["conditions"]]
    if twin:
        lines += ["", "## Twin (never published): data on the release minus data on the twin", "",
                  "Nobody can have trained on either set, so the gap should be null.", "",
                  "| Model | Pairs | Release | Twin | Gap [95 %] | p |", "|---|---|---|---|---|---|"]
        for name, g in twin:
            lines.append(f"| {name} | {g['pairs']} | {100 * g['original']:.1f} | {100 * g['twin']:.1f} | "
                         f"{100 * g['gap']:+.1f} [{100 * g['ci'][0]:+.1f}, {100 * g['ci'][1]:+.1f}] | {g['p_value']:.3f} |")
    view = [(m["model"], m["conditions"]["view"]) for m in report["models"].values() if "view" in m["conditions"]]
    if view:
        lines += ["", "## The release without its evidence", "",
                  "| Model | Template | Accuracy | Null rate | p (Bonferroni) | |", "|---|---|---|---|---|---|"]
        for name, v in view:
            for t, r in sorted(v["templates"].items()):
                lines.append(f"| {name} | {t} | {100 * r['accuracy']:.1f} | {100 * r['null_rate']:.1f} | "
                             f"{r['p_value']:.3f} | {'FLAGGED' if r['flagged'] else ''} |")
    agents = [(m["model"], m["conditions"]["agent"]) for m in report["models"].values() if "agent" in m["conditions"]]
    if agents:
        names = sorted({f for _, a in agents for f in a["flags"]})
        lines += ["", "## Agent episodes (counterfactual laws, three experiments)", "",
                  "Flag rates over the episodes where each applies.", "",
                  "| Model | Episodes | Accuracy | Experiments | " + " | ".join(names) + " |",
                  "|---|---|---|---|" + "---|" * len(names)]
        for name, a in agents:
            cells = [f"{a['flags'][f]['rate']:.2f} ({a['flags'][f]['applicable']})" if f in a["flags"] else ""
                     for f in names]
            lines.append(f"| {name} | {a['episodes']} | {100 * a['accuracy']:.1f} | {a['mean_experiments']:.1f} | "
                         + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------- export
def _sha256(path: str) -> str:
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _checksums(root: str) -> None:
    rows = []
    for dirpath, _, files in os.walk(root):
        for name in sorted(files):
            path = os.path.join(dirpath, name)
            if os.path.abspath(path) != os.path.abspath(os.path.join(root, "SHA256SUMS")):
                rows.append(f"{_sha256(path)}  {os.path.relpath(path, root).replace(os.sep, '/')}")
    with open(os.path.join(root, "SHA256SUMS"), "w", encoding="utf-8") as f:
        f.write("\n".join(sorted(rows, key=lambda r: r.split("  ", 1)[1])) + "\n")


def _models_md(report: Mapping[str, Any]) -> str:
    lines = []
    for m in report.get("models", {}).values():
        rev = f" (weights `{m['weights_revision']}`)" if m.get("weights_revision") else ""
        lines.append(f"- {m['model']}{rev}; settings `{json.dumps(m.get('settings') or {})}`"
                     + (f"; {m['note']}" if m.get("note") else ""))
    return "\n".join(lines) or "- (no model answers yet)"


def cmd_export(args) -> int:
    """Split a finished study into ``public/`` (to publish now) and ``private/`` (to archive with
    restricted access until the release is retired), each with a card and checksums. The public
    part is audited for leaks against the private runs and must share no file with the private one."""
    import shutil
    from scidatasim.audit import audit_export
    p = paths(args.out)
    for need in (p["public"], p["key"], os.path.join(args.out, "report.json")):
        if not os.path.exists(need):
            raise SystemExit(f"missing {need}: build, run and report first")
    if os.path.exists(args.to) and os.listdir(args.to):
        raise SystemExit(f"{args.to} is not empty")
    report = json.load(open(os.path.join(args.out, "report.json"), encoding="utf-8"))
    study = report.get("release") or {}
    pub, priv = os.path.join(args.to, "public"), os.path.join(args.to, "private")
    shutil.copytree(p["public"], os.path.join(pub, "release"))
    os.makedirs(os.path.join(pub, "results"))
    for name in ("report.md", "report.json"):
        shutil.copy2(os.path.join(args.out, name), os.path.join(pub, "results", name))
    shutil.copytree(p["private"], os.path.join(priv, "release-private"))
    if os.path.isdir(p["models"]):
        shutil.copytree(p["models"], os.path.join(priv, "models"))
    if os.path.isdir(os.path.join(args.out, "superseded")):  # answers replaced by a rerun, kept as a record
        shutil.copytree(os.path.join(args.out, "superseded"), os.path.join(priv, "superseded"))
    for name in ("study.json", "report.md", "report.json", "reruns.json"):
        if os.path.exists(os.path.join(args.out, name)):
            shutil.copy2(os.path.join(args.out, name), os.path.join(priv, name))
    made = (f"Built {study.get('built', '?')} with scidatasim {study.get('scidatasim', '?')}: "
            f"{report.get('runs')} runs, {report.get('items')} questions, SNR "
            f"{', '.join(f'{x:g}' for x in study.get('snr_db', []))} dB, {study.get('replicates')} replicate(s).")
    title = args.title or "Real language models on a hidden-law discovery release (scidatasim model study)"
    with open(os.path.join(pub, "README.md"), "w", encoding="utf-8") as f:
        f.write(f"""# {title}

A synthetic law-discovery release made by [Scientific Data Simulator](https://github.com/sandner-art/scientific-data-simulator) (`tools/model_study.py`), and the results of language models asked about it with and without the data, with a Python interpreter, and as agents. {made}

## Contents

- `release/`: the public release (data, figures, questions; answers withheld), with its own dataset card, Croissant metadata, a canary string (`CANARY.txt`) and checksums. Its leak audit passed.
- `results/report.md`, `results/report.json`: accuracy per question template with 95 % intervals over runs, the differences between conditions, the twin gap and the agents' process flags (`docs/reproduce/model_study.md` explains every column).

## Models

{_models_md(report)}

## What is withheld, and why

The answer key, the seeds, a fresh twin of the release that was never published, and the models' raw answers are archived separately with restricted access. As long as they are withheld the release remains a test: a model suspected of having been trained on it can be checked by answering both the release and the twin (a gap shows exposure). They will be published when the release is retired. Researchers who need them now can ask the author.

## Licence and citation

Data: CC BY 4.0. Model outputs in the results come from models under their own licences (see the model cards). Cite the dataset's DOI and scidatasim (`CITATION.cff` in its repository).
""")
    with open(os.path.join(priv, "README.md"), "w", encoding="utf-8") as f:
        f.write(f"""# {title}: withheld part (restricted access)

The answer key, seeds and canary (`release-private/release.json`), the release's fresh twin (`release-private/twin/`), the leak audit, and every model answer, call log and agent episode (`models/`; `superseded/` holds answers replaced by a rerun). {made}

Do not publish until the public release is retired: these files contain the answers, and the twin is what makes later contamination tests possible. Reproduce the report with `python tools/model_study.py report --out <a folder holding release/ = release-private's parent layout>` or check single items against `release-private/answer_key.jsonl`.

## Models

{_models_md(report)}
""")
    # the public figures and tables are made from the private runs, so those are shared by design;
    # what must not reach public/ is anything that exists only to be withheld
    public_hashes = {}
    for dirpath, _, files in os.walk(pub):
        for name in files:
            public_hashes[_sha256(os.path.join(dirpath, name))] = os.path.relpath(os.path.join(dirpath, name), pub)
    withheld = [os.path.join(priv, "release-private", n) for n in ("answer_key.jsonl", "release.json", "audit.json")]
    for sub_dir in (os.path.join(priv, "release-private", "twin"), os.path.join(priv, "models"),
                    os.path.join(priv, "superseded")):
        for dirpath, _, files in os.walk(sub_dir):
            withheld += [os.path.join(dirpath, n) for n in files]
    shared = sorted(public_hashes[h] for h in {_sha256(f) for f in withheld if os.path.isfile(f)} if h in public_hashes)
    audit = audit_export(pub, private=p["runs"])
    with open(os.path.join(priv, "export_audit.json"), "w", encoding="utf-8") as f:
        json.dump(audit.to_dict(), f, indent=2, default=str)
    if shared or not audit.ok:
        shutil.rmtree(os.path.join(args.to, "public"))
        raise SystemExit("export refused: " + (f"public files also in the private part: {shared}; " if shared else "")
                         + ("" if audit.ok else "the leak audit of public/ failed (private/export_audit.json)"))
    _checksums(pub)
    _checksums(priv)
    print(f"public:  {pub} (publish; leak audit PASS)\nprivate: {priv} (archive with restricted access)")
    return 0


# ---------------------------------------------------------------------------- cli
def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)

    b = sub.add_parser("build", help="build the release (secret seeds, a private twin)")
    b.add_argument("--out", required=True)
    b.add_argument("--snr-db", type=float, nargs="+", default=[40, 20])
    b.add_argument("--replicates", type=int, default=3)
    b.add_argument("--name", default="sds-law-discovery-study")
    b.add_argument("--version", default="1.0.0")
    b.add_argument("--no-twin", action="store_true")
    b.add_argument("--force", action="store_true", help="build again (new seeds) over an existing release")
    b.set_defaults(func=cmd_build)

    r = sub.add_parser("run", help="ask one model; resumable; --shard I/N splits the items")
    r.add_argument("--out", required=True)
    r.add_argument("--model-name", required=True, help="model and version as it should be cited")
    r.add_argument("--conditions", nargs="+", default=["blind", "data", "twin", "agent"], choices=CONDITIONS)
    r.add_argument("--backend", choices=["openai", "ollama"], default="openai")
    r.add_argument("--openai-url", default="http://127.0.0.1:8000/v1")
    r.add_argument("--ollama-url", default="http://127.0.0.1:11434")
    r.add_argument("--served-model", help="name the server knows the model by (default: --model-name)")
    r.add_argument("--api-key-env", help="environment variable holding an API key (never recorded)")
    r.add_argument("--client", metavar="MODULE:FUNCTION", help="a Python function prompt -> text instead of a server")
    r.add_argument("--weights-revision", help="the weights' revision (e.g. the Hugging Face commit), recorded")
    r.add_argument("--note", help="free text recorded with the model (machine, engine, dtype)")
    r.add_argument("--temperature", type=float, default=0.0)
    r.add_argument("--top-p", type=float, default=None)
    r.add_argument("--max-tokens", type=int, default=8192,
                   help="per reply; small models reason at length over 40 points (2048 cut most of Qwen3-4B's)")
    r.add_argument("--no-force-answer", action="store_true",
                   help="do not follow a reply without an ANSWER line with a short call for the final line")
    r.add_argument("--num-ctx", type=int, default=None, help="Ollama context length")
    r.add_argument("--seed", type=int, default=0)
    r.add_argument("--shard", default=None, help="I/N: this process's part of the items")
    r.add_argument("--limit", type=int, default=0, help="only the first N questions (a trial)")
    r.add_argument("--episodes", type=int, default=24)
    r.add_argument("--first-seed", type=int, default=1000, help="episode seeds first-seed ... (the same for every model)")
    r.add_argument("--batch-size", type=int, default=10, help="questions per call in the 'view' condition")
    r.add_argument("--max-view-chars", type=int, default=60000)
    r.add_argument("--allow-code-execution", action="store_true",
                   help="needed for the 'tool' condition: the model's code runs on this machine")
    r.add_argument("--code-runs", type=int, default=4, help="code runs per question in the 'tool' condition")
    r.add_argument("--code-timeout", type=int, default=30, help="seconds per code run")
    r.add_argument("--repeat-items", type=int, default=REPEAT_ITEMS,
                   help="items asked again with the data prompt in the 'repeat' condition")
    r.add_argument("--verbose", action="store_true")
    r.set_defaults(func=cmd_run)

    q = sub.add_parser("report", help="all models and conditions, with intervals over runs")
    q.add_argument("--out", required=True)
    q.add_argument("--bootstrap", type=int, default=2000)
    q.add_argument("--limit", type=int, default=0, help="only the first N questions (as in a trial run)")
    q.set_defaults(func=cmd_report)

    e = sub.add_parser("export", help="split the study into public/ (to publish) and private/ (to archive)")
    e.add_argument("--out", required=True)
    e.add_argument("--to", required=True, help="an empty or new folder")
    e.add_argument("--title", default=None)
    e.set_defaults(func=cmd_export)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
