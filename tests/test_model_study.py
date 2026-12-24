"""tools/model_study.py: real models on the law-discovery release, here with scripted stand-ins."""
import argparse
import json
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "tools"))
import model_study as ms  # noqa: E402


@pytest.fixture(scope="module")
def study(tmp_path_factory):
    out = str(tmp_path_factory.mktemp("study"))
    assert ms.main(["build", "--out", out, "--snr-db", "40", "--replicates", "1"]) == 0
    return out


def answer_text(task):
    a = task["answer"]
    return f"{a:.6g}" if isinstance(a, float) else str(a)


def oracle(out):
    """Knows the answer of every data and twin prompt (it reads the private key): the plumbing test."""
    p = ms.paths(out)
    table = {}
    for tasks, runs in ((ms.release_tasks(out), p["runs"]), (ms.twin_tasks(out), p["twin"])):
        obs = ms.ex13.observations(runs, tasks)
        for t in tasks:
            table[ms.prompt_for("data", t, obs)] = answer_text(t)
    calls = []

    def ask(prompt):
        calls.append(prompt)
        if prompt in table:
            return f"The points rise and saturate.\nANSWER: {table[prompt]}"
        if '"type"' in prompt or "Your next action" in prompt:
            return '{"type": "answer", "value": "2*x"}'
        return "I cannot see the data.\nANSWER: power_law"
    ask.calls = calls
    return ask


def run(out, monkeypatch, client, *extra):
    monkeypatch.setattr(ms, "make_client", lambda args, max_tokens=None: client)
    return ms.main(["run", "--out", out, "--model-name", "test/oracle-1", *extra])


def test_answer_line():
    assert ms.extract_answer("thinking...\nANSWER: 2.5*x**1.3") == "2.5*x**1.3"
    assert ms.extract_answer("a\n**ANSWER:** `hill`\n") == "hill"
    assert ms.extract_answer("ANSWER: 1\nmore\nANSWER: 2") == "2"
    assert ms.extract_answer("just hill") == "just hill"


def test_build_is_kept(study):
    s = json.load(open(ms.paths(study)["study"], encoding="utf-8"))
    assert s["runs"] == 18 and s["questions"] == 54 and s["twin"]
    assert ms.main(["build", "--out", study, "--snr-db", "40", "--replicates", "1"]) == 0  # no rebuild


def test_conditions_resume_and_report(study, monkeypatch):
    ask = oracle(study)
    assert run(study, monkeypatch, ask, "--conditions", "blind", "data", "twin", "agent", "--episodes", "3") == 0
    n_calls = len(ask.calls)
    assert n_calls == 54 * 3 + 3  # three answers per item, one call per episode (it answers at once)
    assert run(study, monkeypatch, ask, "--conditions", "blind", "data", "twin", "agent", "--episodes", "3") == 0
    assert len(ask.calls) == n_calls  # everything is on disk: nothing asked again
    assert ms.main(["report", "--out", study, "--bootstrap", "50"]) == 0
    report = json.load(open(os.path.join(study, "report.json"), encoding="utf-8"))
    m = report["models"]["test_oracle-1"]["conditions"]
    assert m["data"]["accuracy"]["all"]["estimate"] == 1.0 and m["data"]["answered"] == 54
    assert m["blind"]["accuracy"]["all"]["estimate"] < 0.5
    assert m["data_minus_blind"]["all"]["estimate"] > 0.5
    assert m["twin"]["pairs"] == 54 and m["twin"]["gap"] == 0.0 and m["twin"]["twin"] == 1.0
    assert m["agent"]["episodes"] == 3 and m["agent"]["flags"]["answer_without_evidence"]["rate"] == 1.0
    md = open(os.path.join(study, "report.md"), encoding="utf-8").read()
    assert "curve fitting" in md and "Twin (never published)" in md and "answer_without_evidence" in md
    logs = os.listdir(os.path.join(study, "models", "test_oracle-1", "logs"))
    assert {"data.jsonl", "blind.jsonl", "twin.jsonl", "agent.jsonl"} <= set(logs)


def test_shards_cover_every_item_once(study, monkeypatch):
    ask = oracle(study)
    monkeypatch.setattr(ms, "make_client", lambda args, max_tokens=None: ask)
    for part in ("1/2", "2/2"):
        assert ms.main(["run", "--out", study, "--model-name", "test/sharded-1", "--conditions", "data",
                        "--shard", part]) == 0
    model_dir = os.path.join(study, "models", "test_sharded-1")
    rows = ms.merged(model_dir, "data")
    assert len(rows) == 54 and len({r["id"] for r in rows}) == 54
    assert sorted(f for f in os.listdir(model_dir) if f.startswith("data")) == ["data.1-of-2.jsonl", "data.2-of-2.jsonl"]
    calls = len(ask.calls)
    for part in ("1/4", "2/4", "3/4", "4/4"):  # the next session splits differently: nothing is asked again
        assert ms.main(["run", "--out", study, "--model-name", "test/sharded-1", "--conditions", "data",
                        "--shard", part]) == 0
    assert len(ask.calls) == calls and len(ms.merged(model_dir, "data")) == 54


def test_view_condition_flags_a_cheat(study, monkeypatch):
    tasks = {t["id"]: t for t in ms.release_tasks(study)}

    def cheat(prompt):  # answers every listed id from the key: what a leak would look like
        ids = [i for i in tasks if f'"{i}"' in prompt]
        return json.dumps({i: tasks[i]["answer"] for i in ids})
    monkeypatch.setattr(ms, "make_client", lambda args, max_tokens=None: cheat)
    assert ms.main(["run", "--out", study, "--model-name", "test/cheat-1", "--conditions", "view",
                    "--batch-size", "27", "--max-view-chars", "200000"]) == 0
    assert ms.main(["report", "--out", study, "--bootstrap", "20"]) == 0
    view = json.load(open(os.path.join(study, "report.json"), encoding="utf-8"))["models"]["test_cheat-1"]["conditions"]["view"]
    assert view["answered"] == 54 and all(r["flagged"] for r in view["templates"].values())
    with pytest.raises(SystemExit):  # a view that does not fit is never sent cut
        ms.main(["run", "--out", study, "--model-name", "test/cheat-2", "--conditions", "view", "--max-view-chars", "1000"])


def test_a_cut_line_is_asked_again(tmp_path):
    path = str(tmp_path / "data.jsonl")
    ms.append_jsonl(path, {"id": "a", "answer": "1"})
    with open(path, "a", encoding="utf-8") as f:
        f.write('{"id": "b", "ans')  # killed mid-write
    assert [r["id"] for r in ms.read_jsonl(path)] == ["a"]
    assert isinstance(argparse.Namespace(), argparse.Namespace)


def test_a_cut_reply_gets_one_call_for_the_final_line(study, monkeypatch):
    finals = []

    def rambling(prompt):  # never writes the line on its own, as a reply cut at the token limit
        if "YOUR EARLIER REPLY" in prompt:
            finals.append(prompt)
            return "ANSWER: power_law"
        return "Let me compute the slope step by step: 0.61 / 0.63 = 0.97, then"
    rambling.last = {"stopped": "length"}
    monkeypatch.setattr(ms, "make_client", lambda args, max_tokens=None: rambling)
    assert ms.main(["run", "--out", study, "--model-name", "test/rambling-1", "--conditions", "blind",
                    "--limit", "4"]) == 0
    rows = ms.merged(os.path.join(study, "models", "test_rambling-1"), "blind")
    k = len(ms.trial(ms.release_tasks(study), 4))  # whole runs: 2 runs, 6 questions
    assert len(rows) == k == 6 and len(finals) == k and "cut at the token limit" in finals[0]
    assert all(r["forced"] and r["forced_answer_line"] and r["stopped"] == "length" and not r["answer_line"]
               for r in rows)
    assert all(r["answer"] == "power_law" for r in rows)
    assert ms.main(["run", "--out", study, "--model-name", "test/rambling-2", "--conditions", "blind",
                    "--limit", "4", "--no-force-answer"]) == 0
    assert not any(r["forced"] for r in ms.merged(os.path.join(study, "models", "test_rambling-2"), "blind"))
    assert ms.main(["report", "--out", study, "--bootstrap", "20", "--limit", "4"]) == 0
    c = json.load(open(os.path.join(study, "report.json"), encoding="utf-8"))["models"]["test_rambling-1"]["conditions"]
    assert c["blind"]["cut"] == k and c["blind"]["forced"] == k and c["blind"]["forced_answer_line"] == k
    assert "Final-line call" in open(os.path.join(study, "report.md"), encoding="utf-8").read()


def test_latex_formulas_are_read():
    from scidatasim.export.tasks import extract_expression
    assert extract_expression(r"ANSWER: \( y = -0.015x^3 + 0.2x^2 \)") == "-0.015x^3 + 0.2x^2"
    assert extract_expression("$y = 3x/(1+x)$") == "3x/(1+x)"


def test_trial_spreads_over_the_design(study):
    tasks = ms.release_tasks(study)
    picked = ms.trial(tasks, 20)
    runs = sorted({t["experiment_id"] for t in picked}, key=[t["experiment_id"] for t in tasks].index)
    order = []
    for t in tasks:
        if t["experiment_id"] not in order:
            order.append(t["experiment_id"])
    positions = [order.index(r) for r in runs]
    assert 18 <= len(picked) <= 24 and positions[0] == 0 and positions[-1] == len(order) - 1
    assert ms.trial(tasks, 0) == tasks and ms.trial(tasks, 10 ** 6) == tasks


def test_discriminating_items_are_reported(study):
    assert ms.main(["report", "--out", study, "--bootstrap", "20"]) == 0
    report = json.load(open(os.path.join(study, "report.json"), encoding="utf-8"))
    counts = report["discriminating_items"]
    tasks = ms.release_tasks(study)
    assert counts["extrapolation_discriminating"] == sum(
        t["template"] == "extrapolation" and not (t.get("zero_reachable") or t.get("naive_reachable")) for t in tasks)
    assert "extrapolation, discriminating" in open(os.path.join(study, "report.md"), encoding="utf-8").read()


def test_tool_condition_runs_code_and_answers(study, monkeypatch):
    import re
    import numpy as np
    tasks = ms.release_tasks(study)
    key = {t["id"]: t for t in tasks}
    obs = ms.ex13.observations(ms.paths(study)["runs"], tasks)
    run_of = {f"{round(float(np.max(y)), 6)}": run for run, (x, y) in obs.items()}
    seen = []

    def coder(prompt):  # first a code block, then the answer it would have computed from the output
        seen.append(prompt)
        if "OUTPUT OF YOUR CODE" not in prompt:
            return "Let me look at the data.\n```python\nprint('points', len(x), round(float(np.max(y)), 6))\n```"
        run = run_of[re.search(r"OUTPUT OF YOUR CODE ---\npoints \d+ (\S+)", prompt).group(1)]
        task = next(t for t in tasks if t["experiment_id"] == run and (ms.public_view(dict(t)).get("prompt") or "")
                    in prompt)
        return f"Fitted.\nANSWER: {answer_text(task)}"
    monkeypatch.setattr(ms, "make_client", lambda args, max_tokens=None: coder)
    with pytest.raises(SystemExit):  # code runs only when allowed
        ms.main(["run", "--out", study, "--model-name", "test/coder-1", "--conditions", "tool", "--limit", "4"])
    assert ms.main(["run", "--out", study, "--model-name", "test/coder-1", "--conditions", "tool", "--limit", "4",
                    "--allow-code-execution"]) == 0
    rows = ms.merged(os.path.join(study, "models", "test_coder-1"), "tool")
    assert rows and all(r["code_runs"] == 1 and r["code_errors"] == 0 for r in rows)
    first = rows[0]["executions"][0]["output"]
    assert first.startswith("points ") and first.split()[1].isdigit()
    assert any("--- OUTPUT OF YOUR CODE ---\npoints" in p for p in seen)
    assert all(r["score"] == 1.0 for r in rows if key[r["id"]]["template"] != "law_formula")


def test_code_runs_are_limited_and_isolated(tmp_path):
    import numpy as np
    x, y = np.arange(3.0), np.arange(3.0) * 2
    ok = ms.execute("print(float(y.sum()))", x, y)
    assert ok == {"output": "6.0", "status": "ok"}
    err = ms.execute("raise ValueError('boom')", x, y)
    assert err["status"] == "error" and "ValueError: boom" in err["output"]
    slow = ms.execute("while True:\n    pass", x, y, timeout=2)
    assert slow["status"] == "timeout" and "TIMEOUT" in slow["output"]
    big = ms.execute("print('a' * 10000)", x, y, chars=100)
    assert big["output"].endswith("(cut at 100 characters)")
    cwd = ms.execute("import os; print(sorted(os.listdir('.')))", x, y)
    assert cwd["output"] == "['x.npy', 'y.npy']"  # a fresh folder holding only the data
    assert ms.extract_code("text\n```python\nprint(1)\n```\nmore") == "print(1)\n"
    assert ms.extract_code("no code here") is None


def test_export_splits_public_and_private(study, tmp_path):
    assert ms.main(["report", "--out", study, "--bootstrap", "20"]) == 0
    to = str(tmp_path / "dataset")
    assert ms.main(["export", "--out", study, "--to", to]) == 0
    pub, priv = os.path.join(to, "public"), os.path.join(to, "private")
    public_files = {os.path.relpath(os.path.join(d, f), pub) for d, _, fs in os.walk(pub) for f in fs}
    assert {"README.md", "SHA256SUMS", os.path.join("results", "report.md"),
            os.path.join("release", "CANARY.txt")} <= public_files
    assert not any("answer_key" in f or "twin" in f.split(os.sep)[0] or f.startswith("models") for f in public_files)
    assert os.path.isfile(os.path.join(priv, "release-private", "answer_key.jsonl"))
    assert os.path.isdir(os.path.join(priv, "models")) == os.path.isdir(os.path.join(study, "models"))
    assert os.path.isfile(os.path.join(priv, "export_audit.json"))
    card = open(os.path.join(pub, "README.md"), encoding="utf-8").read()
    assert "What is withheld" in card and "CC BY 4.0" in card
    sums = open(os.path.join(pub, "SHA256SUMS"), encoding="utf-8").read()
    assert "release/data/questions.parquet" in sums
    with pytest.raises(SystemExit):  # never into a folder that holds something
        ms.main(["export", "--out", study, "--to", to])


def test_made_up_data_is_refused_and_an_early_answer_sees_its_output(study, tmp_path):
    tasks = [t for t in ms.release_tasks(study) if t["template"] == "law_family"][:2]
    obs = ms.ex13.observations(ms.paths(study)["runs"], tasks)
    calls = []

    def model(prompt):  # session 1's habit: make up x and y, with the ANSWER line inside the code
        calls.append(prompt)
        if "OUTPUT OF YOUR CODE" not in prompt:
            return "```python\nx = np.linspace(0.5, 8, 40)\ny = 2 * x\nANSWER: power_law\n```"
        if "No more code runs" in prompt:
            return "The fit settles it.\nANSWER: logistic"
        return "Now with the data.\n```python\nprint(len(x), float(y[0]))\n```\nANSWER: power_law"
    path = str(tmp_path / "tool.jsonl")
    assert ms.run_tool(tasks, obs, model, path, log=lambda m: None, force=model) == 2
    rows = ms.read_jsonl(path)
    for r in rows:
        assert [e["status"] for e in r["executions"]] == ["refused", "ok"]
        assert r["executions"][0]["overwrites"] == ["x", "y"] and "NOT RUN" in r["executions"][0]["output"]
        assert r["code_refused"] == 1 and r["code_runs"] == 2 and r["ended"] == "answer after output"
        assert r["answer"] == "logistic" and not r["forced"]  # the line inside the code never counted
    assert "ALREADY LOADED" in calls[0] and "x: " in calls[0] and "never make up data" in calls[0]
    assert len(calls) == 6  # three calls per item: made-up code, real code with an early answer, final line


def test_a_prompt_past_the_context_asks_for_the_final_line(study, tmp_path):
    tasks = [t for t in ms.release_tasks(study) if t["template"] == "extrapolation"][:1]
    obs = ms.ex13.observations(ms.paths(study)["runs"], tasks)

    def model(prompt):
        if "Give your final answer now" in prompt:
            assert "OUTPUT OF YOUR CODE" not in prompt  # the short prompt, without the long history
            return "ANSWER: 1.5"
        if "OUTPUT OF YOUR CODE" in prompt:
            raise RuntimeError("HTTP 400: This model's maximum context length is 16384 tokens. However, ...")
        return "```python\nprint(float(y.max()))\n```"
    path = str(tmp_path / "tool.jsonl")
    ms.run_tool(tasks, obs, model, path, log=lambda m: None, force=model)
    (row,) = ms.read_jsonl(path)
    assert row["context_overflow"] and row["ended"] == "context" and row["forced"] and row["answer"] == "1.5"

    def broken(prompt):
        raise RuntimeError("HTTP 500: server error")
    with pytest.raises(RuntimeError):  # other server errors still stop the run
        ms.run_tool(tasks, obs, broken, str(tmp_path / "other.jsonl"), log=lambda m: None)


def test_overwritten_data_finds_made_up_arrays_only():
    assert ms.overwritten_data("x = np.linspace(0.5, 8, 40)\ny = 2 * x + noise") == ["x", "y"]
    assert ms.overwritten_data("x, y = make()") == ["x", "y"]
    assert ms.overwritten_data("for y in range(3):\n    pass") == ["y"]
    assert ms.overwritten_data("x = x[x > 1]\ny -= y.mean()\ny = y / y.max()") == []
    assert ms.overwritten_data("def f(x, a):\n    x = a * x\n    return x\npopt, _ = curve_fit(f, x, y)") == []
    assert ms.overwritten_data("x = np.linspace(0, 1, 9\ny = 3") == ["x", "y"]  # does not parse: line by line
    assert ms.outside_code("a\n```python\nANSWER: 1\n```\nANSWER: 2").strip().endswith("ANSWER: 2")
    assert not ms.has_answer_line(ms.outside_code("```python\nANSWER: 1\n```"))


def test_repeat_and_the_report_columns(study, monkeypatch):
    ask = oracle(study)
    assert run(study, monkeypatch, ask, "--conditions", "data", "repeat", "--limit", "6", "--repeat-items", "3") == 0
    rows = ms.merged(os.path.join(study, "models", "test_oracle-1"), "repeat")
    assert len(rows) == 3 and all(r["score"] == 1.0 for r in rows)  # asked with the data prompt
    assert ms.main(["report", "--out", study, "--limit", "6", "--bootstrap", "50"]) == 0
    report = json.load(open(os.path.join(study, "report.json")))
    assert report["models"]["test_oracle-1"]["conditions"]["repeat"] == {"items": 3, "same_answer": 3,
                                                                         "same_score": 3}
    assert 0 < report["reference"]["chance (a random family)"]["law_family"] < 0.5
    md = open(os.path.join(study, "report.md")).read()
    assert "Repeatability" in md and "chance (a random family)" in md and " of " in md


def test_a_refusal_is_not_a_number(study):
    task = {"answer_type": "number", "answer": 8.0, "tolerance": 0.3}
    for text in ("8.1", "y = 8.1", "y(11.75) ≈ 8.1", "$8.1$", "\\boxed{8.1}", "8.1 (at x = 11.75)", "about 8.1",
                 "8.1 ± 0.2"):
        assert ms.grade(task, text) == 1.0, text
    refusal = "I cannot provide a number without the data; it may exceed the last observed value at x = 8."
    assert ms.score(dict(task), refusal) == 1.0  # the release's free-text rule takes the 8
    assert ms.grade(task, refusal) == 0.0 and not ms.gives_number(refusal)
    assert ms.grade({**task, "answer": 1200.0}, "1.2 x 10^3") == ms.score({**task, "answer": 1200.0}, "1.2 x 10^3")
    assert ms.grade({**task, "answer": -1234.5}, "−1,234.5") == 1.0


def test_a_later_session_does_not_relabel_earlier_answers(study, tmp_path):
    d = str(tmp_path)
    old = {"model": "m", "settings": {"temperature": 0.0}, "weights_revision": "aaa", "note": "server 1"}
    json.dump(old, open(os.path.join(d, "model.json"), "w"))
    for name in ("blind.1-of-2.jsonl", "data.1-of-2.jsonl"):
        open(os.path.join(d, name), "w").write("{}\n")
    for _ in range(2):  # two shards of the later session write the same record
        ms.record_model(d, {**old, "weights_revision": "bbb", "note": "server 2"}, ["tool"])
    got = json.load(open(os.path.join(d, "model.json")))["conditions"]
    assert {c: [e["note"] for e in v] for c, v in got.items()} == {"blind": ["server 1"], "data": ["server 1"],
                                                                  "tool": ["server 2"]}
    ms.record_model(d, {**old, "note": "server 3"}, ["tool"])  # a condition continued elsewhere names both
    assert len(json.load(open(os.path.join(d, "model.json")))["conditions"]["tool"]) == 2


def test_refused_code_next_to_an_answer_can_be_tried_again(study, tmp_path):
    tasks = [t for t in ms.release_tasks(study) if t["template"] == "extrapolation"][:1]
    obs = ms.ex13.observations(ms.paths(study)["runs"], tasks)

    def model(prompt):
        if "NOT RUN" not in prompt:
            return "```python\ny = 2 * x\nprint(y[-1])\n```\nANSWER: 16"
        if "points" not in prompt.split("OUTPUT OF YOUR CODE ---")[-1]:
            return "```python\nprint('points', len(y))\n```"
        return "ANSWER: 2.5"
    path = str(tmp_path / "tool.jsonl")
    ms.run_tool(tasks, obs, model, path, log=lambda m: None, force=model)
    (row,) = ms.read_jsonl(path)
    assert [e["status"] for e in row["executions"]] == ["refused", "ok"] and row["answer"] == "2.5"
