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
    monkeypatch.setattr(ms, "make_client", lambda args: client)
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
    monkeypatch.setattr(ms, "make_client", lambda args: ask)
    for part in ("1/2", "2/2"):
        assert ms.main(["run", "--out", study, "--model-name", "test/sharded-1", "--conditions", "data",
                        "--shard", part]) == 0
    model_dir = os.path.join(study, "models", "test_sharded-1")
    rows = ms.merged(model_dir, "data")
    assert len(rows) == 54 and len({r["id"] for r in rows}) == 54
    assert sorted(f for f in os.listdir(model_dir) if f.startswith("data")) == ["data.1-of-2.jsonl", "data.2-of-2.jsonl"]


def test_view_condition_flags_a_cheat(study, monkeypatch):
    tasks = {t["id"]: t for t in ms.release_tasks(study)}

    def cheat(prompt):  # answers every listed id from the key: what a leak would look like
        ids = [i for i in tasks if f'"{i}"' in prompt]
        return json.dumps({i: tasks[i]["answer"] for i in ids})
    monkeypatch.setattr(ms, "make_client", lambda args: cheat)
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
