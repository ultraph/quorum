"""Duel / council modes: pure logic and the whole resumable flow with fake
models (no real model calls). Run: python -m unittest test_council -v"""
import asyncio
import json
import os
import random
import re
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import council
import quorum as q
import webapp


class LogicTests(unittest.TestCase):
    def test_labels_are_a_permutation(self):
        labels = council.assign_labels(council.AUTHORS["council"], random.Random(1))
        self.assertEqual(sorted(labels.values()), list("ABCDE"))

    def test_blind_block_excludes_own_answer(self):
        labels = {"claude": "B", "codex": "A", "deepseek": "C"}
        block, shown = council.blind_block({"claude": "c", "codex": "x", "deepseek": "d"}, labels, exclude="claude")
        self.assertEqual(shown, ["A", "C"])
        self.assertNotIn("ANSWER B", block)
        self.assertLess(block.index("ANSWER A"), block.index("ANSWER C"))

    def test_parse_winner_takes_last_valid(self):
        self.assertEqual(council.parse_winner("x\nWINNER: A\n...\n**WINNER: B**", {"A", "B"}), "B")
        self.assertIsNone(council.parse_winner("WINNER: C", {"A", "B"}))
        self.assertIsNone(council.parse_winner("no verdict", {"A", "B"}))

    def test_parse_review_requires_exact_labels(self):
        text = "...\nRANKING: C > A > D\nSCORES: A=7, C=9, D=4"
        self.assertEqual(council.parse_review(text, ["A", "C", "D"]),
                         {"ranking": ["C", "A", "D"], "scores": {"A": 7.0, "C": 9.0, "D": 4.0}})
        self.assertIsNone(council.parse_review(text, ["A", "C", "D", "E"]))
        self.assertIsNone(council.parse_review("RANKING: C > A", ["A", "C", "D"]))

    def test_aggregate_normalizes_unequal_votes(self):
        reviews = {"r1": {"ranking": ["A", "B", "C"], "scores": {}},
                   "r2": {"ranking": ["B", "A"], "scores": {}}}
        rows = council.aggregate(reviews, ["A", "B", "C"])
        self.assertEqual([(r["label"], r["borda"]) for r in rows], [("B", 0.75), ("A", 0.5), ("C", 0.0)])
        self.assertEqual(rows[2]["votes"], 1)

    def test_aggregate_tie_broken_by_mean_score(self):
        reviews = {"r1": {"ranking": ["A", "B"], "scores": {"A": 6, "B": 9}},
                   "r2": {"ranking": ["B", "A"], "scores": {"A": 6, "B": 8}}}
        self.assertEqual([r["label"] for r in council.aggregate(reviews, ["A", "B"])], ["B", "A"])

    def test_synthesizer_never_the_winner(self):
        self.assertEqual(council.synthesizer("claude", ["claude", "codex"]), "codex")
        self.assertEqual(council.synthesizer("codex", ["codex", "claude"]), "claude")
        # Council: Claude regardless of ranking, Codex when Claude won.
        self.assertEqual(council.synthesizer("grok", ["grok", "deepseek", "claude"], "council"), "claude")
        self.assertEqual(council.synthesizer("codex", ["codex", "gemini", "deepseek", "claude"], "council"), "claude")
        self.assertEqual(council.synthesizer("claude", ["claude", "deepseek"], "council"), "codex")

def fake_config(gemini_cli=True):
    return q.Config(panel=[
        q.Model(name="claude", provider="anthropic", model="claude-opus-5-5", auth="cli"),
        q.Model(name="gpt", provider="openai", model="gpt-6.1-sol", auth="cli"),
        q.Model(name="deepseek-pro", provider="deepseek", model="deepseek-v4-pro", api_key="x"),
        q.Model(name="gemini", provider="gemini", model="gemini-4-hydrogen-high",
                auth="cli" if gemini_cli else "manual"),
    ])


def fake_run_model(m, prompt, web=False):
    """Deterministic stand-in: authors answer, judges prefer the first label."""
    m.tokens_in, m.tokens_out = 1000, 500
    if "impartial judge" in prompt:
        m.answer = "comparison\nWINNER: A"
    elif "blind peer reviewer" in prompt:
        shown = re.findall(r"=== ANSWER ([A-Z]) ===", prompt)
        m.answer = "review\nRANKING: " + " > ".join(shown) + "\nSCORES: " + ", ".join(f"{x}=7" for x in shown)
    elif "FINAL answer" in prompt:
        m.answer = f"final by {m.name}"
    elif "critic whose job is to disagree" in prompt:
        m.answer = f"revised by {m.name}"
    else:
        m.answer = f"answer by {m.name}"
    return m


class Req:
    def __init__(self, body):
        self.body = body

    async def json(self):
        return self.body


class FlowTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.env = patch.dict(os.environ, {"QUORUM_RUNS_DIR": self.tmp.name})
        self.env.start()
        self.gemini_cli = True
        self.patches = [patch.object(q, "load_config", lambda: fake_config(self.gemini_cli)),
                        patch.object(q, "run_model", side_effect=fake_run_model)]
        self.calls = self.patches[1].start()
        self.patches[0].start()

    def tearDown(self):
        for p in self.patches:
            p.stop()
        self.env.stop()
        self.tmp.cleanup()

    def new_run(self, mode, judge="deepseek"):
        run = webapp.runs.new("Стоит ли X?", "", "")
        run.update(mode=mode, web=True, judge=judge, attachments=[], results={}, skipped=[],
                   requested=[], pending=[])
        webapp.LIVE[run["id"]] = run
        return run

    async def manual(self, run, body):
        resp = await webapp.api_manual(run["id"], Req(body))
        await asyncio.gather(*list(webapp.TASKS))
        return resp.status_code, json.loads(resp.body)

    def test_duel_deepseek_then_optional_critic(self):
        async def go():
            run = self.new_run("duel")
            await webapp._execute_council(run)
            self.assertEqual(run["status"], "waiting")  # optional Grok critic
            self.assertTrue(run["ok"])
            winner = {v: k for k, v in run["labels"].items()}["A"]
            synth = run["synth_model"]
            self.assertNotEqual(winner, synth)
            self.assertEqual(run["results"]["synth"]["answer"],
                             f"final by {'claude' if synth == 'claude' else 'gpt'}")
            code, _ = await self.manual(run, {"key": "critic", "text": "критика"})
            self.assertEqual(code, 200)
            run = webapp.runs.load(run["id"])
            self.assertEqual(run["status"], "waiting")  # «учесть критику» offered
            code, _ = await self.manual(run, {"key": "apply", "go": True})
            run = webapp.runs.load(run["id"])
            self.assertEqual(run["status"], "done")
            self.assertTrue(run["results"]["apply"]["answer"].startswith("revised by"))
        asyncio.run(go())

    def test_duel_gemini_judge_validates_paste(self):
        self.gemini_cli = False  # Gemini connected as «вручную»
        async def go():
            run = self.new_run("duel", judge="gemini")
            await webapp._execute_council(run)
            self.assertEqual(run["status"], "waiting")
            self.assertIn("judge", run["pending"])
            code, data = await self.manual(run, {"key": "judge", "text": "без вердикта"})
            self.assertEqual(code, 400)
            code, _ = await self.manual(run, {"key": "judge", "text": "ok\nWINNER: B"})
            self.assertEqual(code, 200)
            run = webapp.runs.load(run["id"])
            self.assertTrue(run["final_done"])
            self.assertEqual(run["ranking"][0]["label"], "B")
        asyncio.run(go())

    def test_duel_gemini_subscription_judges_automatically(self):
        async def go():
            run = self.new_run("duel", judge="gemini")
            await webapp._execute_council(run)
            self.assertNotIn("judge", run["pending"])
            self.assertEqual(run["results"]["judge"]["provider"], "gemini")
            self.assertTrue(run["final_done"])
        asyncio.run(go())

    def test_council_gemini_subscription_is_automatic(self):
        async def go():
            run = self.new_run("council")
            await webapp._execute_council(run)
            self.assertEqual(run["pending"], ["author:grok"])
            self.assertEqual(run["results"]["author:gemini"]["answer"], "answer by gemini")
            await self.manual(run, {"key": "author:grok", "text": "answer by grok"})
            run = webapp.runs.load(run["id"])
            self.assertEqual(len(run["ranking"]), 5)
        asyncio.run(go())

    def test_council_deepseek_flash_authors_with_web_pro_reviews(self):
        base = fake_config(True)
        flash = q.Model(name="deepseek-flash", provider="deepseek", model="deepseek-flash", api_key="x")
        cfg = q.Config(panel=base.panel + [flash])

        async def go():
            with patch.object(q, "load_config", lambda: cfg):
                run = self.new_run("council")
                await webapp._execute_council(run)
                await self.manual(run, {"key": "author:grok", "text": "answer by grok"})
            calls = [(c.args[0].name, c.args[1], c.args[2]) for c in self.calls.call_args_list]
            author = [(n, w) for n, p, w in calls if n.startswith("deepseek") and "independent experts" in p]
            self.assertEqual(author, [("deepseek-flash", True)])
            reviewers = {n for n, p, w in calls if "blind peer reviewer" in p}
            self.assertIn("deepseek-pro", reviewers)
            self.assertNotIn("deepseek-flash", reviewers)
            ds_prompt = next(p for n, p, w in calls if n == "deepseek-flash")
            self.assertIn("previous year", ds_prompt)
        asyncio.run(go())

    def test_deepseek_web_tools_only_on_flash(self):
        sent = []

        def fake_http(url, body, headers):
            sent.append(body)
            return {"choices": [{"message": {"content": "ok", "annotations": [
                {"type": "url_citation", "url_citation": {"url": "https://a.org/x", "title": "A"}},
                {"type": "url_citation", "url_citation": {"url": "https://a.org/x", "title": "A"}}]}}],
                "usage": {}}
        with patch.object(q, "_http_json", fake_http):
            for model in ("deepseek-flash", "deepseek-v4-pro"):
                q._api_openai_compatible(q.Model(name="d", provider="deepseek", model=model, api_key="x"),
                                         "hi", "https://api.deepseek.com", web_tools=True)
        self.assertEqual([t["type"] for t in sent[0]["tools"]], ["deepseek_web_search", "deepseek_read_url"])
        self.assertNotIn("tools", sent[1])
        with patch.object(q, "_http_json", fake_http):
            text = q._api_openai_compatible(q.Model(name="d", provider="deepseek", model="deepseek-flash",
                                                    api_key="x"), "hi", "https://api.deepseek.com", True)
        self.assertEqual(text, "ok\n\nИсточники:\n- A — https://a.org/x")

    def test_council_manual_authors_and_no_self_review(self):
        self.gemini_cli = False
        async def go():
            run = self.new_run("council")
            await webapp._execute_council(run)
            self.assertEqual(run["status"], "waiting")
            self.assertEqual(sorted(run["pending"]), ["author:gemini", "author:grok"])
            await self.manual(run, {"key": "author:grok", "text": "answer by grok"})
            run = webapp.runs.load(run["id"])
            self.assertEqual(run["status"], "waiting")  # Gemini still missing
            await self.manual(run, {"key": "author:gemini", "skip": True})
            run = webapp.runs.load(run["id"])
            self.assertIn("ranking", run)
            for call in self.calls.call_args_list:
                m, prompt = call.args[0], call.args[1]
                if "blind peer reviewer" in prompt:
                    own = run["labels"][{"claude": "claude", "gpt": "codex", "deepseek-pro": "deepseek"}[m.name]]
                    self.assertNotIn(f"=== ANSWER {own} ===", prompt)
                    self.assertEqual(len(re.findall(r"=== ANSWER", prompt)), 3)  # 4 answers − own
            winner = run["ranking"][0]["who"]
            self.assertNotEqual(council.NAMES[run["synth_model"]], winner)
            await self.manual(run, {"key": "critic", "skip": True})
            run = webapp.runs.load(run["id"])
            self.assertEqual(run["status"], "done")
            self.assertTrue(run["ok"])
        asyncio.run(go())

    def test_failed_author_is_retried_alone(self):
        def flaky(m, prompt, web=False):
            if m.name == "gpt" and not flaky.failed:
                flaky.failed = True
                m.error = "boom"
                return m
            return fake_run_model(m, prompt, web)
        flaky.failed = False
        self.calls.side_effect = flaky

        async def go():
            run = self.new_run("duel")
            await webapp._execute_council(run)
            self.assertEqual((run["status"], run["ok"]), ("done", False))
            before = self.calls.call_count
            code, data = await self.manual(run, {"retry": True})
            self.assertEqual((code, data["started"]), (200, True))
            run = webapp.runs.load(run["id"])
            self.assertTrue(run["final_done"])
            names = [c.args[0].name for c in self.calls.call_args_list[before:]]
            self.assertEqual(names[0], "gpt")  # Claude's answer was not recomputed
            self.assertNotIn("claude", names[:1])
        asyncio.run(go())


class AgyTests(unittest.TestCase):
    """`agy -p` output parsing; subprocess is faked, nothing is launched."""
    def run_agy(self, payload, prompt="hi", web=False):
        m = q.Model(name="gemini", provider="gemini", model="gemini-4-hydrogen-high", auth="cli")
        seen = {}

        def fake_run(cmd, **kw):
            seen["cmd"], seen["cwd"] = cmd, kw.get("cwd")
            seen["file"] = os.path.exists(os.path.join(kw["cwd"], "task.md"))
            return SimpleNamespace(stdout=json.dumps(payload), stderr="", returncode=0)
        with patch.object(q, "_bin_ok", return_value=True), patch.object(q.subprocess, "run", fake_run):
            answer = q._cli_agy(m, prompt, web)
        return answer, m, seen

    def test_answer_and_usage(self):
        answer, m, seen = self.run_agy({"status": "SUCCESS", "response": " ok \n",
                                        "usage": {"input_tokens": 10, "cache_read_tokens": 5, "output_tokens": 3}})
        self.assertEqual((answer, m.tokens_in, m.tokens_out), ("ok", 15, 3))
        self.assertIn("--sandbox", seen["cmd"])
        self.assertTrue(seen["cmd"][-1].startswith("--print=hi"))
        self.assertFalse(seen["file"])

    def test_empty_answer_is_an_error(self):
        with self.assertRaisesRegex(RuntimeError, "пустой ответ.*command"):
            self.run_agy({"status": "SUCCESS", "response": "", "denied_actions": [{"action": "command"}]})

    def test_long_prompt_goes_through_a_file(self):
        _, _, seen = self.run_agy({"status": "SUCCESS", "response": "ok"}, prompt="я" * 60_000)
        self.assertTrue(seen["file"])
        self.assertIn("task.md", seen["cmd"][-1])


if __name__ == "__main__":
    unittest.main()
