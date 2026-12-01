"""The written feedback: the local Ollama client (against a local fake of its API), the saved model choice, the digest, the generator, the
chat, the server endpoints and their protection, and the feedback card and chat of the page."""
import json
import os
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest import mock

import test_assessment_events as tae
from maestro.assessment.synthesize import synthesize_assessment
from maestro.feedback import chat, generator, ollama, prompts, settings

GOOD_ANSWER = ("Your tempo is lovely and steady, which is a real strength.\n\nThe thing to work on is the shift in the second bar: you are probably "
               "overshooting it, so practise it slowly with the metronome.")


class FakeOllama:
    """A local server that answers like Ollama's native API (/api/tags, /api/chat, /api/pull) and records what it was sent."""

    def __init__(self, models=("llama3.2:3b", "nomic-embed-text"), answer=None):
        outer = self
        self.requests, self.models = [], list(models)
        self.answer = answer if answer is not None else GOOD_ANSWER       # a dict (sent as JSON text) or a string (the teacher's words)
        self.missing = set()                                              # model names that answer 404, like one that is not downloaded

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def send(self, status, body):
                data = body if isinstance(body, bytes) else json.dumps(body).encode()
                self.send_response(status)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self):
                outer.requests.append({"path": self.path, "body": None})
                self.send(200, {"models": [{"name": m, "size": 2e9} for m in outer.models]})

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
                outer.requests.append({"path": self.path, "body": body})
                if self.path == "/api/pull":                       # newline-delimited progress, layers one after another
                    lines = [{"status": "pulling manifest"}, {"status": "pulling a", "total": 100, "completed": 50},
                             {"status": "pulling a", "total": 100, "completed": 100}, {"status": "pulling b", "total": 10, "completed": 1},
                             {"status": "success"}]
                    if body["name"] == "nope":
                        lines = [{"error": "pull model manifest: file does not exist"}]
                    return self.send(200, "".join(json.dumps(x) + "\n" for x in lines).encode())
                if body["model"] in outer.missing:
                    return self.send(404, {"error": f"model '{body['model']}' not found"})
                text = outer.answer if isinstance(outer.answer, str) else json.dumps(outer.answer)
                self.send(200, {"message": {"role": "assistant", "content": text}, "prompt_eval_count": 5, "eval_count": 7})

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def chats(self):
        return [r for r in self.requests if r["path"] == "/api/chat"]

    def close(self):
        self.server.shutdown()
        self.server.server_close()


class WithOllama(unittest.TestCase):
    """A fake Ollama, and the settings in a temporary config folder."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        patcher = mock.patch.dict(os.environ, {"MAESTRO_CONFIG": self._tmp.name})
        patcher.start()
        self.addCleanup(patcher.stop)
        self.fake = FakeOllama()
        self.addCleanup(self.fake.close)
        patcher = mock.patch.object(ollama, "BASE_URL", self.fake.url)
        patcher.start()
        self.addCleanup(patcher.stop)


def user(text):
    return [{"role": "user", "content": text}]


class Client(WithOllama):
    def test_lists_installed_models_without_embedding_models(self):
        self.assertEqual([m["id"] for m in ollama.list_models()], ["llama3.2:3b"])

    def test_complete_sets_context_json_mode_and_no_thinking(self):
        out = ollama.complete("llama3.2:3b", "S", user("hi"), 300, json_mode=True)
        body = self.fake.chats()[-1]["body"]
        self.assertEqual((body["format"], body["options"]["num_ctx"], body["options"]["num_predict"], body["stream"]), ("json", 8192, 300, False))
        self.assertIs(body["think"], False)                                      # a thinking model (qwen3.5) would otherwise answer nothing
        self.assertEqual(body["messages"], [{"role": "system", "content": "S"}, *user("hi")])
        self.assertEqual(out["usage"], {"input": 5, "output": 7})

    def test_an_empty_answer_is_explained(self):
        self.fake.answer = ""
        with self.assertRaisesRegex(ollama.LLMError, "no answer"):
            ollama.complete("m", "S", user("hi"))

    def test_not_running_says_how_to_install(self):
        with mock.patch.object(ollama, "BASE_URL", "http://127.0.0.1:1"), self.assertRaisesRegex(ollama.LLMError, "ollama.com/download"):
            ollama.list_models()

    def test_ollama_host_moves_the_server(self):
        with mock.patch.object(ollama, "BASE_URL", None), mock.patch.dict(os.environ, {"OLLAMA_HOST": "127.0.0.1:9999"}):
            self.assertEqual(ollama.base_url(), "http://127.0.0.1:9999")

    def test_model_choice_prefers_the_default_then_known_families(self):
        pick = lambda *ids, **kw: ollama.pick_model([{"id": i} for i in ids], **kw)
        self.assertEqual(pick("qwen3.5:4b", "llama3.2:3b"), "llama3.2:3b")
        self.assertEqual(pick("zzz", "qwen3.5:4b"), "qwen3.5:4b")
        self.assertEqual(pick("zzz"), "zzz")
        self.assertIsNone(pick("a", exclude={"a"}))

    def test_a_model_that_is_not_downloaded_is_replaced_by_an_installed_one(self):
        self.fake.models, self.fake.missing = ["qwen3.5:4b"], {"llama3.2:3b"}
        reply, used, note = ollama.complete_with_fallback("llama3.2:3b", "S", user("hi"))
        self.assertEqual((used, reply["text"] != ""), ("qwen3.5:4b", True))
        self.assertIn("not downloaded", note)
        self.fake.models = []
        with self.assertRaisesRegex(ollama.LLMError, "download one"):
            ollama.complete_with_fallback("llama3.2:3b", "S", user("hi"))

    def test_other_errors_are_raised_at_once(self):
        with mock.patch.object(ollama, "BASE_URL", "http://127.0.0.1:1"), self.assertRaisesRegex(ollama.LLMError, "not running"):
            ollama.complete_with_fallback("m", "S", user("hi"))

    def test_pull_progress_never_goes_back_and_reports_errors(self):
        seen = []
        ollama.pull("llama3.2:1b", lambda f, text: seen.append(f))
        self.assertEqual(seen, sorted(seen))
        self.assertEqual(max(seen), 1.0)
        with self.assertRaisesRegex(ollama.LLMError, "does not exist"):
            ollama.pull("nope", lambda f, t: None)


class SavedChoice(WithOllama):
    def test_the_model_choice_is_saved_and_a_bad_file_means_nothing_saved(self):
        self.assertIsNone(settings.get_model())
        settings.set_model("qwen3.5:4b")
        self.assertEqual(settings.get_model(), "qwen3.5:4b")
        (Path(self._tmp.name) / "llm.json").write_text("{not json")
        self.assertIsNone(settings.get_model())
        (Path(self._tmp.name) / "llm.json").write_text(json.dumps({"provider": "groq", "keys": {"groq": "x"}}))     # an old file with API keys
        self.assertIsNone(settings.get_model())


def sample_perf():
    perf = tae.Synthesis("test_unavailable_modules_are_reported_not_dropped").build()
    perf.assessment["synthesis"] = synthesize_assessment(perf.assessment)
    return perf


class Digest(unittest.TestCase):
    def test_digest_is_compact_numeric_and_carries_no_private_data(self):
        perf = sample_perf()
        perf.video, perf.audio_source = "/home/someone/secret/video.mp4", "/home/someone/secret/take.wav"
        digest = prompts.build_digest(perf)
        text = json.dumps(digest)
        self.assertNotIn("someone", text)                                                        # no paths or names
        self.assertLess(len(text), 20000)
        self.assertEqual(json.loads(text), digest)
        severities = [e["severity"] for e in digest["problem_events"]]
        self.assertEqual(severities, sorted(severities, reverse=True))                           # most severe first
        self.assertLessEqual(len(digest["problem_events"]), prompts.MAX_EVENTS)
        self.assertIn("intonation", digest["scores_0_to_100"])
        self.assertTrue(digest["limits"])                                                        # no video analysis in this scene
        self.assertTrue(all(set(e) >= {"skill", "kind", "bar", "severity", "causes"} for e in digest["problem_events"]))
        self.assertIn("seconds", digest["piece"])

    def test_the_prompt_forbids_inventing_and_asks_for_a_teacher_speaking_not_a_list(self):
        self.assertIn("ONLY the measurements", prompts.SYSTEM)
        self.assertIn("flowing paragraphs", prompts.SYSTEM)
        self.assertIn("Never use lists", prompts.SYSTEM)
        self.assertNotIn("priorities", prompts.SYSTEM)                                            # no fixed number of points, no JSON shape
        message = prompts.user_message({"scores_0_to_100": {"intonation": 80}})
        self.assertIn('"intonation":80', message)


class Generator(WithOllama):
    def setUp(self):
        super().setUp()
        self.digest = prompts.build_digest(sample_perf())
        self.bar = next(e["bar"] for e in self.digest["problem_events"] if e["bar"] is not None)

    def ask(self, answer, **kw):
        self.fake.answer = answer
        return generator.feedback_from_digest(self.digest, **kw)

    def test_the_teachers_words_are_kept_as_written_and_only_the_compact_digest_is_sent(self):
        result = self.ask(GOOD_ANSWER)
        self.assertEqual((result["model"], result["text"]), ("llama3.2:3b", GOOD_ANSWER))             # the best installed, with nothing set up
        self.assertEqual(set(result), {"model", "text", "warnings", "usage"})                        # prose: no summary / priorities / strengths
        self.assertEqual(result["warnings"], [])
        self.assertEqual(result["usage"], {"input": 5, "output": 7})
        body = self.fake.chats()[-1]["body"]
        self.assertNotIn("format", body)                                                          # free text, not JSON mode
        sent = body["messages"][-1]["content"]
        self.assertIn(json.dumps(self.digest["scores_0_to_100"], separators=(",", ":")), sent)
        self.assertNotIn("summaries", sent)                                                       # compact: no per-skill summaries
        self.assertLess(len(json.dumps(prompts.compact(self.digest))), len(json.dumps(self.digest)))

    def test_compact_digest_keeps_the_worst_events(self):
        small = prompts.compact(self.digest)
        self.assertLessEqual(len(small["problem_events"]), prompts.COMPACT_EVENTS)
        self.assertEqual(small["problem_events"], [{**e, "causes": e["causes"][:1]} for e in self.digest["problem_events"][:prompts.COMPACT_EVENTS]])

    def test_bars_the_analysis_never_flagged_are_warned_about(self):
        known = self.ask(f"Listen again to bar {self.bar} and then to bars {self.bar} and {self.bar}.")
        self.assertEqual(known["warnings"], [])
        invented = self.ask(f"Look at bar {self.bar}, and also at bars 998 to 999.")
        self.assertEqual(len(invented["warnings"]), 1)
        self.assertIn("998", invented["warnings"][0])
        self.assertIn("999", invented["warnings"][0])
        self.assertNotIn(str(self.bar), invented["warnings"][0].split("check")[0].replace("bar(s) [", ""))   # the known bar is not reproached
        self.assertEqual(self.ask("Nothing about any bar here.")["warnings"], [])

    def test_the_saved_model_is_used_and_the_result_stored_on_the_performance(self):
        self.fake.models = ["llama3.2:3b", "qwen3.5:4b"]
        settings.set_model("qwen3.5:4b")
        perf = sample_perf()
        result = generator.generate_feedback(perf)
        self.assertIs(perf.feedback, result)
        self.assertEqual((result["model"], self.fake.chats()[-1]["body"]["model"]), ("qwen3.5:4b", "qwen3.5:4b"))

    def test_a_missing_saved_model_is_replaced_and_noted(self):
        self.fake.models, self.fake.missing = ["qwen3.5:4b"], {"gone:1b"}
        result = self.ask(GOOD_ANSWER, model="gone:1b")
        self.assertEqual(result["model"], "qwen3.5:4b")
        self.assertTrue(any("not downloaded" in w for w in result["warnings"]))

    def test_nothing_installed_and_ollama_not_running_are_explained(self):
        self.fake.models = []
        with self.assertRaisesRegex(ollama.LLMError, "No local model is downloaded"):
            generator.feedback_from_digest(self.digest)
        with mock.patch.object(ollama, "BASE_URL", "http://127.0.0.1:1"), self.assertRaisesRegex(ollama.LLMError, "Ollama is not running"):
            generator.feedback_from_digest(self.digest)


class Conversation(WithOllama):
    def setUp(self):
        super().setUp()
        self.digest = prompts.build_digest(sample_perf())
        self.fake.answer = "Probably the shift overshoots."

    def ask(self, history, question, feedback=None):
        return chat.reply(self.digest, feedback, history, question)

    def test_the_model_gets_the_measurements_the_feedback_and_the_earlier_turns(self):
        feedback = {"text": "SUMMARY-GIVEN and more"}
        history = [*user("first question"), {"role": "assistant", "content": "first answer"}]
        answer = self.ask(history, "  second question  ", feedback)
        self.assertEqual(answer["reply"], "Probably the shift overshoots.")
        sent = self.fake.chats()[-1]["body"]
        self.assertEqual(sent["messages"][1:], history + user("second question"))
        system = sent["messages"][0]["content"]
        self.assertIn(json.dumps(prompts.compact(self.digest)["scores_0_to_100"], separators=(",", ":")), system)
        self.assertIn("SUMMARY-GIVEN", system)
        self.assertIn("ONLY from those measurements", system)

    def test_empty_long_and_dangling_questions(self):
        with self.assertRaisesRegex(ollama.LLMError, "Type a question"):
            self.ask([], "   ")
        with self.assertRaisesRegex(ollama.LLMError, "under 1000"):
            self.ask([], "x" * 1001)
        old = [{"role": "assistant", "content": "orphan answer"}] + [{"role": "user", "content": f"q{i}"} if i % 2 == 0 else
                                                                    {"role": "assistant", "content": f"a{i}"} for i in range(2 * chat.MAX_TURNS)]
        self.ask(old, "latest")
        messages = self.fake.chats()[-1]["body"]["messages"][1:]
        self.assertEqual(messages[0]["role"], "user")                                                # a window starts with the student
        self.assertLessEqual(len(messages), chat.MAX_TURNS + 1)
        self.assertEqual(messages[-1]["content"], "latest")


if __name__ == "__main__":
    unittest.main()
