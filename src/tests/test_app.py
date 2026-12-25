"""The Flet app without a screen: the controller (analysis, feedback, chat), the views as control trees, and the App's actions against a stand-in page and
stand-in microphone and file picker. (No Flutter client runs here, so what is checked is the logic and the content of every screen, not pixels.)"""
import asyncio
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import flet as ft

from helpers import make_video, musicxml, synth, write_wav
from minuet import MIDIS, minuet_musicxml, play_minuet
from pose_fixture import minuet_notes, synth_pose
from test_feedback import FakeOllama, GOOD_ANSWER
from maestro.app import theme, widgets as w
from maestro.app.app import App
from maestro.app.controller import Controller, TAKE_MESSAGE, compare_takes
from maestro.app.views import analyzing, home, report as report_view, settings as settings_view, sidebar
from maestro.app.views.capture import RecordSheet, clock
from maestro.feedback import ollama, prompts
from maestro.utils.errors import InputError
from maestro.vision.pose_io import save_pose


class FakePage:
    """What App needs of ft.Page: services, controls, add/update, dialogs, and run_task / run_thread that record what was asked."""

    def __init__(self):
        self.services, self.controls, self.tasks, self.dialogs, self.updates = [], [], [], [], 0

    def add(self, *controls):
        self.controls += controls

    def update(self):
        self.updates += 1

    def run_task(self, fn, *args):
        self.tasks.append((fn, args))

    def run_thread(self, fn, *args):
        fn(*args)

    def show_dialog(self, dialog):
        self.dialogs.append(dialog)

    def pop_dialog(self):
        self.dialogs.pop()

    def task(self, name):
        """The coroutine function recorded under `name` (run it with asyncio.run)."""
        return next((fn, args) for fn, args in self.tasks if fn.__name__ == name)


def files(d, bars=slice(2, 5)):
    (d / "s.musicxml").write_text(minuet_musicxml(100))
    write_wav(d / "take.wav", play_minuet(bars=bars, jitter=0.01))
    return d / "take.wav", d / "s.musicxml"


class WithApp(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.d = Path(self._tmp.name)
        patcher = mock.patch.dict("os.environ", {"MAESTRO_CONFIG": str(self.d / "cfg")})
        patcher.start()
        self.addCleanup(patcher.stop)
        self.fake = FakeOllama()
        self.addCleanup(self.fake.close)
        patcher = mock.patch.object(ollama, "BASE_URL", self.fake.url)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.controller = Controller(self.d / "storage")


class ControllerTests(WithApp):
    def test_analysis_gives_a_report_with_progress_that_only_moves_forward(self):
        take, score = files(self.d)
        self.controller.set_video(take)
        self.controller.set_score(score)
        self.assertTrue(self.controller.ready)
        seen = []
        piece = self.controller.analyze(seen.append)
        report = piece.report
        fractions = [i["fraction"] for i in seen]
        self.assertEqual(fractions, sorted(fractions))
        self.assertEqual(seen[-1]["stage"], "done")
        self.assertNotIn("reference", [i["stage"] for i in seen])
        self.assertEqual((report.kind, Path(report.media).name), ("audio", "take.wav"))
        self.assertTrue({"scores", "events", "bars", "unavailable"} <= set(report.data))
        self.assertIn("overall", report.data["scores"])
        self.assertIn("scores_0_to_100", report.digest)
        self.assertIs(self.controller.report, report)
        self.assertEqual((piece.title, self.controller.pieces, self.controller.ready), ("S", [piece], False))          # the form is empty again for the next piece

    def test_what_is_needed_is_said(self):
        with self.assertRaisesRegex(InputError, "Choose a recording and a score"):
            self.controller.analyze(lambda info: None)
        self.controller.set_video(self.d / "missing.wav")
        self.controller.set_score(self.d / "missing.musicxml")
        with self.assertRaises(InputError):
            self.controller.analyze(lambda info: None)

    def test_feedback_and_the_chat_are_kept_on_the_report(self):
        take, score = files(self.d)
        self.controller.set_video(take)
        self.controller.set_score(score)
        report = self.controller.analyze(lambda info: None).report
        self.fake.answer = GOOD_ANSWER
        self.assertEqual(self.controller.write_feedback()["text"], GOOD_ANSWER)
        self.assertEqual(report.feedback["text"], GOOD_ANSWER)
        self.fake.answer = "Start with the shift."
        self.assertEqual(self.controller.ask("What first?"), "Start with the shift.")
        self.assertEqual([m["role"] for m in report.take.chat], ["user", "assistant"])
        self.assertEqual([e["kind"] for e in report.take.log], ["me", "ai"])
        self.controller.new_conversation()
        self.assertEqual((report.take.chat, report.take.log), ([], []))
        report.take.chat = [{"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}] * 20
        with self.assertRaisesRegex(ollama.LLMError, "got long"):
            self.controller.ask("one more")

    def test_pieces_are_kept_between_runs_and_can_be_deleted(self):
        take, score = files(self.d)
        self.controller.set_video(take)
        self.controller.set_score(score)
        piece = self.controller.analyze(lambda info: None)
        self.fake.answer = GOOD_ANSWER
        self.controller.write_feedback()
        self.controller.ask("What first?")
        again = Controller(self.d / "storage")                                                    # the next run of the app
        self.assertEqual([(p.id, p.title) for p in again.pieces], [(piece.id, "S")])
        kept = again.open_piece(piece.id).report
        self.assertEqual((kept.feedback["text"], kept.take.log[-1]["kind"], kept.take.data, kept.take.digest), (GOOD_ANSWER, "ai", piece.report.take.data, piece.report.take.digest))
        self.assertTrue(Path(kept.take.media).is_file())
        again.delete_piece(piece.id)
        self.assertEqual((again.pieces, again.piece, Controller(self.d / "storage").pieces), ([], None, []))
        (self.d / "storage" / "broken").mkdir()
        (self.d / "storage" / "broken" / "piece.json").write_text("{not json")
        self.assertEqual(Controller(self.d / "storage").pieces, [])                              # a damaged piece does not stop the app

    def test_a_new_take_is_compared_with_the_one_before_and_has_its_own_conversation(self):
        take, score = files(self.d)
        self.controller.set_video(take)
        self.controller.set_score(score)
        piece = self.controller.analyze(lambda info: None)
        write_wav(self.d / "again.wav", play_minuet(bars=slice(2, 5), jitter=0.0))
        added = self.controller.add_take(self.d / "again.wav", lambda info: None)
        report = piece.report
        self.assertEqual((len(report.takes), report.index, added.label), (2, 1, "Take 2"))
        self.assertEqual(set(added.follow_up), {"scores", "resolved", "improved", "worse", "unchanged", "new"})
        self.assertTrue(all(len(c) == 3 for c in added.changes))
        self.fake.answer = "You fixed the shift."
        self.controller.ask(TAKE_MESSAGE, shown=False)
        self.assertEqual([e["kind"] for e in added.log], ["ai"])                                  # the standing question is not shown
        self.assertEqual(len(added.chat), 2)
        self.assertIn("How the latest take compares", self.fake.chats()[-1]["body"]["messages"][0]["content"])
        report.index = 0                                                                          # back on take 1: its own, empty, conversation
        self.assertEqual(report.take.log, [])
        self.fake.answer = "About take one."
        self.controller.ask("And bar 3?")
        self.assertNotIn("How the latest take compares", self.fake.chats()[-1]["body"]["messages"][0]["content"])
        self.assertEqual((len(report.takes[0].chat), len(added.chat)), (2, 2))
        self.assertEqual(Controller(self.d / "storage").open_piece(piece.id).report.takes[1].changes, added.changes)

    def test_compare_takes_sorts_problems_into_resolved_improved_worse_unchanged_and_new(self):
        def data(*events, **scores):
            return {"scores": {"overall": 70, **scores}, "events": [{"module": m, "category": c, "measure": b, "severity": v} for m, c, b, v in events]}
        before = data(("intonation", "sharp", 1, 0.8), ("intonation", "sharp", 2, 0.8), ("rhythm", "late", 3, 0.5), ("tone", "noisy", 4, 0.5), ("reference", "tempo", 5, 0.5))
        after = data(("intonation", "sharp", 2, 0.4), ("rhythm", "late", 3, 0.8), ("tone", "noisy", 4, 0.5), ("expression", "flat", 6, 0.6), overall=80)
        got = compare_takes(before, after)
        names = {k: [(i["skill"], i["bar"]) for i in got[k]] for k in ("resolved", "improved", "worse", "unchanged", "new")}
        self.assertEqual(names, {"resolved": [("intonation", 1)], "improved": [("intonation", 2)], "worse": [("rhythm", 3)], "unchanged": [("tone", 4)], "new": [("expression", 6)]})
        self.assertEqual(got["scores"], {"before": {"overall": 70}, "after": {"overall": 80}})        # the professional comparison is not part of it

    def test_without_ollama_the_user_is_told_to_start_it(self):
        take, score = files(self.d)
        self.controller.set_video(take)
        self.controller.set_score(score)
        self.controller.analyze(lambda info: None)
        with mock.patch.object(ollama, "BASE_URL", "http://127.0.0.1:1"):
            with self.assertRaisesRegex(ollama.LLMError, "Ollama is not running"):
                self.controller.write_feedback()

    def test_model_state_choice_and_download(self):
        state = self.controller.model_state()
        self.assertEqual((state["running"], state["model"]), (True, "llama3.2:3b"))
        self.fake.models.append("qwen3.5:4b")
        self.controller.choose_model("qwen3.5:4b")
        self.assertEqual(self.controller.model_state()["model"], "qwen3.5:4b")
        with self.assertRaisesRegex(ollama.LLMError, "not downloaded"):
            self.controller.choose_model("nope")
        seen = []
        self.controller.download_model("llama3.2:1b", lambda f, text: seen.append(f))
        self.assertEqual((max(seen), self.controller.model_state()["model"]), (1.0, "llama3.2:1b"))
        with mock.patch.object(ollama, "BASE_URL", "http://127.0.0.1:1"):
            self.assertEqual(self.controller.model_state()["running"], False)


class ViewTests(WithApp):
    def app(self):
        return SimpleNamespace(controller=self.controller, run=lambda *a, **k: None, settings=lambda: None, home=lambda: None)

    def test_the_new_piece_screen_offers_what_is_installed_and_enables_analyze_only_when_ready(self):
        app = self.app()
        screen = home.build(app)
        text = w.texts(screen)
        for expected in ("New piece", "Your playing", "The score", "A professional recording (optional)", "Analyze"):
            self.assertIn(expected, text)
        analyze = lambda: next(c for c in w.walk(home.build(app)) if isinstance(c, ft.Container) and c.bgcolor == theme.ACCENT and "Analyze" in w.texts(c))
        self.assertEqual((analyze().opacity, analyze().on_click), (0.4, None))                  # dimmed and inert until both are chosen
        self.controller.set_video(self.d / "take.wav")
        self.controller.set_score(self.d / "s.musicxml")
        self.assertEqual(analyze().opacity, 1)
        self.assertIsNotNone(analyze().on_click)
        self.assertIn("take.wav", w.texts(home.build(app)))                                       # a chosen file replaces its buttons
        self.assertTrue(any(isinstance(c, ft.TextButton) for c in w.walk(home.build(app))))                # and a way to change it

    def test_what_is_not_installed_is_said_and_pdf_scores_need_the_reader(self):
        caps = {"ffmpeg": False, "pitch_crepe": False, "pose": False, "viopose": False, "mediapipe": False, "scan_reader": False}
        with mock.patch("maestro.utils.capabilities.detect", return_value=caps):
            text = w.texts(home.build(self.app()))
        self.assertTrue(any(t.startswith("Not installed") and "body movement" in t for t in text))
        self.assertTrue(any("need Audiveris" in t for t in text))

    def test_the_sidebar_lists_the_pieces_marks_the_open_one_and_offers_new_and_settings(self):
        app = SimpleNamespace(controller=self.controller, run=lambda *a, **k: None, settings=lambda: None, new_piece=lambda: None, open_piece=lambda i: None)
        self.assertIn("Pieces you work on will be listed here.", w.texts(sidebar.build(app, "new")))
        take, score = files(self.d)
        self.controller.set_video(take)
        self.controller.set_score(score)
        piece = self.controller.analyze(lambda info: None)
        text = w.texts(sidebar.build(app, piece.id))
        self.assertTrue({"Maestro", "New piece", "Settings", "S"} <= set(text))
        self.assertTrue(any(t.startswith("1 take - ") for t in text))
        shaded = lambda active: [c for c in w.walk(sidebar.build(app, active)) if isinstance(c, ft.Container) and c.bgcolor == ft.Colors.SURFACE_CONTAINER_HIGH]
        self.assertEqual((len(shaded(piece.id)), len(shaded("settings"))), (1, 1))

    def test_the_progress_screen_never_goes_back_and_eases_inside_a_stage(self):
        screen = analyzing.Analyzing()
        screen.update({"stage": "pitch", "label": "Finding the pitch", "fraction": 0.3, "ceiling": 0.5})
        first = screen.shown
        screen.update({"stage": "pitch", "label": "Finding the pitch", "fraction": 0.2, "ceiling": 0.5})
        self.assertEqual(screen.shown, first)                                                    # a lower report cannot move it back
        screen.since -= 30
        screen.tick()
        self.assertTrue(0.45 < screen.shown <= 0.5)                                              # creeps towards the end of the stage, not past it
        self.assertEqual((screen.percent.value, screen.label.value), (f"{round(screen.shown * 100)}%", "Finding the pitch (0:00)"))                    # with the running clock

    def test_settings_show_the_model_the_downloads_and_the_device(self):
        state = self.controller.model_state()
        text = w.texts(settings_view.build(self.app(), state))
        for expected in ("Settings", "Written feedback", "Using llama3.2:3b.", "In use", "Download", "What is installed", "Any video or audio format"):
            self.assertIn(expected, text)
        other = w.texts(settings_view.build(self.app(), {**state, "installed": [{"id": "llama3.1:latest", "label": "llama3.1:latest (4.9 GB)"}], "model": "llama3.1:latest"}))
        self.assertIn("llama3.1:latest", other)                                                  # a model that is not one of the suggestions is listed too
        stopped = w.texts(settings_view.build(self.app(), {"running": False, "model": None, "installed": [], "suggested": []}))
        self.assertIn("Ollama is not running", stopped)

    def test_the_piece_screen_shows_scores_the_recording_the_thread_and_the_conversation_bar(self):
        take, score = files(self.d)
        self.controller.set_video(take)
        self.controller.set_score(score)
        piece = self.controller.analyze(lambda info: None)
        app = SimpleNamespace(controller=self.controller, run=lambda *a, **k: None, home=lambda: None, show_take=lambda i: None)
        view = report_view.PieceView(app, piece)
        text = w.texts(view.control)
        for expected in ("S", "1 take", "Overall", "Bars and moments", "Most important moments"):
            self.assertIn(expected, text)
        self.assertNotIn("Take 1", text)                                                           # no selector until there is a second take
        self.assertTrue(any(t.startswith("Bar ") for t in text))                                  # events name their bar
        self.assertEqual(w.texts(view.control).count("Overall"), 1)
        view.show_feedback("First paragraph.\n\nSecond paragraph.")
        self.assertEqual(w.texts(view.feedback_box), ["First paragraph.", "Second paragraph."])
        view.show_feedback(error="Ollama is not running at http://localhost:11434.")
        self.assertIn("Ollama is not running at http://localhost:11434.", w.texts(view.feedback_box))
        self.assertIn("Writing feedback...", (view.show_feedback(), w.texts(view.feedback_box))[1])
        menu = next(c for c in w.walk(view.control) if isinstance(c, ft.PopupMenuButton))          # the bar adds a take by upload or by microphone
        self.assertEqual([i.content for i in menu.items], ["Upload a recording", "Record with the microphone"])
        self.assertEqual((view.question.hint_text, view.question.multiline), ("Ask your teacher about this take", True))
        self.assertEqual([c for c in w.walk(view.control) if type(c).__module__.startswith("flet_charts") or type(c).__name__ == "Canvas"], [])      # no chart, no pose drawing

    def test_the_take_selector_switches_between_takes_each_with_its_own_thread(self):
        take, score = files(self.d)
        self.controller.set_video(take)
        self.controller.set_score(score)
        piece = self.controller.analyze(lambda info: None)
        write_wav(self.d / "again.wav", play_minuet(bars=slice(2, 5), jitter=0.0))
        self.controller.add_take(self.d / "again.wav", lambda info: None)
        piece.report.takes[1].log = [{"kind": "ai", "text": "You fixed the shift."}]
        picked = []
        app = SimpleNamespace(controller=self.controller, run=lambda *a, **k: None, home=lambda: None, show_take=picked.append)
        second = report_view.PieceView(app, piece)
        text = w.texts(second.control)
        self.assertTrue({"Take 1", "Take 2", "2 takes", "You fixed the shift.", "Take 2 compared with Take 1"} <= set(text))
        chips = [c for c in w.walk(second.control) if isinstance(c, ft.Container) and c.on_click and w.texts(c) in (["Take 1"], ["Take 2"])]
        chips[0].on_click(None)
        self.assertEqual(picked, [0])
        piece.report.index = 0
        first = report_view.PieceView(app, piece)
        self.assertNotIn("You fixed the shift.", w.texts(first.control))                          # take 1 has its own thread
        self.assertNotIn("Take 2 compared with Take 1", w.texts(first.control))

    def test_bars_and_event_lines(self):
        notes = [{"measure": 1, "start": 0.0}, {"measure": 1, "start": 0.5}, {"measure": 2, "start": 1.0}, {"measure": 3, "start": 2.0}]
        events = [{"measure": 2, "severity": 0.8, "start": 1.1}, {"measure": 2, "severity": 0.3, "start": 1.3}, {"measure": 1, "severity": 0.2, "start": 0.4}]
        got = report_view.bars(events, notes)
        self.assertEqual(list(got), [1, 2, 3])
        self.assertEqual(got[2], (0.8, 1.1))                                                      # the worst problem of the bar
        self.assertEqual(got[3], (None, 2.0))                                                     # no problem
        self.assertEqual(report_view.event_line({"measure": 4, "beat": 2.0, "module": "intonation", "category": "sharp_note", "value": 23.456, "unit": "cents", "start": 3.0}),
                         ("Bar 4, beat 2.00", "intonation - sharp note - 23.5 cents"))
        self.assertEqual(report_view.event_line({"measure": None, "module": "tone", "category": "x", "value": None, "unit": None, "start": 3.04})[0], "3.0 s")


class AppActions(WithApp):
    def make(self):
        page = FakePage()
        app = App(page, self.controller)
        return page, app

    def test_choosing_files_updates_the_new_piece_screen(self):
        page, app = self.make()
        picked = []
        app.picker = SimpleNamespace(pick_files=lambda **kw: _result(picked.append(kw) or [SimpleNamespace(path=str(self.d / "take.wav"))]))
        asyncio.run(app.pick_video())
        self.assertEqual(self.controller.video, str(self.d / "take.wav"))
        self.assertIn("take.wav", w.texts(page.controls[-1]))
        self.assertEqual(picked[0]["allowed_extensions"][:1], ["wav"])
        app.picker = SimpleNamespace(pick_files=lambda **kw: _result([]))                      # cancelled: nothing changes
        asyncio.run(app.pick_score())
        self.assertIsNone(self.controller.score)

    def test_the_analysis_runs_behind_a_progress_screen_and_ends_on_the_piece_with_the_feedback_started(self):
        page, app = self.make()
        take, score = files(self.d)
        self.controller.set_video(take)
        self.controller.set_score(score)
        asyncio.run(app.start_analysis())
        self.assertIn("1 take", w.texts(page.controls[-1]))
        self.assertIn("S", w.texts(page.controls[-1]))                                            # the piece, in the header and in the sidebar
        fn, args = page.task("write_feedback")
        self.fake.answer = GOOD_ANSWER
        asyncio.run(fn(*args))
        self.assertIn("Your tempo is lovely and steady, which is a real strength.", w.texts(app.report_view.feedback_box))
        page.tasks.clear()
        app.report_view.question.value = "What first?"
        self.fake.answer = "Start with the shift."
        asyncio.run(app.report_view.send())
        self.assertIn("Start with the shift.", w.texts(app.report_view.log))
        view = app.report_view
        self.assertTrue(view.alive)
        app.new_piece()                                                                           # leaving the piece
        self.assertFalse(view.alive)
        self.assertIsNone(app.report_view)
        self.assertIn("Analyze", w.texts(page.controls[-1]))
        app.open_piece(self.controller.pieces[0].id)                                              # and coming back to it from the sidebar
        self.assertIn("Start with the shift.", w.texts(app.report_view.log))
        asyncio.run(app.delete_piece(self.controller.pieces[0].id))
        self.assertEqual(self.controller.pieces, [])
        self.assertIn("Analyze", w.texts(page.controls[-1]))

    def test_a_piece_is_listed_while_it_is_analysed_and_leaving_the_screen_does_not_stop_it(self):
        page, app = self.make()
        take, score = files(self.d)
        self.controller.set_video(take)
        self.controller.set_score(score)
        real, seen = self.controller.run_piece, {}

        def run(piece, recording, on_progress):                                                  # the user opens another screen while it works
            app.show(w.muted("elsewhere"), "settings")
            seen["sidebar"] = w.texts(page.controls[-1])
            real(piece, recording, on_progress)
        self.controller.run_piece = run
        asyncio.run(app.start_analysis())
        self.assertIn("Analyzing...", seen["sidebar"])                                           # listed at once, marked as in progress
        text = w.texts(page.controls[-1])
        self.assertIn("elsewhere", text)                                                         # still where the user went ...
        self.assertTrue(any(t.startswith("1 take") for t in text))                               # ... but the piece is now ready in the sidebar
        self.assertEqual([p.analyzing for p in self.controller.pieces], [False])

    def test_a_failed_analysis_removes_the_piece_and_keeps_the_choices(self):
        page, app = self.make()
        self.controller.set_video(self.d / "missing.wav")
        self.controller.set_score(self.d / "missing.musicxml")
        asyncio.run(app.start_analysis())
        self.assertEqual(self.controller.pieces, [])
        self.assertTrue(self.controller.ready)

    def test_the_instrument_is_chosen_on_the_new_piece_screen_and_kept_with_the_piece(self):
        page, app = self.make()
        self.assertTrue({"Violin", "Viola", "Cello", "Double bass"} <= set(w.texts(home.build(app))))
        chip = next(c for c in w.walk(home.build(app)) if isinstance(c, ft.Container) and "Cello" in w.texts(c) and c.on_click)
        chip.on_click(None)                                                                      # choosing it
        self.assertEqual(self.controller.instrument, "cello")
        with mock.patch("maestro.utils.capabilities.detect", return_value={"ffmpeg": True, "pitch_crepe": True, "viopose": False, "mediapipe": False, "pose": False, "scan_reader": False}):
            self.assertTrue(any("need MediaPipe" in t for t in w.texts(home.build(app))))                   # what the cello's movement analysis needs, said up front
        take, score = files(self.d)
        self.controller.set_video(take)
        self.controller.set_score(score)
        piece = self.controller.analyze(lambda info: None)
        self.assertEqual(piece.instrument, "cello")
        self.assertEqual(piece.report.takes[0].digest["piece"]["instrument"], "cello")           # the teacher is told
        self.assertEqual(Controller(self.controller.storage).pieces[0].instrument, "cello")      # and it survives a restart

    def test_a_new_take_is_analysed_added_and_answered(self):
        page, app = self.make()
        take, score = files(self.d)
        self.controller.set_video(take)
        self.controller.set_score(score)
        asyncio.run(app.start_analysis())
        write_wav(self.d / "again.wav", play_minuet(bars=slice(2, 5), jitter=0.0))
        self.fake.answer = "You fixed the shift."
        asyncio.run(app.add_take(str(self.d / "again.wav")))
        text = w.texts(page.controls[-1])
        self.assertTrue({"Take 1", "Take 2", "2 takes", "You fixed the shift."} <= set(text))
        self.assertEqual(page.dialogs, [])                                                        # the progress window is gone
        app.show_take(0)
        self.assertNotIn("You fixed the shift.", w.texts(page.controls[-1]))
        app.show_take(1)
        self.assertIn("You fixed the shift.", w.texts(page.controls[-1]))

    def test_unusable_files_send_the_user_back_with_the_reason(self):
        page, app = self.make()
        self.controller.set_video(self.d / "missing.wav")
        self.controller.set_score(self.d / "missing.musicxml")
        asyncio.run(app.start_analysis())
        self.assertIn("Analyze", w.texts(page.controls[-1]))                                     # back on the new-piece screen, the choices kept
        self.assertIn("missing.wav", w.texts(page.controls[-1]))
        self.assertTrue(any(isinstance(d_, ft.SnackBar) for d_ in page.dialogs))

    def test_recording_asks_permission_records_wav_and_hands_over_the_file(self):
        page, app = self.make()
        calls = []

        class Recorder:
            async def has_permission(self):
                return True

            async def start_recording(self, output_path, configuration):
                calls.append(("start", output_path, configuration.encoder.value))

            async def stop_recording(self):
                calls.append(("stop",))
                return calls[0][1]
        got = []
        sheet = RecordSheet(app, got.append, recorder=Recorder())
        asyncio.run(sheet.open())
        self.assertEqual(page.dialogs, [sheet.dialog])
        asyncio.run(sheet.toggle())
        self.assertEqual(calls[0][2], "wav")
        self.assertTrue(sheet.recording)
        asyncio.run(sheet.toggle())
        self.assertEqual(got, [calls[0][1]])
        self.assertEqual([c[0] for c in calls], ["start", "stop"])
        asyncio.run(RecordSheet(app, got.append, recorder=Recorder()).toggle())                   # a second recording gets a file of its own
        self.assertNotEqual(calls[2][1], calls[0][1])

    def test_a_refused_microphone_is_explained_and_nothing_opens(self):
        page, app = self.make()
        recorder = SimpleNamespace(has_permission=lambda: _result(False))
        asyncio.run(RecordSheet(app, lambda p: None, recorder=recorder).open())
        self.assertEqual([type(d_) for d_ in page.dialogs], [ft.SnackBar])
        self.assertIn("microphone", w.texts(page.dialogs[0].content)[0])

    def test_clock(self):
        self.assertEqual((clock(5), clock(65), clock(600)), ("0:05", "1:05", "10:00"))


async def _result(value):
    return value


class Packaging(unittest.TestCase):
    def test_the_entry_point_and_the_requirements_are_in_place(self):
        root = Path(__file__).resolve().parents[2]
        self.assertIn("ft.run(main)", (root / "src" / "main.py").read_text())
        needs = (root / "src" / "requirements.txt").read_text()
        for needed in ("numpy", "scipy", "onnxruntime", "flet-audio-recorder", "flet-video"):
            self.assertIn(needed, needs)
        names = [line.split("#")[0].strip() for line in needs.splitlines() if line.split("#")[0].strip()]
        for left_out in ("torch", "tensorflow", "librosa", "Pillow", "flet-camera"):
            self.assertNotIn(left_out, [n.split(">")[0].split(";")[0].strip() for n in names])
        import tomllib
        config = tomllib.loads((root / "pyproject.toml").read_text())
        self.assertEqual(config["tool"]["flet"]["app"]["path"], "src")
        self.assertNotIn("ios", config["tool"]["flet"])
        self.assertNotIn("android", config["tool"]["flet"])
        self.assertIn("app", config["project"]["optional-dependencies"])


class ReportData(WithApp):
    """app/report_data.py: what the report screen gets from an analysed performance."""

    def test_scores_events_and_the_start_of_every_bar_played(self):
        take, score = files(self.d)
        self.controller.set_video(take)
        self.controller.set_score(score)
        report = self.controller.analyze(lambda info: None).report
        data = report.data
        self.assertEqual(sorted(data), ["bars", "duration", "events", "scores", "unavailable"])                 # no traces, no pose, no page
        self.assertEqual([b["measure"] for b in data["bars"]], [3, 4, 5])                                      # the bars the student played, in order
        starts = [b["start"] for b in data["bars"]]
        self.assertEqual(starts, sorted(starts))
        self.assertGreater(data["duration"], starts[-1])
        self.assertTrue(data["events"])
        self.assertTrue(all({"id", "module", "category", "start", "measure", "severity", "causes"} <= set(e) for e in data["events"]))
        self.assertTrue(all(len(c) == 2 for e in data["events"] for c in e["causes"]))                         # [slug, confidence]
        json.dumps(data)

    def test_the_recording_that_is_played_is_the_video_or_the_upload(self):
        from maestro.app.report_data import media_source
        self.assertEqual(media_source(SimpleNamespace(video="v.mp4", audio_source="a.wav")), ("v.mp4", "video"))
        self.assertEqual(media_source(SimpleNamespace(video=None, audio_source="a.wav")), ("a.wav", "audio"))


class DesktopShell(unittest.TestCase):
    """The pieces of the Windows / macOS / Linux app that can be checked without building it (a build needs Flutter on each system)."""
    root = Path(__file__).resolve().parents[2]

    def test_the_window_is_sized_with_a_minimum(self):
        from maestro.app import app as app_module
        page = SimpleNamespace(window=SimpleNamespace(width=None, height=None, min_width=None, min_height=None), services=[], run_task=lambda *a: None,
                               controls=[], add=lambda *a: None, update=lambda: None, theme=None, dark_theme=None)
        with mock.patch.object(app_module.theme, "apply"), mock.patch.object(app_module.App, "home"), mock.patch.object(app_module.App, "__init__", lambda self, p: None):
            app_module.main(page)
        self.assertEqual((page.window.width, page.window.height, page.window.min_width, page.window.min_height), (*app_module.WINDOW, *app_module.WINDOW_MIN))

    def test_the_icon_is_a_big_rounded_square_with_a_transparent_corner(self):
        from PIL import Image
        icon = Image.open(self.root / "src" / "assets" / "icon.png")
        self.assertEqual((icon.size, icon.mode), ((1024, 1024), "RGBA"))
        self.assertEqual(icon.getpixel((0, 0))[3], 0)                                           # the corner is cut away
        self.assertEqual(icon.getpixel((512, 512))[3], 255)
        sys.path.insert(0, str(self.root / "src" / "scripts"))
        import make_icon
        self.assertEqual(make_icon.draw().tobytes(), icon.tobytes())                            # the file is what the script draws

    def test_the_build_script_exports_the_models_then_builds_and_only_for_its_own_system(self):
        sys.path.insert(0, str(self.root / "src" / "scripts"))
        import build_desktop
        steps = build_desktop.plan("windows")
        self.assertTrue(steps[0][1].endswith("export_crepe_onnx.py"))
        self.assertEqual(steps[1][:3], ["flet", "build", "windows"])
        with mock.patch.object(build_desktop.sys, "platform", "linux"), self.assertRaises(SystemExit):
            build_desktop.main(["windows", "--dry-run"])                                        # a Windows app is built on Windows
        with mock.patch.object(build_desktop.sys, "platform", "linux"), mock.patch("builtins.print") as shown:
            build_desktop.main(["linux", "--dry-run"])
        self.assertIn("flet build linux", " ".join(" ".join(map(str, c.args)) for c in shown.call_args_list))

    def test_the_packaging_files_cover_every_desktop_system(self):
        import tomllib
        config = tomllib.loads((self.root / "pyproject.toml").read_text())
        macos = config["tool"]["flet"]["macos"]
        self.assertTrue(macos["entitlement"]["com.apple.security.network.client"])             # to reach Ollama on this computer
        self.assertTrue(macos["entitlement"]["com.apple.security.device.audio-input"])
        self.assertIn("NSMicrophoneUsageDescription", macos["info"])
        workflow = (self.root / ".github" / "workflows" / "desktop.yml").read_text()
        for target in ("windows", "macos", "linux"):
            self.assertIn(f"target: {target}", workflow)
        self.assertIn("unittest discover", workflow)                                             # the tests run before a build
        self.assertIn("src/assets/models/*.onnx", (self.root / ".gitignore").read_text())      # the exported networks are build products, not source


class Theme(unittest.TestCase):
    def test_colours_follow_the_report_cut_offs(self):
        self.assertEqual([theme.score_color(v) for v in (90, 85, 70, 59)], [theme.GOOD, theme.GOOD, theme.OK, theme.BAD])
        self.assertEqual([theme.severity_color(s) for s in (0.1, 0.5, 0.9)], [theme.SEVERITY[0], theme.OK, theme.BAD])


if __name__ == "__main__":
    unittest.main()
