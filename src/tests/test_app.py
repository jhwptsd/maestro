"""The Flet app without a screen: the controller (analysis, feedback, chat), the views as control trees, and the App's actions against a stand-in page and
stand-in camera, recorder and file picker. (No Flutter client runs here, so what is checked is the logic and the content of every screen, not pixels.)"""
import asyncio
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import flet as ft
import flet_permission_handler as fph

from helpers import make_video, musicxml, synth, write_wav
from minuet import MIDIS, minuet_musicxml, play_minuet
from pose_fixture import minuet_notes, synth_pose
from test_feedback import FakeOllama, GOOD_ANSWER
from test_ondevice import photo
from maestro.app import theme, widgets as w
from maestro.app.app import App
from maestro.app.controller import Controller, TAKE_MESSAGE, compare_takes
from maestro.app.views import analyzing, charts, home, report as report_view, settings as settings_view
from maestro.app.views.capture import RecordSheet, ScanSheet, allowed, clock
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
        report = self.controller.analyze(seen.append)
        fractions = [i["fraction"] for i in seen]
        self.assertEqual(fractions, sorted(fractions))
        self.assertEqual(seen[-1]["stage"], "done")
        self.assertNotIn("reference", [i["stage"] for i in seen])
        self.assertEqual((report.kind, Path(report.media).name), ("audio", "take.wav"))
        self.assertTrue({"scores", "events", "traces", "unavailable"} <= set(report.data))
        self.assertIn("overall", report.data["scores"])
        self.assertIn("scores_0_to_100", report.digest)
        self.assertIs(self.controller.report, report)

    def test_what_is_needed_is_said(self):
        with self.assertRaisesRegex(InputError, "Choose a recording and a score"):
            self.controller.analyze(lambda info: None)
        self.controller.set_video(self.d / "missing.wav")
        self.controller.set_score(self.d / "missing.musicxml")
        with self.assertRaises(InputError):
            self.controller.analyze(lambda info: None)

    def test_a_take_from_the_camera_and_scanned_pages_become_the_chosen_files(self):
        path = self.controller.save_take(b"RIFFxxxx", ".mp4")
        self.assertEqual((self.controller.video, path.suffix), (str(path), ".mp4"))
        scanned = self.controller.save_scan([photo(), photo()])
        self.assertEqual((self.controller.score, scanned.suffix), (str(scanned), ".pdf"))
        self.controller.set_video(None)
        self.assertFalse(self.controller.ready)

    def test_feedback_and_the_chat_are_kept_on_the_report(self):
        take, score = files(self.d)
        self.controller.set_video(take)
        self.controller.set_score(score)
        report = self.controller.analyze(lambda info: None)
        self.fake.answer = GOOD_ANSWER
        self.assertEqual(self.controller.write_feedback()["text"], GOOD_ANSWER)
        self.assertEqual(report.feedback["text"], GOOD_ANSWER)
        self.fake.answer = "Start with the shift."
        self.assertEqual(self.controller.ask("What first?"), "Start with the shift.")
        self.assertEqual([m["role"] for m in report.chat], ["user", "assistant"])
        self.controller.new_conversation()
        self.assertEqual(report.chat, [])
        report.chat = [{"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}] * 20
        with self.assertRaisesRegex(ollama.LLMError, "got long"):
            self.controller.ask("one more")

    def test_a_phone_without_a_writing_model_is_told_what_is_true(self):
        take, score = files(self.d)
        self.controller.set_video(take)
        self.controller.set_score(score)
        self.controller.analyze(lambda info: None)
        caps = {"ffmpeg": False, "pitch_crepe": False, "pose": False, "scan_reader": False, "scan_cleaner": True, "mobile": True}
        with mock.patch.object(ollama, "BASE_URL", "http://127.0.0.1:1"), mock.patch("maestro.utils.capabilities.detect", return_value=caps):
            with self.assertRaisesRegex(ollama.LLMError, "this phone cannot run one yet"):
                self.controller.write_feedback()
        with mock.patch.object(ollama, "BASE_URL", "http://127.0.0.1:1"):                          # a computer is told to start Ollama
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

    def test_home_offers_what_the_device_can_do_and_enables_analyze_only_when_ready(self):
        app = self.app()
        screen = home.build(app)
        text = w.texts(screen)
        for expected in ("Feedback from a teacher who listens.", "Record now", "Choose a recording", "Scan the sheet music", "Choose a score file", "Analyze my playing"):
            self.assertIn(expected, text)
        analyze = next(c for c in w.walk(screen) if isinstance(c, ft.Container) and c.on_click is None and c.gradient and "Analyze my playing" in w.texts(c))
        self.assertEqual(analyze.opacity, 0.4)                                                    # dimmed and inert until both are chosen
        self.controller.set_video(self.d / "take.wav")
        self.controller.set_score(self.d / "s.musicxml")
        ready = next(c for c in w.walk(home.build(app)) if isinstance(c, ft.Container) and c.gradient and "Analyze my playing" in w.texts(c))
        self.assertIsNotNone(ready.on_click)
        self.assertEqual(ready.opacity, 1)
        self.assertNotIn("Record now", w.texts(home.build(app)))                                  # chosen files replace the choices
        self.assertIn("take.wav", w.texts(home.build(app)))

    def test_a_phone_is_told_what_it_cannot_do_and_scanning_is_disabled_without_the_reader(self):
        caps = {"ffmpeg": False, "pitch_crepe": False, "pose": False, "scan_reader": False, "scan_cleaner": True, "mobile": True}
        with mock.patch("maestro.utils.capabilities.detect", return_value=caps):
            text = w.texts(home.build(self.app()))
        self.assertIn("On this device", text)
        self.assertTrue(any("Not available here" in t and "body movement" in t for t in text))
        self.assertIn("A WAV file (other formats need ffmpeg)", text)
        self.assertTrue(any("music reader (Audiveris)" in t for t in text))

    def test_the_progress_screen_never_goes_back_and_eases_inside_a_stage(self):
        screen = analyzing.Analyzing()
        screen.update({"stage": "pitch", "label": "Finding the pitch", "fraction": 0.3, "ceiling": 0.5})
        first = screen.shown
        screen.update({"stage": "pitch", "label": "Finding the pitch", "fraction": 0.2, "ceiling": 0.5})
        self.assertEqual(screen.shown, first)                                                    # a lower report cannot move it back
        screen.since -= 30
        screen.tick()
        self.assertTrue(0.45 < screen.shown <= 0.5)                                              # creeps towards the end of the stage, not past it
        self.assertEqual((screen.percent.value, screen.label.value), (f"{round(screen.shown * 100)}%", "Finding the pitch"))

    def test_settings_show_the_model_the_downloads_and_the_device(self):
        state = self.controller.model_state()
        text = w.texts(settings_view.build(self.app(), state))
        for expected in ("Written feedback", "Using llama3.2:3b.", "In use", "Download", "This device", "Any video or audio format"):
            self.assertIn(expected, text)
        stopped = w.texts(settings_view.build(self.app(), {"running": False, "model": None, "installed": [], "suggested": []}))
        self.assertIn("Ollama is not running", stopped)

    def test_the_device_check_card_lists_what_worked_and_what_did_not(self):
        from maestro.utils import selftest
        results = [{"name": "Pitch tracker (YIN)", "ok": True, "core": True, "seconds": 0.1, "detail": "A4 found within 0.3 cents"},
                   {"name": "Body movement (VioPose)", "ok": False, "core": False, "seconds": 0.0, "detail": "RuntimeError: VioPose is not installed"}]
        text = w.texts(settings_view.build(self.app(), self.controller.model_state(), results))
        for expected in ("Check this device", "Pitch tracker (YIN)", "A4 found within 0.3 cents", "RuntimeError: VioPose is not installed", "The core works here"):
            self.assertIn(expected, text)
        failing = results + [{"name": "Whole analysis of a piece", "ok": False, "core": True, "seconds": 1.0, "detail": "ImportError: scipy"}]
        self.assertIn("Something the phone app needs does not work", w.texts(settings_view.build(self.app(), self.controller.model_state(), failing)))
        self.assertNotIn("The core works here", w.texts(settings_view.build(self.app(), self.controller.model_state())))                # before it is run
        self.assertTrue(selftest.core_ok(results) and not selftest.core_ok(failing))

    def test_report_screen_shows_scores_bars_events_and_a_chat(self):
        take, score = files(self.d)
        self.controller.set_video(take)
        self.controller.set_score(score)
        data = self.controller.analyze(lambda info: None)
        app = SimpleNamespace(controller=self.controller, run=lambda *a, **k: None, home=lambda: None)
        view = report_view.Report(app, data)
        text = w.texts(view.control)
        for expected in ("Your report", "Overall", "What to work on", "Ask your teacher", "Live traces", "Bar by bar", "Most important moments"):
            self.assertIn(expected, text)
        self.assertTrue(any(t.startswith("Bar ") for t in text))                                  # events name their bar
        view.show_feedback("First paragraph.\n\nSecond paragraph.")
        self.assertEqual(w.texts(view.feedback_box), ["First paragraph.", "Second paragraph."])
        view.show_feedback(error="Ollama is not running at http://localhost:11434.")
        self.assertIn("Ollama is not running at http://localhost:11434.", w.texts(view.feedback_box))
        self.assertIn("Writing feedback...", (view.show_feedback(), w.texts(view.feedback_box))[1])
        self.assertEqual(len(view.charts.controls), 3)                                           # pitch, loudness, per-note error (no pose here)
        self.assertIsNone(view.skeleton)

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

    def test_the_skeleton_follows_the_time_and_the_video_gets_a_pose_when_there_is_one(self):
        d = self.d
        (d / "m.musicxml").write_text(minuet_musicxml())
        write_wav(d / "a.wav", play_minuet())
        make_video(d / "v.mp4", d / "a.wav", 18)
        save_pose(synth_pose(minuet_notes(), with_bow=True), d / "pose.json")
        from maestro import analyze
        from maestro.gui.player import player_data
        perf = analyze(d / "v.mp4", d / "m.musicxml", d / "out", pose_file=d / "pose.json", pitch_backend="yin")
        data = player_data(perf, str(perf.video), "video")
        skeleton = charts.Skeleton(data["pose"])
        shapes = list(skeleton.canvas.shapes)
        self.assertTrue(shapes)
        first = [getattr(s, "x1", getattr(s, "x", None)) for s in shapes]
        skeleton.set_time(8.0)
        self.assertEqual(skeleton.frame, round(8.0 * data["pose"]["fps"]))
        self.assertTrue(all(a is b for a, b in zip(shapes, skeleton.canvas.shapes)) and len(shapes) == len(skeleton.canvas.shapes))      # the same shapes, moved: not new ones
        self.assertNotEqual([getattr(s, "x1", getattr(s, "x", None)) for s in skeleton.canvas.shapes], first)
        drawn = [s for s in skeleton.canvas.shapes if getattr(s, "x1", getattr(s, "x", None)) != skeleton.OFF]
        self.assertTrue(drawn)
        self.assertTrue(all(0 <= getattr(s, "x1", getattr(s, "x", 0)) <= skeleton.SIZE * 2 + 20 for s in drawn))        # inside the canvas
        all_charts = charts.Charts(data["traces"])
        self.assertEqual(len(all_charts.controls), 4)                                            # + the bow
        all_charts.set_time(5.0)
        self.assertEqual(all_charts.time, 5.0)                                                    # the playheads moved


class AppActions(WithApp):
    def make(self):
        page = FakePage()
        app = App(page, self.controller)
        return page, app

    def test_choosing_files_updates_the_home_screen(self):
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
        app.picker = SimpleNamespace(pick_files=lambda **kw: _result([SimpleNamespace(path=None)]))
        asyncio.run(app.pick_score())
        self.assertIsNone(self.controller.score)
        self.assertTrue(any(isinstance(d_, ft.SnackBar) for d_ in page.dialogs))                 # told to choose a file on the device

    def test_the_analysis_runs_behind_a_progress_screen_and_ends_on_the_report_with_the_feedback_started(self):
        page, app = self.make()
        take, score = files(self.d)
        self.controller.set_video(take)
        self.controller.set_score(score)
        asyncio.run(app.start_analysis())
        self.assertIn("Your report", w.texts(page.controls[-1]))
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
        app.home()                                                                                # leaving the report stops its sync loop
        self.assertFalse(view.alive)
        self.assertIsNone(app.report_view)

    def test_unusable_files_send_the_user_back_with_the_reason(self):
        page, app = self.make()
        self.controller.set_video(self.d / "missing.wav")
        self.controller.set_score(self.d / "missing.musicxml")
        asyncio.run(app.start_analysis())
        self.assertIn("Analyze my playing", w.texts(page.controls[-1]))                          # back on the home screen
        self.assertTrue(any(isinstance(d_, ft.SnackBar) for d_ in page.dialogs))

    def test_recording_asks_permission_records_wav_and_hands_over_the_file(self):
        page, app = self.make()
        calls = []

        class Recorder:
            async def start_recording(self, output_path, configuration):
                calls.append(("start", output_path, configuration.encoder.value))

            async def stop_recording(self):
                calls.append(("stop",))
                return str(self.path)
        recorder = Recorder()
        recorder.path = self.d / "take.wav"
        write_wav(recorder.path, synth([(69, 0.2, 1.0)]))
        app.permissions = SimpleNamespace(request=lambda p: _result(fph.PermissionStatus.GRANTED))
        got = []
        sheet = RecordSheet(app, False, got.append, recorder=recorder)
        asyncio.run(sheet.open())
        self.assertEqual(page.dialogs, [sheet.dialog])
        asyncio.run(sheet.toggle())
        self.assertEqual(calls[0][2], "wav")                                                      # WAV: readable without ffmpeg
        self.assertTrue(sheet.recording)
        asyncio.run(sheet.toggle())
        self.assertEqual(got, [str(recorder.path)])
        self.assertEqual([c[0] for c in calls], ["start", "stop"])

    def test_a_refused_permission_is_explained_and_nothing_opens(self):
        page, app = self.make()
        app.permissions = SimpleNamespace(request=lambda p: _result(fph.PermissionStatus.PERMANENTLY_DENIED))
        asyncio.run(RecordSheet(app, False, lambda p: None).open())
        self.assertEqual([type(d_) for d_ in page.dialogs], [ft.SnackBar])
        self.assertIn("microphone", w.texts(page.dialogs[0].content)[0])
        self.assertTrue(asyncio.run(allowed(SimpleNamespace(request=lambda p: _boom()), fph.Permission.CAMERA)))          # no permission system: fine

    def test_video_recording_uses_the_camera_and_saves_the_bytes(self):
        page, app = self.make()
        app.permissions = SimpleNamespace(request=lambda p: _result(fph.PermissionStatus.GRANTED))
        camera = FakeCamera(video=b"\x00\x00\x00\x18ftypmp42 video")
        got = []
        sheet = RecordSheet(app, True, got.append, camera=camera)
        asyncio.run(sheet.open())
        self.assertEqual(camera.initialized[0].lens_direction.value, "front")
        asyncio.run(sheet.toggle())
        asyncio.run(sheet.toggle())
        self.assertEqual(Path(got[0]).suffix, ".mp4")
        self.assertEqual(Path(got[0]).read_bytes(), camera.video)
        self.assertEqual(self.controller.video, got[0])

    def test_scanning_takes_photos_and_hands_over_one_cleaned_file(self):
        page, app = self.make()
        app.permissions = SimpleNamespace(request=lambda p: _result(fph.PermissionStatus.GRANTED))
        camera = FakeCamera(picture=photo())
        got = []
        sheet = ScanSheet(app, got.append, camera=camera)
        asyncio.run(sheet.open())
        self.assertEqual(camera.initialized[0].lens_direction.value, "back")                      # the back camera for paper
        self.assertTrue(sheet.use.disabled)
        asyncio.run(sheet.shoot())
        self.assertEqual((sheet.use.disabled, sheet.use.content), (False, "Use 1 page"))
        asyncio.run(sheet.shoot())
        self.assertEqual(sheet.use.content, "Use 2 pages")
        asyncio.run(sheet.finish())
        self.assertEqual(Path(got[0]).suffix, ".pdf")
        self.assertEqual(self.controller.score, got[0])                                           # the controller made the file and chose it
        self.assertTrue(Path(got[0]).is_file())

    def test_the_device_check_runs_the_real_checks_and_shows_them(self):
        page, app = self.make()
        asyncio.run(app.device_check())
        text = w.texts(page.controls[-1])
        self.assertIn("Whole analysis of a piece", text)
        self.assertIn("The core works here", text)

    def test_clock(self):
        self.assertEqual((clock(5), clock(65), clock(600)), ("0:05", "1:05", "10:00"))


class FakeCamera:
    def __init__(self, video=b"", picture=b""):
        self.video, self.picture, self.initialized = video, picture, []

    async def get_available_cameras(self):
        return [SimpleNamespace(name="b", lens_direction=ft.Colors and __import__("flet_camera").CameraLensDirection.BACK),
                SimpleNamespace(name="f", lens_direction=__import__("flet_camera").CameraLensDirection.FRONT)]

    async def initialize(self, description, preset, enable_audio=True):
        self.initialized.append(description)

    async def start_video_recording(self):
        pass

    async def stop_video_recording(self):
        return self.video

    async def take_picture(self):
        return self.picture


async def _result(value):
    return value


async def _boom():
    raise RuntimeError("no permission system here")


class Packaging(unittest.TestCase):
    def test_the_entry_point_and_the_phone_requirements_are_in_place(self):
        root = Path(__file__).resolve().parents[2]
        self.assertIn("ft.run(main)", (root / "src" / "main.py").read_text())
        phone = (root / "src" / "requirements.txt").read_text()
        for needed in ("numpy", "scipy", "Pillow", "flet-camera", "flet-audio-recorder", "flet-video"):
            self.assertIn(needed, phone)
        names = [line.split("#")[0].strip() for line in phone.splitlines() if line.split("#")[0].strip()]
        for impossible in ("torch", "tensorflow", "librosa"):
            self.assertNotIn(impossible, [n.split(">")[0].split(";")[0].strip() for n in names])
        runtime = next(n for n in names if n.startswith("onnxruntime"))                  # on a computer only: a phone has no wheel for it
        self.assertIn("sys_platform", runtime)
        self.assertNotIn("ios", runtime)
        import tomllib
        config = tomllib.loads((root / "pyproject.toml").read_text())
        self.assertEqual(config["tool"]["flet"]["app"]["path"], "src")
        self.assertIn("NSMicrophoneUsageDescription", config["tool"]["flet"]["ios"]["info"])
        self.assertIn("app", config["project"]["optional-dependencies"])


class FakeTime:
    def __init__(self):
        self.t = 100.0

    def __call__(self):
        return self.t


class TakesAndReference(WithApp):
    """The professional recording chosen on the home screen, and playing again inside the conversation."""

    def two_takes(self, second_in_tune=True):
        (self.d / "s.musicxml").write_text(minuet_musicxml(100))
        write_wav(self.d / "first.wav", play_minuet(bars=slice(2, 5), jitter=0.01, tuning_cents=45))                     # sharp and a little uneven
        write_wav(self.d / "second.wav", play_minuet(bars=slice(2, 5), jitter=0.0, tuning_cents=0 if second_in_tune else 45))
        self.controller.set_video(self.d / "first.wav")
        self.controller.set_score(self.d / "s.musicxml")
        report = self.controller.analyze(lambda info: None)
        take = self.controller.add_take(self.d / "second.wav", lambda info: None)
        return report, take

    def test_the_home_screen_offers_the_reference_and_remembers_the_choice(self):
        app = SimpleNamespace(controller=self.controller, run=lambda *a, **k: None, settings=lambda: None, home=lambda: None)
        text = w.texts(home.build(app))
        self.assertIn("3  A professional recording (optional)", text)
        self.assertIn("Choose a professional recording", text)
        self.controller.set_reference(self.d / "pro.wav")
        text = w.texts(home.build(app))
        self.assertIn("pro.wav", text)
        self.assertNotIn("Choose a professional recording", text)
        self.controller.set_reference(None)
        self.assertIsNone(self.controller.reference)

    def test_choosing_the_reference_on_the_desktop_sets_it(self):
        page = FakePage()
        app = App(page, self.controller)
        app.picker = SimpleNamespace(pick_files=lambda **kw: _result([SimpleNamespace(path=str(self.d / "pro.wav"))]))
        asyncio.run(app.pick_reference())
        self.assertEqual(self.controller.reference, str(self.d / "pro.wav"))
        self.assertIn("pro.wav", w.texts(page.controls[-1]))

    def test_the_analysis_with_a_reference_shows_the_stage_and_puts_the_differences_among_the_events(self):
        from test_reference import with_orchestra
        take, score = files(self.d)
        write_wav(self.d / "pro.wav", with_orchestra(play_minuet(bpm=80, vibrato_cents=25, jitter=0.01, seed=3)))
        self.controller.set_video(take)
        self.controller.set_score(score)
        self.controller.set_reference(self.d / "pro.wav")
        stages = []
        report = self.controller.analyze(lambda info: stages.append(info["stage"]))
        self.assertIn("reference", stages)
        self.assertTrue(any(e["module"] == "reference" for e in report.data["events"]))
        self.controller.set_reference(None)
        stages.clear()
        self.controller.analyze(lambda info: stages.append(info["stage"]))
        self.assertNotIn("reference", stages)

    def test_a_reference_that_cannot_be_used_says_why_on_the_report(self):
        take, score = files(self.d)
        write_wav(self.d / "other.wav", synth([(60 + (i * 5) % 17, 0.3 + 0.5 * i, 0.4) for i in range(32)]))
        for path, expected in ((self.d / "other.wav", "does not match the score"),):
            self.controller.set_video(take)
            self.controller.set_score(score)
            self.controller.set_reference(path)
            report = self.controller.analyze(lambda info: None)
            self.assertIn(expected, report.data["unavailable"]["reference"])
            view = report_view.Report(SimpleNamespace(controller=self.controller, run=lambda *a, **k: None, home=lambda: None), report)
            self.assertTrue(any(t.startswith("Professional comparison: ") and "does not match the score" in t for t in w.texts(view.control)))

    def test_comparing_takes_names_what_was_fixed_what_remains_and_what_is_new(self):
        def data(scores, *events):
            return {"scores": scores, "events": [{"module": m, "category": c, "measure": bar, "severity": s} for m, c, bar, s in events]}
        before = data({"intonation": 60.0, "rhythm": 90.0, "overall": 75.0}, ("intonation", "sharp", 4, 0.8), ("intonation", "sharp", 7, 0.7), ("rhythm", "late", 3, 0.5),
                      ("tone", "scratchy", 5, 0.4), ("reference", "tempo_vs_reference", 4, 0.4), ("rhythm", "tiny", 1, 0.05))
        after = data({"intonation": 85.0, "rhythm": 88.0, "overall": 86.0}, ("intonation", "sharp", 7, 0.3), ("rhythm", "late", 3, 0.55), ("tone", "scratchy", 5, 0.75),
                     ("rhythm", "rushed", 9, 0.5))
        got = compare_takes(before, after)
        self.assertEqual(got["scores"], {"before": {"intonation": 60, "rhythm": 90, "overall": 75}, "after": {"intonation": 85, "rhythm": 88, "overall": 86}})
        self.assertEqual([(i["skill"], i["kind"], i["bar"]) for i in got["resolved"]], [("intonation", "sharp", 4)])          # gone
        self.assertEqual([(i["bar"], i["severity_before"], i["severity_after"]) for i in got["improved"]], [(7, 0.7, 0.3)])
        self.assertEqual([(i["skill"], i["bar"]) for i in got["worse"]], [("tone", 5)])
        self.assertEqual([(i["skill"], i["bar"]) for i in got["unchanged"]], [("rhythm", 3)])
        self.assertEqual([(i["kind"], i["bar"]) for i in got["new"]], [("rushed", 9)])
        self.assertNotIn("tempo_vs_reference", json.dumps(got))                                                                 # the professional comparison is for take 1 only
        self.assertNotIn("tiny", json.dumps(got))                                                                               # trivial problems are not worth mentioning

    def test_a_second_take_is_analysed_added_and_compared_with_the_first(self):
        report, take = self.two_takes()
        self.assertEqual([t.label for t in report.takes], ["Take 1", "Take 2"])
        self.assertIs(report.takes[1], take)
        self.assertEqual(report.index, 0)                                                      # the screen stays on take 1 until asked
        scores = report.follow_up["scores"]
        self.assertGreater(scores["after"]["intonation"], scores["before"]["intonation"])     # in tune now
        self.assertTrue(report.follow_up["resolved"] or report.follow_up["improved"])
        card = report.log[-1]
        self.assertEqual((card["kind"], card["index"], card["label"]), ("take", 1, "Take 2"))
        self.assertIn("intonation", [m for m, b, a in card["changes"]])
        self.assertNotIn("overall", [m for m, b, a in card["changes"]])
        report.index = 1
        self.assertEqual(report.media, take.media)                                             # the screen's data follow the chosen take

    def test_the_teacher_is_told_about_the_new_take_in_the_chat(self):
        report, take = self.two_takes()
        self.fake.answer = "You fixed the sharpness in the middle bars; now keep the tempo steady."
        reply = self.controller.ask(TAKE_MESSAGE)
        self.assertEqual(reply, self.fake.answer)
        sent = self.fake.chats()[-1]["body"]["messages"]
        system = sent[0]["content"]
        self.assertIn("Measurements of the latest take", system)                                  # the NEW take's numbers
        self.assertIn("How the latest take compares with the take before", system)
        self.assertIn('"resolved"', system)
        self.assertIn("scores", system)
        self.assertEqual(sent[-1]["content"], TAKE_MESSAGE)
        self.assertEqual([e["kind"] for e in report.log[-3:]], ["take", "me", "ai"])
        self.assertIn(json.dumps(prompts.compact(report.takes[-1].digest)["scores_0_to_100"], separators=(",", ":")), system)     # the NEW take's own scores

    def test_the_conversation_screen_shows_the_take_and_switches_between_takes(self):
        report, take = self.two_takes()
        self.controller.ask("Did it get better?")
        page = FakePage()
        app = App(page, self.controller)
        app.report()
        screen = page.controls[-1]
        text = w.texts(screen)
        self.assertIn("Play it again", [getattr(c, "content", None) for c in w.walk(screen) if isinstance(c, ft.FilledTonalButton)])
        self.assertIn("Take 2 added", text)
        self.assertTrue(any(t.startswith("intonation ") and ">" in t for t in text))            # how a score moved
        self.assertIn("Did it get better?", text)
        self.assertIn("Take 1", text)                                                           # the chips to switch (also found in the take row)
        self.assertIn("What to work on (take 1)", text)
        app.report(1)
        self.assertEqual(self.controller.report.index, 1)
        self.assertEqual(app.report_view.data, report.takes[1].data)

    def test_playing_again_from_the_app_runs_the_analysis_and_has_the_teacher_answer(self):
        page = FakePage()
        app = App(page, self.controller)
        take, score = files(self.d)
        self.controller.set_video(take)
        self.controller.set_score(score)
        asyncio.run(app.start_analysis())
        write_wav(self.d / "again.wav", play_minuet(bars=slice(2, 5), jitter=0.0))
        self.fake.answer = "Much steadier. Keep that bow speed."
        asyncio.run(app.add_take(str(self.d / "again.wav")))
        self.assertEqual(len(self.controller.report.takes), 2)
        log = self.controller.report.log
        self.assertEqual([e["kind"] for e in log], ["take", "me", "ai"])
        self.assertEqual(log[-1]["text"], "Much steadier. Keep that bow speed.")
        self.assertEqual(page.dialogs and [type(d_) for d_ in page.dialogs if isinstance(d_, ft.AlertDialog)], [])          # the progress window was closed
        self.assertIn("Take 2 added", w.texts(app.report_view.log))
        asyncio.run(app.retake())                                                                # the choice dialog opens
        self.assertIn("Play it again", w.texts(page.dialogs[-1]))
        self.assertTrue({"Record now", "Choose a recording"} <= set(w.texts(page.dialogs[-1].content)))

    def test_an_unusable_new_take_is_explained_and_changes_nothing(self):
        page = FakePage()
        app = App(page, self.controller)
        take, score = files(self.d)
        self.controller.set_video(take)
        self.controller.set_score(score)
        asyncio.run(app.start_analysis())
        asyncio.run(app.add_take(str(self.d / "missing.wav")))
        self.assertEqual(len(self.controller.report.takes), 1)
        self.assertTrue(any(isinstance(d_, ft.SnackBar) for d_ in page.dialogs))


class InTimeWithTheVideo(unittest.TestCase):
    """views/sync.py: the charts and the skeleton follow the video's own position, extrapolated locally between its events."""

    def setUp(self):
        from maestro.app.views.sync import PlaybackClock
        self.now = FakeTime()
        self.clock = PlaybackClock(self.now)

    def advance(self, seconds):
        self.now.t += seconds

    def test_while_playing_the_clock_runs_on_by_itself_and_a_pause_holds_it(self):
        self.clock.sample(5.0)
        self.assertEqual(self.clock.time(), 5.0)                                            # not playing yet: it holds
        self.clock.set_playing(True)
        self.advance(0.2)
        self.assertAlmostEqual(self.clock.time(), 5.2, places=3)                           # runs without being asked anything
        self.advance(3.0)                                                                   # however long the player is silent
        self.assertAlmostEqual(self.clock.time(), 8.2, places=3)                           # (it does not freeze: the first version did)
        self.clock.set_playing(False)
        held = self.clock.time()
        self.advance(5.0)
        self.assertEqual(self.clock.time(), held)
        self.clock.sample(20.0)                                                              # a position while paused (the user dragged the slider) is taken as it is
        self.assertEqual(self.clock.time(), 20.0)
        self.clock.set_playing(True)
        self.advance(0.5)
        self.assertAlmostEqual(self.clock.time(), 20.5, places=3)

    def test_a_late_or_early_answer_nudges_the_clock_and_never_makes_it_jump(self):
        self.clock.sample(10.0)
        self.clock.set_playing(True)
        worst = 0.0
        for k in range(1, 40):
            self.advance(0.25)
            self.clock.sample(10.0 + 0.25 * k + (0.06 if k % 2 else -0.06))                  # an uneven player: +-60 ms
            worst = max(worst, abs(self.clock.time() - (10.0 + 0.25 * k)))
        self.assertLess(worst, 0.04)                                                         # the screen sees a smooth clock, not the noise
        truth = 10.0 + 0.25 * 39                                                              # where the player really is, as the loop ends
        steps = []
        for _ in range(12):                                                                   # now the clock is 200 ms off and the player keeps saying so
            self.advance(0.25)
            truth += 0.25
            before = abs(self.clock.time() - truth)
            self.clock.sample(truth + 0.0)
            steps.append((before, abs(self.clock.time() - truth)))
        self.assertTrue(all(after <= before for before, after in steps))                      # every answer brings it closer
        self.assertLess(steps[-1][1], 0.02)                                                    # and it ends on the player's own time

    def test_a_big_difference_is_a_seek_and_is_followed_at_once(self):
        self.clock.sample(10.0)
        self.clock.set_playing(True)
        self.advance(0.25)
        self.clock.sample(30.0)                                                              # the user dragged the slider
        self.assertAlmostEqual(self.clock.time(), 30.0, places=3)
        self.clock.seek(42.0)                                                                # the app moved the video and plays it
        self.advance(0.2)
        self.assertAlmostEqual(self.clock.time(), 42.2, places=3)

    def test_an_answer_is_true_for_the_moment_it_was_taken_not_the_moment_it_arrived(self):
        self.clock.set_playing(True)
        asked = self.now.t
        self.advance(0.3)                                                                    # the answer took 300 ms to come back
        self.clock.sample(7.0, (asked + self.now.t) / 2)                                    # ... so it describes the moment halfway
        self.assertAlmostEqual(self.clock.time(), 7.15, delta=0.06)                         # and now the video is 150 ms further on

    def test_positions_arrive_as_durations_numbers_or_nonsense(self):
        from maestro.app.views.sync import seconds_of
        self.assertEqual(seconds_of(ft.Duration(milliseconds=2500)), 2.5)
        self.assertEqual(seconds_of(1500), 1.5)
        self.assertEqual(seconds_of("750"), 0.75)
        self.assertIsNone(seconds_of(None))
        self.assertIsNone(seconds_of("soon"))

    def test_the_playhead_moves_a_small_line_and_never_the_chart(self):
        data = {"pitch": {"t": [0.0, 5.0, 10.0], "midi": [60, 62, 64], "score": [{"start": 0, "end": 10, "midi": 60}]}, "loudness": {"t": [], "db": []}, "notes": []}
        charts_ = charts.Charts(data)
        title, stack = charts_.controls[0]
        chart, head = stack.controls
        before = [(len(s.points), s.points[0].x) for s in chart.data_series]
        self.assertEqual(head.left, charts_.AXIS)                                            # at the start before the chart has been laid out
        charts_._resized(0, 540.0)                                                           # the chart reports its width
        charts_.set_time(5.0)
        self.assertAlmostEqual(head.left, charts_.AXIS + 0.5 * (540.0 - charts_.AXIS))      # halfway along the plot area
        charts_.set_time(99.0)
        self.assertAlmostEqual(head.left, 540.0)                                              # clamped to the end
        self.assertEqual([(len(s.points), s.points[0].x) for s in chart.data_series], before)    # the series were not touched

    def test_the_report_asks_the_player_and_corrects_for_the_time_the_answer_took(self):
        controller = Controller(Path(tempfile.mkdtemp()))
        take, score = files(Path(tempfile.mkdtemp()))
        controller.set_video(take)
        controller.set_score(score)
        with mock.patch.dict("os.environ", {"MAESTRO_CONFIG": tempfile.mkdtemp()}):
            data = controller.analyze(lambda info: None)
        view = report_view.Report(SimpleNamespace(controller=controller, run=lambda *a, **k: None, home=lambda: None), data)
        state = {"start": None, "playing": True}

        async def position():
            import time
            if state["start"] is None:
                state["start"] = time.monotonic()
            await asyncio.sleep(0.05)                                                        # the answer takes a while
            return ft.Duration(milliseconds=int(1000 * (3.0 + time.monotonic() - state["start"] - (0.025 if state["playing"] else 0))))

        async def playing():
            return state["playing"]
        view.video.get_current_position, view.video.is_playing = position, playing

        async def run():
            task = asyncio.create_task(view.watch())
            await asyncio.sleep(1.0)
            running = (view.clock.is_playing, view.clock.time())
            state["playing"] = False
            await asyncio.sleep(1.2)
            view.alive = False
            await task
            return running, view.clock.is_playing
        (was_playing, at), now_playing = asyncio.run(run())
        self.assertTrue(was_playing)
        self.assertTrue(3.8 < at < 4.4, at)                                                  # about 3 s + the second that went by
        self.assertFalse(now_playing)                                                        # it noticed the pause

    def test_the_sync_nudge_is_saved_limited_and_shown_in_settings(self):
        from maestro.app import preferences
        from maestro.app.views import settings as settings_view
        with tempfile.TemporaryDirectory() as tmp, mock.patch.dict("os.environ", {"MAESTRO_CONFIG": tmp}):
            self.assertEqual(preferences.sync_nudge(), 0.0)
            preferences.set(preferences.SYNC_NUDGE_MS, 125)
            self.assertEqual(preferences.sync_nudge(), 0.125)
            preferences.set(preferences.SYNC_NUDGE_MS, 9999)
            self.assertEqual(preferences.sync_nudge(), 0.4)                                   # kept within +-400 ms
            preferences.set("other", 1)
            self.assertEqual(preferences.get(preferences.SYNC_NUDGE_MS), 9999)                # other settings are kept
            (Path(tmp) / "app.json").write_text("{broken")
            self.assertEqual(preferences.sync_nudge(), 0.0)                                   # a damaged file means the default
            text = w.texts(settings_view.sync_card())
        self.assertIn("Charts and skeleton in time with the video", text)
        self.assertIn("+0 ms", text)

    def test_the_drawing_is_placed_by_the_nudge(self):
        from maestro.app import preferences
        controller = Controller(Path(tempfile.mkdtemp()))
        take, score = files(Path(tempfile.mkdtemp()))
        controller.set_video(take)
        controller.set_score(score)
        with tempfile.TemporaryDirectory() as tmp, mock.patch.dict("os.environ", {"MAESTRO_CONFIG": tmp}):
            data = controller.analyze(lambda info: None)
            preferences.set(preferences.SYNC_NUDGE_MS, 200)
            view = report_view.Report(SimpleNamespace(controller=controller, run=lambda *a, **k: None, home=lambda: None), data)
            view.clock.sample(5.0)

            async def run():
                task = asyncio.create_task(view.sync())
                await asyncio.sleep(0.2)
                view.alive = False
                await task
            asyncio.run(run())
        self.assertAlmostEqual(view.charts.time, 5.2, places=2)                               # 200 ms ahead of the clock

    def test_the_report_feeds_the_clock_from_the_players_events(self):
        take, score = files(Path(tempfile.mkdtemp()))
        controller = Controller(Path(tempfile.mkdtemp()))
        controller.set_video(take)
        controller.set_score(score)
        with mock.patch.dict("os.environ", {"MAESTRO_CONFIG": tempfile.mkdtemp()}):
            data = controller.analyze(lambda info: None)
        view = report_view.Report(SimpleNamespace(controller=controller, run=lambda *a, **k: None, home=lambda: None), data)
        self.assertIs(view.video.on_position_change.__self__, view)
        view.on_position(SimpleNamespace(data=ft.Duration(milliseconds=4000)))
        self.assertAlmostEqual(view.clock.anchor, 4.0, places=1)
        view.on_position(SimpleNamespace(data=None))                                          # nonsense is ignored
        self.assertAlmostEqual(view.clock.anchor, 4.0, places=1)


class DesktopShell(unittest.TestCase):
    """The pieces of the Windows / macOS / Linux app that can be checked without building it (a build needs Flutter on each system)."""
    root = Path(__file__).resolve().parents[2]

    def test_the_window_is_sized_on_a_computer_and_left_alone_elsewhere(self):
        from maestro.app import app as app_module
        for platform, sized in ((ft.PagePlatform.WINDOWS, True), (ft.PagePlatform.MACOS, True), (ft.PagePlatform.LINUX, True), (ft.PagePlatform.IOS, False),
                                (ft.PagePlatform.ANDROID, False)):
            page = SimpleNamespace(platform=platform, window=SimpleNamespace(width=None, height=None, min_width=None, min_height=None))
            app_module.desktop_window(page)
            self.assertEqual((page.window.width, page.window.height, page.window.min_width) if sized else page.window.width,
                             (*app_module.DESKTOP_SIZE, app_module.DESKTOP_MIN[0]) if sized else None, platform)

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
        self.assertEqual([theme.severity_color(s) for s in (0.1, 0.5, 0.9)], ["#d9b13b", theme.OK, theme.BAD])


if __name__ == "__main__":
    unittest.main()
