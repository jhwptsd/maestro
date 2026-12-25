# The instrument setting: the table, the pitch limits, reading the right part of a score, octaves, the teacher's words and the whole analysis on each instrument.
import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from helpers import SR, make_video, musicxml, synth, write_wav
from pose_fixture import minuet_notes, synth_pose
from minuet import minuet_musicxml, play_minuet
from test_reference import with_orchestra

import maestro
from maestro import _pitch_options, analyze, instruments
from maestro.utils.errors import PoseUnavailableError
from maestro.assessment import intonation
from maestro.assessment.events import Context
from maestro.assessment.posture import assess_posture
from maestro.feedback import chat, prompts
from maestro.utils import capabilities
from maestro.vision import mediapipe_pose
from maestro.vision.hand_tracking import track_hands
from maestro.vision.motion_features import extract_motion
from maestro.vision.pose_estimation import pose_model
from maestro.vision.pose_io import VIOPOSE_JOINTS, Pose
from maestro.vision.visual_pitch import distance_from_nut_mm, estimate_visual_pitch, semitones_above_open
from maestro.preprocessing.score import fit_octave
from maestro.score.musicxml import parse_musicxml

SCALES = {"violin": [67, 69, 71, 72, 74, 76, 79, 81], "viola": [48, 50, 52, 53, 55, 57, 59, 60],
          "cello": [36, 38, 40, 41, 43, 45, 47, 48], "bass": [28, 30, 32, 33, 35, 37, 39, 40]}
INJECTED = [-20, -10, 0, 10, 20, 0, -10, 10]                  # cents off, per note


def part(pid, name, midi, extra=""):
    """A one-note-per-measure MusicXML part (the pitch as written: `extra` goes in <attributes>)."""
    octave, step = midi // 12 - 1, ["C", "C", "D", "D", "E", "F", "F", "G", "G", "A", "A", "B"][midi % 12]
    alter = "<alter>1</alter>" if midi % 12 in (1, 3, 6, 8, 10) else ""
    return (f'<score-part id="{pid}"><part-name>{name}</part-name></score-part>',
            f'<part id="{pid}"><measure number="1"><attributes><divisions>1</divisions>{extra}</attributes>'
            f'<note><pitch><step>{step}</step>{alter}<octave>{octave}</octave></pitch><duration>4</duration></note></measure></part>')


def score(*parts):
    return ('<?xml version="1.0"?><score-partwise version="3.1"><part-list>' + "".join(p[0] for p in parts) + "</part-list>" + "".join(p[1] for p in parts) + "</score-partwise>")


class Table(unittest.TestCase):
    def test_every_instrument_has_a_consistent_range(self):
        for inst in instruments.INSTRUMENTS.values():
            self.assertTrue(inst.min_midi <= min(inst.open_strings) and max(inst.open_strings) < inst.max_midi, inst.name)
            self.assertEqual(list(inst.open_strings), sorted(inst.open_strings))
            if inst.fmin:                                                                  # the lowest open string lies above the pitch search floor
                self.assertLess(inst.fmin, 440 * 2 ** ((inst.open_strings[0] - 69) / 12))
        self.assertEqual([i.open_strings[0] for i in instruments.INSTRUMENTS.values()], [55, 48, 36, 28])      # G3 C3 C2 E1

    def test_names_and_the_unknown(self):
        self.assertEqual(instruments.get().name, "violin")
        self.assertEqual(instruments.get(" Double Bass ").name, "bass")
        with self.assertRaisesRegex(ValueError, "Unknown instrument 'oboe'"):
            instruments.get("oboe")

    def test_the_violin_keeps_the_backends_own_limits_and_the_others_get_theirs(self):
        self.assertEqual(_pitch_options("violin", None), {})
        self.assertEqual(_pitch_options("cello", None), {"fmin": 60.0, "frame_length": 2048, "fmax": 1500.0})
        self.assertEqual(_pitch_options("bass", None)["frame_length"], 4096)               # four periods of the lowest note, so the tracker can see it
        self.assertEqual(_pitch_options("viola", {"fmin": 100.0})["fmin"], 100.0)          # what the caller asks for wins

    def test_bass_has_no_vibrato_expectation(self):
        self.assertIsNone(instruments.get("bass").vibrato_rate)
        self.assertGreater(instruments.get("bass").slowness, instruments.get("cello").slowness)


class Scores(unittest.TestCase):
    def parse(self, xml, instrument):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "s.musicxml"
            path.write_text(xml)
            return parse_musicxml(path, instrument=instrument)

    def test_the_part_of_the_instrument_is_read(self):
        xml = score(part("P1", "Bassoon", 40), part("P2", "Violin I", 76), part("P3", "Viola", 60), part("P4", "Violoncellos", 43), part("P5", "Double Basses", 28))
        self.assertEqual([self.parse(xml, i).notes[0].midi_pitch for i in instruments.names()], [76, 60, 43, 28])      # (not the bassoon, for the bass)
        self.assertEqual(self.parse(score(part("P1", "Flute", 84), part("P2", "Oboe", 72)), "cello").notes[0].midi_pitch, 84)        # no such part: the first

    def test_a_transposing_part_is_read_as_it_sounds(self):
        written_an_octave_up = part("P1", "Contrabass", 40, "<transpose><chromatic>0</chromatic><octave-change>-1</octave-change></transpose>")
        self.assertEqual(self.parse(score(written_an_octave_up), "bass").notes[0].midi_pitch, 28)

    def test_a_score_that_lies_outside_the_range_is_moved_by_octaves(self):
        notes = lambda midis, inst: (self.parse(musicxml(midis), inst), instruments.get(inst))
        moved, shift = fit_octave(*notes([94, 96, 98, 100, 94, 96], "cello"))                 # written two octaves high (the top of the cello is 88)
        self.assertEqual((shift, [n.midi_pitch for n in moved.notes][:2], moved.notes[0].pitch), (-12, [82, 84], "A#5"))
        _, shift = fit_octave(*notes([40, 42, 44, 45], "bass"))                                # inside the range: left alone (an E2 may well be sounding)
        self.assertEqual(shift, 0)
        _, shift = fit_octave(*notes([5, 60, 110, 120], "bass"))                                    # no octave puts most of it in range: left as it is
        self.assertEqual(shift, 0)


class Words(unittest.TestCase):
    def test_the_teacher_names_the_instrument(self):
        self.assertIn("violin teacher", prompts.system())
        cello = prompts.system("cello")
        self.assertIn("cello teacher", cello)
        self.assertNotIn("violin", cello)
        self.assertIn("thumb position", cello)
        self.assertIn("Vibrato is not expected", prompts.system("bass"))
        self.assertIn("double bass teacher", prompts.system("bass"))
        digest = {"piece": {"instrument": "viola"}}
        self.assertIn("viola teacher", chat.system_prompt(digest))
        self.assertIn("General viola technique", chat.system_prompt(digest))


class WholeAnalysis(unittest.TestCase):
    """A scale in the instrument's own range, each note a little out of tune, analysed end to end: every note found and its error measured (YIN is exact on
    the synthetic tone, so this tests the ranges and the pipeline, not the tracker's accuracy on real sound)."""

    def test_each_instrument_hears_its_own_range(self):
        for name, midis in SCALES.items():
            with self.subTest(name), tempfile.TemporaryDirectory() as tmp:
                d = Path(tmp)
                (d / "s.musicxml").write_text(musicxml(midis))
                write_wav(d / "t.wav", synth([(m + e / 100, 0.3 + 0.5 * i, 0.45) for i, (m, e) in enumerate(zip(midis, INJECTED))]))
                perf = analyze(d / "t.wav", d / "s.musicxml", d / "o", pitch_backend="yin", instrument=name)
                self.assertEqual(perf.instrument, name)
                cents = [round(n["cents"]) for n in perf.assessment["intonation"]["notes"]]
                self.assertEqual(len(cents), len(midis))
                for got, want in zip(cents, INJECTED):
                    self.assertAlmostEqual(got, want, delta=3)

    def test_a_cello_score_is_not_thrown_away_as_out_of_range_for_a_violin(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            (d / "s.musicxml").write_text(musicxml(SCALES["cello"]))
            write_wav(d / "t.wav", synth([(m, 0.3 + 0.5 * i, 0.45) for i, m in enumerate(SCALES["cello"])]))
            perf = analyze(d / "t.wav", d / "s.musicxml", d / "o", pitch_backend="yin", instrument="cello")
            self.assertEqual(perf.preprocessing_report["score"]["out_of_range"], 0)
            self.assertEqual(perf.preprocessing_report["score"]["octave_shift"], 0)
            self.assertEqual(perf.score.notes[0].pitch, "C2")


class Movement(unittest.TestCase):
    """The body-movement analysis: each instrument's own pose model (VioPose for the violin and viola, MediaPipe for the cello and bass), for the student and the
    reference alike."""

    def run_with_video(self, instrument):
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(maestro, "estimate_pose", side_effect=PoseUnavailableError("fake")) as student, \
                mock.patch("maestro.reference.process.estimate_pose", side_effect=PoseUnavailableError("fake")) as pro:
            d = Path(tmp)
            (d / "score.musicxml").write_text(minuet_musicxml(100))
            mine, theirs = play_minuet(bars=slice(2, 5), bpm=100, jitter=0.01), with_orchestra(play_minuet(bpm=100, jitter=0.01, seed=3))
            write_wav(d / "mine.wav", mine)
            write_wav(d / "pro.wav", theirs)
            make_video(d / "mine.mp4", d / "mine.wav", len(mine) / SR)
            make_video(d / "pro.mp4", d / "pro.wav", len(theirs) / SR)
            perf = analyze(d / "mine.mp4", d / "score.musicxml", d / "out", pitch_backend="yin", instrument=instrument, reference=d / "pro.mp4")
            return perf, student, pro

    def test_the_instrument_reaches_the_pose_estimate_of_the_student_and_of_the_reference(self):
        for name in ("viola", "cello", "bass"):
            with self.subTest(name):
                perf, student, pro = self.run_with_video(name)
                self.assertEqual((student.call_count, pro.call_count), (1, 1))
                self.assertEqual(student.call_args.args[-1], name)
                self.assertEqual(pro.call_args.args[-1], name)
                self.assertFalse(perf.assessment["visual_status"]["available"])                         # (the fake had no pose to give: the audio analysis goes on)
                self.assertTrue(perf.assessment["intonation"]["available"] and perf.assessment["rhythm"]["available"])

    def test_the_model_follows_the_instrument_unless_told_otherwise(self):
        self.assertEqual([pose_model(i) for i in (None, "violin", "viola", "cello", "bass")], ["viopose"] * 3 + ["mediapipe"] * 2)
        with mock.patch.dict("os.environ", {"MAESTRO_POSE": "mediapipe"}):
            self.assertEqual(pose_model("violin"), "mediapipe")

    def test_what_is_ready_depends_on_the_instruments_model(self):
        with mock.patch.object(capabilities, "detect", return_value={"viopose": True, "mediapipe": False}):
            self.assertEqual([capabilities.pose_ready(i) for i in ("violin", "cello")], [True, False])


@unittest.skipUnless(importlib.util.find_spec("mediapipe"), "MediaPipe is not installed")
class MediaPipe(unittest.TestCase):
    """The MediaPipe pose: landmarks become VioPose's joints in millimetres, a frame with nobody in it is a gap, and every failure says what to do."""

    @staticmethod
    def landmarks(shift=0.0):
        """33 world landmarks (metres): the point with index i is at (i / 100 + shift, i / 50, -i / 200)."""
        return [SimpleNamespace(x=i / 100 + shift, y=i / 50, z=-i / 200) for i in range(33)]

    def run_pose(self, results):
        landmarker = mock.MagicMock()
        landmarker.__enter__.return_value.detect_for_video.side_effect = [SimpleNamespace(pose_world_landmarks=[r] if r else []) for r in results]
        with mock.patch("mediapipe.tasks.python.vision.PoseLandmarker.create_from_options", return_value=landmarker), \
                mock.patch.object(mediapipe_pose, "model_path", return_value="m.task"), \
                mock.patch.object(mediapipe_pose, "frames", return_value=iter([np.zeros((4, 4, 3), np.uint8)] * len(results))):
            return mediapipe_pose.run_mediapipe("v.mp4")

    def test_landmarks_become_the_joints_in_millimetres_with_the_hands_added(self):
        joints = mediapipe_pose.landmarks_to_joints(self.landmarks())
        self.assertEqual(joints.shape, (18, 3))
        np.testing.assert_allclose(joints[VIOPOSE_JOINTS.index("l_shoulder")], [110, 220, -55])          # landmark 11: metres to millimetres
        np.testing.assert_allclose(joints[VIOPOSE_JOINTS.index("r_wrist")], [160, 320, -80])             # landmark 16
        pose = self.run_pose([self.landmarks(), self.landmarks(0.1)])
        self.assertEqual((len(pose), pose.fps), (2, 30))
        self.assertTrue(pose.has("l_hand", "r_hand", "l_shoulder", "r_wrist"))
        np.testing.assert_allclose(pose.joint("l_hand")[0], np.mean([[190, 380, -95], [170, 340, -85], [210, 420, -105]], axis=0))     # index 19, pinky 17, thumb 21

    def test_a_frame_without_a_person_is_a_gap_and_a_video_without_one_is_refused(self):
        pose = self.run_pose([self.landmarks(), [], self.landmarks()])
        self.assertTrue(np.isnan(pose.xyz[1]).all() and not np.isnan(pose.xyz[[0, 2]]).any())
        with self.assertRaisesRegex(PoseUnavailableError, "nobody was found"):
            self.run_pose([[], []])

    def test_without_the_package_or_the_model_it_says_what_to_do(self):
        with mock.patch.dict("sys.modules", {"mediapipe": None}), self.assertRaisesRegex(PoseUnavailableError, "pip install mediapipe"):
            mediapipe_pose.run_mediapipe("v.mp4")
        with tempfile.TemporaryDirectory() as tmp, mock.patch.dict("os.environ", {"MAESTRO_MODELS": tmp}):
            with mock.patch("urllib.request.urlopen", side_effect=OSError("offline")), self.assertRaisesRegex(PoseUnavailableError, "could not be downloaded"):
                mediapipe_pose.model_path()
            fake = mock.MagicMock()
            fake.__enter__.return_value.read.return_value = b"model"
            with mock.patch("urllib.request.urlopen", return_value=fake):
                path = mediapipe_pose.model_path()
            self.assertEqual(path.read_bytes(), b"model")                                                # downloaded once ...
            with mock.patch("urllib.request.urlopen", side_effect=AssertionError("downloaded again")):
                self.assertEqual(mediapipe_pose.model_path(), path)                                      # ... then found


class HandGeometry(unittest.TestCase):
    """What the hand's position says about the pitch depends on the instrument: its string length, its strings and which way the hand travels."""

    @staticmethod
    def pose_playing(inst, semitones, direction):
        """A body whose left hand holds each `semitones` above the open string in turn, `direction` = +1 when the hand moves away from the shoulder as the pitch rises."""
        x = distance_from_nut_mm(np.array(semitones), inst.string_length_mm)
        d = 350.0 + direction * (x - inst.first_position_mm)
        hand = np.repeat(np.stack([np.zeros_like(d), np.zeros_like(d), d], axis=1), 15, axis=0)            # each position held for half a second
        n = len(hand)
        xyz = np.zeros((n, 4, 3))
        xyz[:, 0], xyz[:, 1], xyz[:, 2], xyz[:, 3] = [0, 0, 0], [-300, 0, 0], hand, hand + [0, 0, 10]
        return Pose(30, ["l_shoulder", "r_shoulder", "l_hand", "r_hand"], xyz)

    def test_each_instrument_reads_semitones_from_the_hand_with_its_own_geometry(self):
        held = [3.0, 5.0, 7.0, 9.0, 12.0, 8.0, 4.0, 10.0]
        for name, direction in (("violin", -1), ("viola", -1), ("cello", 1), ("bass", 1)):
            with self.subTest(name):
                inst = instruments.get(name)
                pose = self.pose_playing(inst, held, direction)
                vp = estimate_visual_pitch(pose, track_hands(pose), instrument=name)
                self.assertEqual(vp["geometric_trusted"], inst.trust_hand_geometry)
                true = np.repeat(held, 15)
                steady = np.concatenate([np.arange(k * 15 + 4, k * 15 + 12) for k in range(len(held))])         # away from the smoothing at the changes
                error = np.abs(vp["semitones_above_open"] - (true - min(held) + float(semitones_above_open(inst.first_position_mm, inst.string_length_mm))))[steady]
                self.assertLess(np.median(error), 0.4)
                np.testing.assert_allclose(vp["candidates"][0] - vp["semitones_above_open"][0], inst.open_strings)       # one candidate per open string of ITS strings

    def test_the_wrong_direction_is_wrong(self):
        inst = instruments.get("cello")
        pose = self.pose_playing(inst, [3.0, 6.0, 9.0, 12.0, 9.0, 6.0], 1)
        right = estimate_visual_pitch(pose, track_hands(pose), instrument="cello")["range_semitones"]
        wrong = estimate_visual_pitch(pose, track_hands(pose), instrument="violin")["range_semitones"]            # (the violin's 325 mm string and direction)
        self.assertGreater(abs(wrong - right), 2.0)

    def test_an_untrusted_hand_estimate_is_not_held_against_the_audio_until_it_is_calibrated(self):
        def causes(trusted, method="geometry"):
            vp = {"available": True, "times": [1.0], "candidates": [[40.0, 50.0]], "geometric_trusted": trusted, "method": method}      # the hand says 40 or 50: ten off
            ctx = SimpleNamespace(score=[{"midi_pitch": 60}], notes=[{"onset": 1.0}], assessment={"visual_pitch": vp})
            return [c["cause"] for c in intonation._causes({"score_idx": 0, "perf_idx": 0, "cents": 30}, ctx, None, 0, 0, None)]
        self.assertIn("hand_position_mismatch", causes(True))
        self.assertNotIn("hand_position_mismatch", causes(False))
        self.assertIn("hand_position_mismatch", causes(False, "calibrated"))

    def test_a_tilted_shoulder_line_is_a_shoulder_rest_problem_only_where_there_is_one(self):
        pose = synth_pose(minuet_notes(), noise_mm=0)
        pose.xyz[:, pose.joints.index("r_shoulder"), 1] += 250                                           # the line is tilted all the time
        for name, expected in (("violin", "setup_height"), ("cello", "leaning")):
            with self.subTest(name):
                ctx = Context.from_parts([], [], [])
                ctx.instrument = instruments.get(name)
                events = assess_posture(extract_motion(pose), pose, ctx)["events"]
                self.assertIn(expected, {c["cause"] for e in events if e["category"] == "shoulders_uneven" for c in e["causes"]})


if __name__ == "__main__":
    unittest.main()
