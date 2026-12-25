# The instrument setting: the table, the pitch limits, reading the right part of a score, octaves, the teacher's words and the whole analysis on each instrument.
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).parent))
from helpers import SR, make_video, musicxml, synth, write_wav
from minuet import minuet_musicxml, play_minuet
from test_reference import with_orchestra

import maestro
from maestro import _pitch_options, analyze, instruments
from maestro.utils.errors import PoseUnavailableError
from maestro.feedback import chat, prompts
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
    """The body-movement analysis (VioPose) is for the violin and viola: for the cello and bass it is not run, for the student or the reference, and says why."""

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
            return perf, student.call_count, pro.call_count

    def test_cello_and_bass_say_the_movement_analysis_is_not_available_and_do_not_run_it(self):
        for name in ("cello", "bass"):
            with self.subTest(name):
                perf, student, pro = self.run_with_video(name)
                self.assertEqual((student, pro), (0, 0))
                status = perf.assessment["visual_status"]
                self.assertFalse(status["available"])
                self.assertIn(f"not available for the {instruments.get(name).label.lower()}", status["reason"])
                self.assertIn("not available", perf.reference["visual_status"]["reason"])
                self.assertIn("not available", " ".join(prompts.build_digest(perf)["limits"]))              # the teacher is told it was not assessed
                self.assertIsNotNone(perf.video)                                                            # (the video is still converted: it is played in the app)
                self.assertTrue(perf.assessment["intonation"]["available"] and perf.assessment["rhythm"]["available"])

    def test_viola_still_runs_it(self):
        perf, student, pro = self.run_with_video("viola")
        self.assertEqual((student, pro), (1, 1))


if __name__ == "__main__":
    unittest.main()
