"""Recordings and what is installed: a webm without a duration in its header, and the capability check that tells the app what to offer."""
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from maestro.utils import capabilities, ffmpeg
from maestro.utils.convert_video_type import probe


class HeaderlessRecordings(unittest.TestCase):
    def test_a_webm_without_a_duration_in_its_header_is_measured_by_decoding_it(self):
        """A webm written to a pipe has no duration (nothing can seek back to write it) and must still be accepted."""
        piped = subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "lavfi", "-i", "testsrc=d=3:s=64x64:r=15", "-f", "lavfi", "-i", "sine=d=3",
                                "-c:v", "libvpx", "-c:a", "libopus", "-f", "webm", "-"], capture_output=True, check=True).stdout
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "take.webm"
            path.write_bytes(piped)
            info = probe(path)
        self.assertTrue(info["has_video"] and info["has_audio"])
        self.assertAlmostEqual(info["duration"], 3.0, delta=0.2)


class Capabilities(unittest.TestCase):
    def test_nothing_installed_means_yin_and_every_missing_part_says_how_to_get_it(self):
        with mock.patch.object(ffmpeg, "_found", return_value=None), mock.patch.object(capabilities, "_has", return_value=False), \
                mock.patch("maestro.score.omr._find_audiveris", return_value=None), mock.patch("maestro.vision.viopose_setup.load_config", return_value={"dir": None, "python": None}):
            self.assertEqual(capabilities.detect(), {"ffmpeg": False, "pitch_crepe": False, "pose": False, "viopose": False, "mediapipe": False, "scan_reader": False})
            self.assertEqual(capabilities.pitch_backend(), "yin")
            self.assertTrue(all(not works and how for _, works, how in capabilities.summary()))

    def test_a_computer_with_the_crepe_network_uses_it(self):
        with mock.patch.object(capabilities, "_has", side_effect=lambda m: m == "onnxruntime"), \
                mock.patch("maestro.audio.backends.crepe_onnx.find_model", return_value=Path("crepe-tiny.onnx")):
            self.assertEqual(capabilities.pitch_backend(), "crepe")


if __name__ == "__main__":
    unittest.main()
