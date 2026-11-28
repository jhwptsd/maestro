# Tests
Tests for every major component of this project, and every individual neural network. Run them from the repository root:

    pip install -e ".[crepe,dev]"
    pytest                                                        # configured in pyproject.toml
    PYTHONPATH=src python -m unittest discover -s src/tests       # the same, without pytest

No network and no downloads are needed: synthetic performances stand in for recordings and a fake VioPose checkout stands in for the
pose model.

| file | covers |
|---|---|
| `test_audio.py`, `test_crepe_backend.py`, `test_pitch_speed.py` | pitch backends, transcription, onsets |
| `test_device.py` | device choice (any GPU, else CPU), CREPE through ONNX Runtime (matches PyTorch, falls back cleanly) |
| `test_phone.py` | Maestro under iPhone restrictions (no PyTorch/ONNX/librosa, no way to start a program): the whole analysis and the app run, everything else says so in words; the iOS audit script; the on-device self-test; the on-device writing model seam |
| `test_app.py` | the Flet app without a screen: the controller (analysis, feedback, chat), every screen as a control tree, the app's actions against a stand-in page, camera, microphone and file picker, the desktop packaging files, keeping the charts and skeleton in time with the video, the optional professional recording, and playing again (new takes compared with the one before) |
| `test_ondevice.py` | what works on a phone: WAV without ffmpeg, the YIN tracker, the page-scan cleaner, the capability check |
| `test_capture.py` | recording a take and scanning the score from the start page, in headless Chromium with a fake camera and microphone: the recorded file is accepted by the analysis, one scanned page is a clean JPEG and several a valid PDF, uneven light is removed, and the phone-camera fallback |
| `test_reference.py` | the professional reference: file loading, clipping to the student's bars, isolating the soloist from an "orchestra", camera gaps, the baseline with its interpretive choices, the comparison as events in the synthesis and the digest, and that the GUI shows nothing of it |
| `test_feedback.py` | the written feedback: the local Ollama client (against a local fake), model fallback, the saved model choice, the digest, the generator and its bar check, the chat, the server endpoints and their cross-site protection, the feedback card and chat in Chromium |
| `test_ffmpeg.py` | finding ffmpeg/ffprobe and the readable error when they are missing |
| `test_score.py`, `test_preprocessing.py`, `test_denoise.py` | score parsing (repeats, dynamics), file conversion, denoising |
| `test_alignment_assessment.py`, `test_assessment_events.py` | alignment, the assessment modules and their events, causes and synthesis |
| `test_vision.py`, `test_viopose_setup.py` | pose, motion features, visual pitch, the VioPose runner and its installer |
| `test_gui.py`, `test_viewer.py` | the player page data, the server (range requests, background analysis and its progress), the progress bar of the start page in Chromium, the score viewer |
| `test_pipeline.py` | end to end through `analyze()` |

One test in `test_gui.py` and one in `test_viewer.py`
drive the pages in headless Chromium and are skipped unless `node` and `playwright` are installed. Helpers: `helpers.py`
(synthetic audio/video/MusicXML), `minuet.py` (a realistic Minuet), `pose_fixture.py` (synthetic violinists, a fake VioPose),
`noise_fixture.py`.
