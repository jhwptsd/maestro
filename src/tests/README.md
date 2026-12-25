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
| `test_app.py` | the Flet app without a screen: the controller (analysis, feedback, chat), pieces kept between runs, every screen as a control tree (sidebar, new piece, piece with its take selector, settings), the app's actions against a stand-in page, microphone and file picker, the report data, the desktop packaging files, and new takes (compared with the one before, each with its own conversation) |
| `test_wav_and_capabilities.py` | WAV and webm recordings (decoded through ffmpeg), the capability check |
| `test_reference.py` | the professional reference: file loading, clipping to the student's bars, isolating the soloist from an "orchestra", camera gaps, the baseline with its interpretive choices, the comparison as events in the synthesis and the digest, |
| `test_feedback.py` | the written feedback: the local Ollama client (against a local fake), model fallback, the saved model choice, the digest, the generator and its bar check, the chat |
| `test_ffmpeg.py` | finding ffmpeg/ffprobe and the readable error when they are missing |
| `test_score.py`, `test_preprocessing.py`, `test_denoise.py` | score parsing (repeats, dynamics), file conversion, denoising |
| `test_alignment_assessment.py`, `test_assessment_events.py` | alignment, the assessment modules and their events, causes and synthesis |
| `test_vision.py`, `test_viopose_setup.py` | pose, motion features, visual pitch, the VioPose runner and its installer |
| `test_pipeline.py` | end to end through `analyze()` |

Helpers: `helpers.py`
(synthetic audio/video/MusicXML), `minuet.py` (a realistic Minuet), `pose_fixture.py` (synthetic violinists, a fake VioPose),
`noise_fixture.py`.
