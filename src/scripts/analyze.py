"""CLI: python src/scripts/analyze.py VIDEO SCORE [OUT_DIR] [--pitch-backend NAME]: analyse a recording and write assessment.json (every event), feedback.json
and, with --reference, reference.json into OUT_DIR. (The app, src/main.py, is the interface for people.)"""
import argparse
import json
import sys
from pathlib import Path

from maestro import analyze
from maestro.audio.pitch import DEFAULT_PITCH_BACKEND, list_pitch_backends
from maestro.feedback.generator import generate_feedback
from maestro.reference.process import reference_summary
from maestro.utils.progress import Tracker
from maestro.feedback.ollama import LLMError
from maestro.utils.errors import InputError, ToolMissingError


def main():
    parser = argparse.ArgumentParser(description="Analyze a violin performance against a score.")
    parser.add_argument("video", help="Video or audio recording")
    parser.add_argument("score", help="MusicXML, MIDI, PDF or image score")
    parser.add_argument("out_dir", nargs="?", default="out", help="Output directory (default: out)")
    parser.add_argument(
        "--pitch-backend", type=lambda value: value.lower().replace("-", "_"),
        choices=list_pitch_backends(), default=DEFAULT_PITCH_BACKEND,
        help="Pitch/transcription backend (default: crepe)",
    )
    parser.add_argument("--instrument", choices=("violin", "viola", "cello", "bass"), default="violin", help="what is played (default: violin)")
    parser.add_argument("--crepe-device", default=None, help="CREPE device, e.g. cpu or cuda:0")
    parser.add_argument("--crepe-model", choices=("tiny", "full"), default="full")
    parser.add_argument("--neural", choices=("clap",), default=None,
                        help="add the pretrained CLAP tone/expression judgement (needs transformers + torch)")
    parser.add_argument("--reference", default=None, metavar="FILE",
                        help="a professional recording to compare with (clipped to the bars you played, soloist isolated; see the README)")
    parser.add_argument("--reference-pose", default=None, metavar="POSE_JSON",
                        help="a saved pose.json of the clipped reference video, instead of running VioPose on it")
    parser.add_argument("--separate", action="store_true", help="with --reference: remove drums, bass and vocals first with Demucs (pip install demucs)")
    parser.add_argument("--no-feedback", action="store_true",
                        help="do not write feedback (by default a small local model through Ollama writes it, if Ollama is running)")
    parser.add_argument("--model", default=None, help="local model for the feedback (default: the saved choice or the best installed)")
    args = parser.parse_args()

    pitch_options = {}
    if args.pitch_backend == "crepe":
        if args.crepe_device is not None:
            pitch_options["device"] = args.crepe_device
        pitch_options["model"] = args.crepe_model

    out = Path(args.out_dir)
    try:
        perf = analyze(
            args.video,
            args.score,
            out,
            pitch_backend=args.pitch_backend,
            pitch_options=pitch_options,
            neural=args.neural,
            progress=Tracker(lambda info: print(f"[{info['fraction']:4.0%}] {info['label']}", file=sys.stderr, flush=True),
                             skip=tuple(n for n, wanted in (("neural", args.neural), ("reference", args.reference)) if not wanted)),
            reference=args.reference,
            instrument=args.instrument,
            reference_options={"pose_file": args.reference_pose, "separate": args.separate},
        )
    except (InputError, ToolMissingError, ImportError, ValueError) as exc:
        parser.exit(2, f"error: {exc}\n")

    if not args.no_feedback:
        try:
            generate_feedback(perf, model=args.model)
            (out / "feedback.json").write_text(json.dumps(perf.feedback, indent=1), encoding="utf-8")
        except LLMError as exc:
            print(f"feedback: {exc}")
    if perf.reference:
        (out / "reference.json").write_text(json.dumps(reference_summary(perf.reference), indent=1), encoding="utf-8")
    elif args.reference:
        print(f"reference: {perf.assessment['reference']['reason']}")
    (out / "assessment.json").write_text(json.dumps(perf.assessment["synthesis"], indent=1), encoding="utf-8")
    print(f"assessment events (JSON): {out / 'assessment.json'}")
    print(f"pitch backend: {perf.audio_features['pitch_backend']} ({perf.audio_features.get('pitch_runtime') or 'n/a'})")
    print("seconds per stage: " + ", ".join(f"{k} {v:.1f}" for k, v in perf.timings.items()) + "  (pose runs alongside the audio stages)")
    intonation, rhythm = perf.assessment["intonation"], perf.assessment["rhythm"]
    print(
        f"intonation: mean |dev| {intonation['mean_abs_cents']} cents, "
        f"tuning offset {intonation['tuning_offset_cents']}, "
        f"wrong notes {intonation['n_wrong_notes']}"
    )
    print(f"rhythm: tempo ratio {rhythm['tempo_ratio']}, mean |error| {rhythm['mean_abs_error']} s")


if __name__ == "__main__":
    main()
