# Process score into MusicXML file
#
# Validates a user-submitted score, uses utils/convert_file_type.py (and score/omr.py when needed) to
# yield MusicXML, and stores the parsed Score in Performance.score. Consumed by score/musicxml.py.
# Rejects files that are not partwise MusicXML after conversion or that contain no notes.
import dataclasses
import xml.etree.ElementTree as ET

from maestro import instruments
from maestro.preprocessing.denoise import denoise_score
from maestro.score.musicxml import parse_musicxml
from maestro.score.score_representation import midi_to_name
from maestro.utils.convert_file_type import convert_to_musicxml
from maestro.utils.errors import InputError


def fit_octave(score, inst):
    """Move a score by whole octaves so that most of its notes lie in the instrument's range -> (score, semitones moved). Only a score that mostly lies outside it
    is touched, and only if moving puts most of it in range."""
    inside = lambda k: sum(inst.min_midi <= n.midi_pitch + k <= inst.max_midi for n in score.notes)
    if inside(0) * 2 >= len(score.notes):
        return score, 0
    shift = max((12 * k for k in (-2, -1, 1, 2)), key=lambda s: (inside(s), -abs(s)))      # (the smallest move among the best)
    if inside(shift) * 2 < len(score.notes) or inside(shift) <= inside(0):
        return score, 0
    notes = [dataclasses.replace(n, midi_pitch=n.midi_pitch + shift, pitch=midi_to_name(n.midi_pitch + shift)) for n in score.notes]
    return dataclasses.replace(score, notes=notes), shift


def preprocess_score(perf, score_path, out_dir=None, denoise=True, instrument=None):
    """Convert `score_path` to MusicXML and store the parsed Score in `perf.score`.

    Raises InputError for missing/unsupported/corrupt files, timewise MusicXML, or empty scores.
    instrument: whose part to read from a multi-part score and whose range to keep (default: perf.instrument). A score written an octave away from where the
    instrument sounds (the bass is written an octave high, and not every file says so with <transpose>) is moved by octaves into the instrument's range.
    denoise: remove OMR/MIDI artefacts (preprocessing/denoise.denoise_score); counts go to
    perf.preprocessing_report["score"].
    """
    xml_path = convert_to_musicxml(score_path, out_dir)
    try:
        root = ET.parse(xml_path).getroot()
    except ET.ParseError:
        raise InputError("The score is not valid MusicXML.")
    if root.tag != "score-partwise":
        raise InputError(f"Unsupported MusicXML flavour <{root.tag}>; export a partwise score.")
    inst = instruments.get(instrument or perf.instrument)
    score = parse_musicxml(xml_path, instrument=inst.name)
    if not score.notes:
        raise InputError("The score contains no notes.")
    score, shift = fit_octave(score, inst)
    if denoise:
        score, perf.preprocessing_report["score"] = denoise_score(score, inst.min_midi, inst.max_midi)
        perf.preprocessing_report["score"]["octave_shift"] = shift
        if not score.notes:
            raise InputError("After removing artefacts (notes outside the instrument's range, glitches) the score is empty.")
    perf.score = score
    return perf
