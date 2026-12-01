# What the report screen needs from an analysed Performance (new file).
#
# `report_data(perf)` -> a plain dict: `scores` (0-100 per skill and "overall"), `unavailable` ({skill: reason}), `events` (every problem or difference, from the
# synthesis, with the top three causes as [slug, confidence]), `bars` (the first note heard in each bar played: where tapping a bar seeks to) and `duration`.
# `media_source(perf)` is what the report plays. Both are used by app/controller.py and checked against by app/views/report.py.
from maestro.assessment.events import jsonable

EVENT_FIELDS = ("id", "module", "category", "start", "end", "measure", "beat", "severity", "value", "expected", "unit")


def media_source(perf):
    """(path, "video" | "audio") of what the report plays: the converted video, or the upload when it has no picture."""
    return (perf.video, "video") if perf.video else (perf.audio_source, "audio")


def report_data(perf):
    """The data of the report screen for a Performance returned by analyze()."""
    synthesis = perf.assessment["synthesis"]
    events = [{**{k: e[k] for k in EVENT_FIELDS}, "causes": [[c["cause"], c["confidence"]] for c in e["causes"][:3]]} for e in synthesis["events"]]
    notes = perf.audio_features["notes"]
    bars = {}
    for a in sorted(perf.alignment, key=lambda a: a["score_idx"]):
        if a["perf_idx"] is None:
            continue
        measure = perf.score_features[a["score_idx"]].get("measure")
        start = notes[a["perf_idx"]]["onset"]
        if measure is not None and (measure not in bars or start < bars[measure]):
            bars[measure] = start
    return jsonable({"duration": len(perf.audio["samples"]) / perf.audio["sr"], "scores": synthesis["scores"], "unavailable": synthesis["unavailable"],
                     "events": events, "bars": [{"measure": m, "start": s} for m, s in sorted(bars.items())]})
