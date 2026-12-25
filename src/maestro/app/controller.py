# The app's logic, without any user-interface code.
#
# The Flet views (app/views/) only show and collect; everything that does work lives here so it can be tested without a screen and reused by any front
# end: choosing the recording and the score, running the analysis with progress, the pieces and their takes, the written feedback and the chat, and the writing
# model's status. Every method that takes time BLOCKS; the views run them off the interface thread.
# A *piece* is one score the student works on: its takes (each an analysed playing) and one conversation per take. Pieces are kept as JSON beside their
# analysed media in `Controller(storage)` (default: `pieces/` in the config folder), so the list in the sidebar survives restarts.
import json
import os
import shutil
import time
import uuid
from pathlib import Path

from maestro import analyze, instruments
from maestro.feedback import chat, generator, ollama, prompts, settings
from maestro.app.report_data import media_source, report_data
from maestro.utils import capabilities
from maestro.utils.errors import InputError
from maestro.utils.progress import Tracker

MAX_QUESTIONS = 20               # chat questions per take


MIN_SEVERITY = 0.2               # a problem smaller than this is not worth saying was fixed, or new
CHANGED = 0.15                   # a problem whose severity moves by this much has improved or got worse
TAKE_MESSAGE = "I practised and played it again with your advice in mind. How did it go?"


def compare_takes(before, after):
    """How a new take differs from the one before, as measurements the writing model can read (the report data of both takes, app/report_data.py): the scores
    before and after, and every problem event matched by (skill, kind, bar) as resolved, improved, worse, unchanged or new, with its severity before and after.
    The comparison with a professional recording (module "reference") is left out: it is made once, for the first take."""
    def worst(data):
        out = {}
        for e in data["events"]:
            if e["module"] != "reference":
                key = (e["module"], e["category"], e["measure"])
                out[key] = max(out.get(key, 0.0), e["severity"])
        return out
    was, now = worst(before), worst(after)
    item = lambda key, b, a: {"skill": key[0], "kind": key[1], "bar": key[2], "severity_before": round(b, 2), "severity_after": round(a, 2)}
    groups = {"resolved": [], "improved": [], "worse": [], "unchanged": [], "new": []}
    for key, b in was.items():
        a = now.get(key, 0.0)
        if b < MIN_SEVERITY and a < MIN_SEVERITY:
            continue
        name = "resolved" if a < MIN_SEVERITY else "improved" if a <= b - CHANGED else "worse" if a >= b + CHANGED else "unchanged"
        groups[name].append(item(key, b, a))
    groups["new"] = [item(key, 0.0, a) for key, a in now.items() if key not in was and a >= MIN_SEVERITY]
    top = lambda items, k, flip=False: sorted(items, key=lambda i: -i["severity_after" if flip else "severity_before"])[:k]
    scores = lambda data: {m: round(v) for m, v in data["scores"].items() if v is not None}
    return {"scores": {"before": scores(before), "after": scores(after)},
            "resolved": top(groups["resolved"], 8), "improved": top(groups["improved"], 6), "worse": top(groups["worse"], 6, True),
            "unchanged": top(groups["unchanged"], 6, True), "new": top(groups["new"], 6, True)}


class Take:
    """One analysed playing of the piece, with the conversation about it. `follow_up`: how it compares with the take before (compare_takes; None for the first),
    `changes`: the same as [(skill, score before, score after)] for the card on screen, `chat`: what the model sees ([{"role", "content"}]), `log`: what the screen
    shows ([{"kind": "me" | "ai", "text"}])."""

    def __init__(self, data, digest, media, kind, label, follow_up=None, changes=(), chat=None, log=None):
        self.data, self.digest, self.media, self.kind, self.label = data, digest, media, kind, label
        self.follow_up, self.changes, self.chat, self.log = follow_up, [list(c) for c in changes], chat or [], log or []


class Report:
    """The analysis of a piece: its `takes` (`index` is the one on screen; `data`, `digest`, `media`, `kind` and `take` are that take's) and `feedback`, the teacher's
    first words about take 1 (the context of every later answer)."""

    def __init__(self, data=None, digest=None, media=None, kind=None):
        self.takes = [Take(data, digest, media, kind, "Take 1")] if data is not None else []
        self.index = 0
        self.feedback = None

    take = property(lambda self: self.takes[self.index])
    data = property(lambda self: self.take.data)
    digest = property(lambda self: self.take.digest)
    media = property(lambda self: self.take.media)
    kind = property(lambda self: self.take.kind)


class Piece:
    """A score being worked on, with its report. `reference` is the professional recording it was compared with, if any."""

    def __init__(self, title, score, reference, report, id=None, created=None, instrument="violin"):
        self.id, self.created = id or uuid.uuid4().hex[:10], created or time.time()
        self.title, self.score, self.reference, self.report, self.instrument = title, score, reference, report, instrument
        self.analyzing, self.progress = False, None               # while its first take is being analysed (not saved): `progress` is the screen showing how far it is

    def to_dict(self):
        r = self.report
        return {"id": self.id, "created": self.created, "title": self.title, "score": self.score, "reference": self.reference, "instrument": self.instrument,
                "report": {"index": r.index, "feedback": r.feedback, "takes": [vars(t) for t in r.takes]}}

    @classmethod
    def from_dict(cls, d):
        report = Report()
        report.index, report.feedback = d["report"]["index"], d["report"]["feedback"]
        report.takes = [Take(**t) for t in d["report"]["takes"]]
        return cls(d["title"], d["score"], d["reference"], report, d["id"], d["created"], d.get("instrument", "violin"))


def title_of(score_path):
    """A readable name for a piece from its score file: 'bach_minuet-in-g.musicxml' -> 'Bach minuet in g'."""
    name = Path(score_path).stem.replace("_", " ").replace("-", " ").strip()
    return name[:1].upper() + name[1:] if name else "Untitled piece"


class Controller:
    def __init__(self, storage=None):
        self.storage = Path(storage) if storage else settings.config_dir() / "pieces"
        self.storage.mkdir(parents=True, exist_ok=True)
        self.instrument = instruments.DEFAULT                    # what the next piece is played on
        self.video = self.score = self.reference = None          # the files chosen or recorded for the next analysis (the reference is an optional professional recording)
        self.pieces, self.piece = self._load(), None             # all pieces, newest first; the one on screen

    @property
    def report(self):
        return self.piece.report if self.piece else None

    # ---- the pieces ---------------------------------------------------------------------------------------------------
    def _load(self):
        pieces = []
        for f in self.storage.glob("*/piece.json"):
            try:
                pieces.append(Piece.from_dict(json.loads(f.read_text(encoding="utf-8"))))
            except (OSError, ValueError, KeyError, TypeError):    # a damaged piece is left out, not allowed to stop the app
                continue
        return sorted(pieces, key=lambda p: -p.created)

    def _save(self, piece):
        folder = self.storage / piece.id
        folder.mkdir(parents=True, exist_ok=True)
        tmp = folder / "piece.json.tmp"
        tmp.write_text(json.dumps(piece.to_dict(), ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, folder / "piece.json")                    # never a half-written file

    def open_piece(self, piece_id):
        self.piece = next((p for p in self.pieces if p.id == piece_id), None)
        return self.piece

    def new_piece(self):
        """Back to the empty form for the next piece."""
        self.piece = self.video = self.score = self.reference = None

    def delete_piece(self, piece_id):
        piece = next((p for p in self.pieces if p.id == piece_id), None)
        if piece:
            self.pieces.remove(piece)
            shutil.rmtree(self.storage / piece.id, ignore_errors=True)
            if self.piece is piece:
                self.piece = None

    # ---- choosing what to analyse -------------------------------------------------------------------------------------
    def set_video(self, path):
        self.video = str(path) if path else None

    def set_score(self, path):
        self.score = str(path) if path else None

    def set_instrument(self, name):
        self.instrument = instruments.get(name).name

    def set_reference(self, path):
        self.reference = str(path) if path else None

    @property
    def ready(self):
        return bool(self.video and self.score)

    # ---- analysis -----------------------------------------------------------------------------------------------------
    def begin_piece(self):
        """Start a piece from the chosen files: it is listed at once (first in `pieces`, marked `analyzing`) and the form is emptied for the next one -> (the Piece, its
        recording)."""
        if not self.ready:
            raise InputError("Choose a recording and a score first.")
        piece = Piece(title_of(self.score), self.score, self.reference, Report(), instrument=self.instrument)
        piece.analyzing = True
        recording, self.video, self.score, self.reference = self.video, None, None, None
        self.pieces.insert(0, piece)
        return piece, recording

    def run_piece(self, piece, recording, on_progress):
        """Analyse `recording` as the first take of a piece from begin_piece (blocks), then keep it. If that fails the piece is dropped again and the chosen files are put
        back in the form, so nothing is lost; the error (InputError for unusable files, with a message for the user) is raised."""
        try:
            piece.report = Report(*self._analyze(recording, piece.score, self.storage / piece.id / "take1", on_progress, piece.reference, piece.instrument))
        except BaseException:
            self.pieces.remove(piece)
            self.video, self.score, self.reference = recording, piece.score, piece.reference
            raise
        finally:
            piece.analyzing = False
        self._save(piece)

    def analyze(self, on_progress):
        """Analyse the chosen recording against the chosen score -> the new Piece (also self.piece, first in `pieces`). on_progress({"stage", "label", "fraction",
        "ceiling", ...}) is called as the stages go (utils/progress.Tracker). Raises InputError for unusable files (the message is for the user)."""
        piece, recording = self.begin_piece()
        self.run_piece(piece, recording, on_progress)
        self.piece = piece
        return piece

    def add_take(self, path, on_progress):
        """The student played again: analyse `path` against the piece's score and add it as the next take, which becomes the one on screen -> the Take. Works out how it
        compares with the take before. InputError for an unusable file. (The professional comparison is made for the first take only.)"""
        piece = self.piece
        report = piece.report
        work = self.storage / piece.id / f"take{len(report.takes) + 1}"
        take = Take(*self._analyze(path, piece.score, work, on_progress, instrument=piece.instrument), f"Take {len(report.takes) + 1}")
        take.follow_up = compare_takes(report.takes[-1].data, take.data)
        before, after = take.follow_up["scores"]["before"], take.follow_up["scores"]["after"]
        take.changes = [[m, before[m], after[m]] for m in after if m in before and m != "overall"]
        report.takes.append(take)
        report.index = len(report.takes) - 1
        self._save(piece)
        return take

    def _analyze(self, recording, score, work, on_progress, reference=None, instrument="violin"):
        """Analyse one recording against a score -> (data, digest, media path, kind), with progress (the reference stage only when there is one)."""
        shutil.rmtree(work, ignore_errors=True)
        tracker = Tracker(lambda info: info["stage"] != "done" and on_progress(info), skip=("neural",) if reference else ("neural", "reference"))     # (analyze's own "done" comes before the report is built)
        perf = analyze(recording, score, work, pitch_backend=capabilities.pitch_backend(), progress=tracker, reference=reference, instrument=instrument)
        tracker("report")
        media, kind = media_source(perf)
        digest = prompts.build_digest(perf)
        on_progress({"stage": "done", "label": "Done", "fraction": 1.0, "ceiling": 1.0})
        return report_data(perf), digest, str(media), kind

    # ---- the writing model ----------------------------------------------------------------------------------------------
    def write_feedback(self):
        """Written feedback for the current piece (kept on it) -> its text. ollama.LLMError (readable) if the model is not available."""
        report = self.report
        report.feedback = generator.feedback_from_digest(report.takes[0].digest)
        self._save(self.piece)
        return report.feedback

    def ask(self, question, shown=True):
        """One chat turn about the take on screen -> the reply text (kept on the take). `shown=False` keeps the question out of the screen's log (the standing question
        asked when a new take arrives). ollama.LLMError if it cannot be answered."""
        report = self.report
        take = report.take
        if len(take.chat) >= 2 * MAX_QUESTIONS:
            raise ollama.LLMError("This conversation has got long: start a new one.")
        answer = chat.reply(take.digest, report.feedback, take.chat, question, follow_up=take.follow_up)
        take.chat += [{"role": "user", "content": question.strip()}, {"role": "assistant", "content": answer["reply"]}]
        take.log += ([{"kind": "me", "text": question.strip()}] if shown else []) + [{"kind": "ai", "text": answer["reply"]}]
        self._save(self.piece)
        return answer["reply"]

    def new_conversation(self):
        """Forget the conversation about the take on screen."""
        if self.report:
            self.report.take.chat, self.report.take.log = [], []
            self._save(self.piece)

    @staticmethod
    def model_state():
        """{running, model, installed, suggested} for the settings screen (ollama.py): what the writing model is and what could be downloaded."""
        try:
            installed, running = ollama.list_models(), ollama.reachable()
        except ollama.LLMError:
            installed, running = [], False
        return {"running": running, "model": settings.get_model() or ollama.pick_model(installed), "installed": installed,
                "suggested": list(ollama.SUGGESTED)}

    @staticmethod
    def choose_model(model):
        if model not in [m["id"] for m in ollama.list_models()]:
            raise ollama.LLMError("That model is not downloaded yet.")
        settings.set_model(model)

    @staticmethod
    def download_model(model, on_progress):
        """Download a model into Ollama, calling on_progress(fraction, label); it is chosen when done. ollama.LLMError if it fails."""
        ollama.pull(model, on_progress)
        settings.set_model(model)
