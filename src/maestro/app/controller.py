# The app's logic, without any user-interface code (new file).
#
# The Flet views (app/views/) only show and collect; everything that does work lives here so it can be tested without a screen and reused by any front
# end: choosing the recording and the score, running the analysis with progress, the written feedback and the chat, and the writing model's status.
# Every method that takes time BLOCKS; the views run them off the interface thread (page.run_thread).
# `Controller(storage)` keeps its files in `storage` (on a phone: the app's own storage folder, which Flet gives in FLET_APP_STORAGE_TEMP).
import os
import shutil
import tempfile
from pathlib import Path

from maestro import analyze
from maestro.feedback import chat, generator, ollama, ondevice, prompts, settings
from maestro.gui.player import player_data
from maestro.gui.report import media_source
from maestro.score.scan import pages_to_score_file
from maestro.utils import capabilities
from maestro.utils.errors import InputError
from maestro.utils.progress import Tracker

MAX_QUESTIONS = 20               # chat questions per report


MIN_SEVERITY = 0.2               # a problem smaller than this is not worth saying was fixed, or new
CHANGED = 0.15                   # a problem whose severity moves by this much has improved or got worse
TAKE_MESSAGE = "I practised and played it again with your advice in mind. How did it go?"


def compare_takes(before, after):
    """How a new take differs from the one before, as measurements the writing model can read (the player data of both takes, gui/player.player_data): the scores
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
    """One analysed playing of the piece."""

    def __init__(self, data, digest, media, kind, label):
        self.data, self.digest, self.media, self.kind, self.label = data, digest, media, kind, label


class Report:
    """The analysis of a piece and the conversation about it. `takes`: the first playing and any the student plays afterwards (`index` is the one on screen);
    `data`, `digest`, `media` and `kind` are those of the take on screen. `feedback` is the teacher's first words (on take 1), `chat` the messages the model sees,
    `log` what the screen shows (bubbles, and a card for every new take), `follow_up` how the latest take compares with the one before it."""

    def __init__(self, data, digest, media, kind):
        self.takes = [Take(data, digest, media, kind, "Take 1")]
        self.index = 0
        self.feedback, self.chat, self.log, self.follow_up = None, [], [], None

    data = property(lambda self: self.takes[self.index].data)
    digest = property(lambda self: self.takes[self.index].digest)
    media = property(lambda self: self.takes[self.index].media)
    kind = property(lambda self: self.takes[self.index].kind)


class Controller:
    def __init__(self, storage=None):
        self.storage = Path(storage or os.environ.get("FLET_APP_STORAGE_TEMP") or tempfile.mkdtemp(prefix="maestro_app_"))
        self.storage.mkdir(parents=True, exist_ok=True)
        self.video = self.score = self.reference = None          # paths chosen or made by the camera (the reference is an optional professional recording)
        self.report = None
        self._runs = 0

    # ---- choosing what to analyse -------------------------------------------------------------------------------------
    def set_video(self, path):
        self.video = str(path) if path else None

    def set_score(self, path):
        self.score = str(path) if path else None

    def set_reference(self, path):
        self.reference = str(path) if path else None

    def save_take(self, data, suffix):
        """Bytes recorded by the camera or microphone -> a file in storage, set as the recording."""
        path = self.storage / f"take{suffix}"
        path.write_bytes(data)
        self.set_video(path)
        return path

    def save_scan(self, photos):
        """Photos of score pages (bytes) -> one cleaned file (jpg or pdf), set as the score. InputError / ToolMissingError as scan.py."""
        path = pages_to_score_file(photos, self.storage)
        self.set_score(path)
        return path

    @property
    def ready(self):
        return bool(self.video and self.score)

    # ---- analysis -----------------------------------------------------------------------------------------------------
    def analyze(self, on_progress):
        """Analyse the chosen recording against the chosen score -> Report (also self.report). on_progress({"stage", "label", "fraction",
        "ceiling", ...}) is called as the stages go (utils/progress.Tracker). Raises InputError for unusable files (the message is for the user)."""
        if not self.ready:
            raise InputError("Choose a recording and a score first.")
        self._runs += 1
        work = self.storage / f"run{self._runs}"
        shutil.rmtree(work, ignore_errors=True)
        self.report = Report(*self._analyze(self.video, work, on_progress, self.reference))
        return self.report

    def add_take(self, path, on_progress):
        """The student played again: analyse `path` against the same score and add it to the report as the next take -> the Take. Works out how it compares with the
        take before (report.follow_up) and puts a card for it in the log. InputError for an unusable file. (The professional comparison is made for the first take only.)"""
        report = self.report
        self._runs += 1
        work = self.storage / f"run{self._runs}"
        shutil.rmtree(work, ignore_errors=True)
        take = Take(*self._analyze(path, work, on_progress), f"Take {len(report.takes) + 1}")
        report.follow_up = compare_takes(report.takes[-1].data, take.data)
        report.takes.append(take)
        before, after = report.follow_up["scores"]["before"], report.follow_up["scores"]["after"]
        report.log.append({"kind": "take", "index": len(report.takes) - 1, "label": take.label,
                           "changes": [(m, before[m], after[m]) for m in after if m in before and m != "overall"]})
        return take

    def _analyze(self, recording, work, on_progress, reference=None):
        """Analyse one recording against the chosen score -> (data, digest, media path, kind), with progress (the reference stage only when there is one)."""
        tracker = Tracker(lambda info: info["stage"] != "done" and on_progress(info), skip=("neural",) if reference else ("neural", "reference"))     # (analyze's own "done" comes before the report is built)
        perf = analyze(recording, self.score, work, pitch_backend=capabilities.pitch_backend(), progress=tracker, reference=reference)
        tracker("report")
        media, kind = media_source(perf)
        digest = prompts.build_digest(perf)
        on_progress({"stage": "done", "label": "Done", "fraction": 1.0, "ceiling": 1.0})
        return player_data(perf, str(media), kind, digest=digest), digest, str(media), kind

    # ---- the writing model ----------------------------------------------------------------------------------------------
    def write_feedback(self):
        """Written feedback for the current report (kept on it) -> its text. ollama.LLMError (readable) if the model is not available."""
        report = self.report
        try:
            report.feedback = generator.feedback_from_digest(report.takes[0].digest)
        except ollama.LLMError as e:
            if capabilities.detect()["mobile"] and "not running" in str(e):          # a phone has no Ollama to install: say what is true instead
                raise ollama.LLMError("The written feedback needs a writing model, and this phone cannot run one yet. "
                                      "Everything measured is below.") from None
            raise
        return report.feedback

    def ask(self, question):
        """One chat turn about the current report -> the reply text (kept in report.chat). ollama.LLMError if it cannot be answered."""
        report = self.report
        if len(report.chat) >= 2 * MAX_QUESTIONS:
            raise ollama.LLMError("This conversation has got long: start a new one.")
        answer = chat.reply(report.takes[-1].digest, report.feedback, report.chat, question, follow_up=report.follow_up)
        report.chat += [{"role": "user", "content": question.strip()}, {"role": "assistant", "content": answer["reply"]}]
        report.log += [{"kind": "me", "text": question.strip()}, {"kind": "ai", "text": answer["reply"]}]
        return answer["reply"]

    def new_conversation(self):
        if self.report:
            self.report.chat, self.report.log = [], []

    @staticmethod
    def model_state():
        """{running, model, installed, suggested} for the settings screen (ollama.py): what the writing model is and what could be downloaded."""
        device = ondevice.list_models()
        try:
            installed, running = ollama.list_models(), ollama.reachable()
        except ollama.LLMError:
            installed, running = [], False
        return {"running": running, "device": bool(device), "model": settings.get_model() or ollama.pick_model(installed), "installed": installed,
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
