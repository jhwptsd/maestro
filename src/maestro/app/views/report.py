# The piece screen: a conversation with the teacher about one take at a time.
#
# `PieceView(app, piece)` shows the take on screen (`piece.report.index`): the header with a selector between the takes, the scores and the recording, the measurements
# (bars and moments, collapsed), then the thread: the teacher's first feedback (take 1) or how this take went compared with the one before, and the questions and
# answers about it. The bar at the bottom asks a question, or adds a new take (upload or record). The recording plays in a flet_video Video; tapping an event or a bar
# seeks it there. Everything the model writes is shown as text.
import asyncio
from pathlib import Path

import flet as ft
import flet_video as fv

from maestro.app import theme, widgets as w
from maestro.app.controller import TAKE_MESSAGE

MODULES = ("intonation", "rhythm", "expression", "tone", "bowing", "posture")
EVENTS_SHOWN = 25


def number(v):
    return "" if v is None else f"{v:.0f}" if abs(v) >= 100 else f"{v:.1f}" if abs(v) >= 10 else f"{v:.2f}"


def event_line(e):
    """One event as a title and a detail line: where, then what and how much (numbers and slugs only; the words are the teacher's)."""
    where = f"Bar {e['measure']}" + (f", beat {number(e['beat'])}" if e.get("beat") is not None else "") if e.get("measure") is not None else f"{e['start']:.1f} s"
    detail = f"{e['module']} - {e['category'].replace('_', ' ')}" + (f" - {number(e['value'])} {e['unit']}" if e.get("value") is not None and e.get("unit") else "")
    return where, detail


def bars(events, notes):
    """{bar: (worst severity or None, time to jump to)} for every bar of the piece that was played."""
    out = {n["measure"]: (None, n["start"]) for n in reversed(notes) if n.get("measure") is not None}
    for e in sorted(events, key=lambda e: e["severity"]):
        m = e.get("measure")
        if m is not None:
            out[m] = (e["severity"], e["start"])
    return dict(sorted(out.items()))


class PieceView:
    def __init__(self, app, piece):
        self.app, self.piece, self.report = app, piece, piece.report
        self.take = self.report.take
        self.data = self.take.data
        self.alive = True
        self.video = fv.Video(playlist=[fv.VideoMedia(self.take.media)], autoplay=False, expand=True, fit=ft.BoxFit.CONTAIN) if Path(self.take.media).is_file() else None
        self.feedback_box = ft.Column(spacing=10)
        self.log = ft.Column(self._log_controls(), spacing=12)
        self.question = ft.TextField(hint_text="Ask your teacher about this take", multiline=True, min_lines=1, max_lines=5, shift_enter=True, border=ft.NoInputBorder(),
                                     expand=True, on_submit=lambda e: self.app.run(self.send))
        self.scroller = ft.Column(scroll=ft.ScrollMode.AUTO, expand=True)
        self.scroller.controls = [w.centered(self._page())]
        self.control = ft.Column([self._header(), self.scroller, self._input_bar()], spacing=0, expand=True)

    # ---- layout -------------------------------------------------------------------------------------------------------
    def _header(self):
        """The piece's name and the selector between its takes (shown from the second take on)."""
        takes = self.report.takes
        title = ft.Column([ft.Text(self.piece.title, size=18, weight=ft.FontWeight.W_600, max_lines=1, overflow=ft.TextOverflow.ELLIPSIS),
                           w.muted(f"{len(takes)} take" + ("s" if len(takes) != 1 else ""), 12)], spacing=0, expand=True)
        chips = [ft.Container(ft.Text(t.label, size=13, weight=ft.FontWeight.W_500, color="#ffffff" if i == self.report.index else None),
                              padding=ft.Padding.symmetric(horizontal=12, vertical=6), border_radius=8, ink=True,
                              bgcolor=theme.ACCENT if i == self.report.index else ft.Colors.SURFACE_CONTAINER_HIGH, on_click=lambda e, i=i: self.app.show_take(i))
                 for i, t in enumerate(takes)] if len(takes) > 1 else []
        return ft.Container(ft.Row([title, ft.Row(chips, spacing=6)], vertical_alignment=ft.CrossAxisAlignment.CENTER), padding=ft.Padding.symmetric(horizontal=24, vertical=12),
                            border=ft.Border(bottom=ft.BorderSide(1, ft.Colors.OUTLINE_VARIANT)))

    def _page(self):
        d = self.data
        stats = ft.Row([w.stat("overall", d["scores"].get("overall"))] + [w.stat(m, d["scores"][m]) for m in MODULES if m in d["scores"]], spacing=28, wrap=True, run_spacing=10)
        notes = [w.pill(f"Professional comparison: {reason}"[:110] if m == "reference" else f"{m}: not assessed", ft.Colors.ON_SURFACE_VARIANT) for m, reason in d["unavailable"].items()]
        if any(e["module"] == "reference" for e in d["events"]):
            notes.append(w.pill("Compared with a professional recording"))
        media = ft.Container(self.video, height=220 if self.take.kind == "video" else 72, border_radius=theme.RADIUS, clip_behavior=ft.ClipBehavior.ANTI_ALIAS, bgcolor="#000000") if self.video else \
            w.muted("The recording of this take is no longer on this computer.", 12)
        details = ft.ExpansionTile(title=ft.Text("Bars and moments", size=14, weight=ft.FontWeight.W_500), controls=[self._problem_bars(), self._events()], controls_padding=ft.Padding.only(bottom=12),
                                   shape=ft.RoundedRectangleBorder(radius=0), collapsed_shape=ft.RoundedRectangleBorder(radius=0), tile_padding=0)
        return ft.Column([stats, *([ft.Row(notes, wrap=True, spacing=6)] if notes else []), media, details, ft.Divider(height=1), self._thread()], spacing=16,
                         horizontal_alignment=ft.CrossAxisAlignment.STRETCH)

    def _thread(self):
        """The teacher's words about this take, then the questions and answers: take 1 opens with the written feedback, a later one with how it went against the take before."""
        if self.report.index == 0:
            opening = [self.feedback_box]
        else:
            before = [w.pill(f"{skill} {b:.0f} > {a:.0f}", theme.GOOD if a > b + 2 else theme.BAD if a < b - 2 else ft.Colors.ON_SURFACE_VARIANT) for skill, b, a in self.take.changes]
            opening = [w.muted(f"{self.take.label} compared with {self.report.takes[self.report.index - 1].label}", 12), ft.Row(before, wrap=True, spacing=6, run_spacing=6)]
        return ft.Column([*opening, self.log], spacing=14)

    def _input_bar(self):
        """The conversation bar: add a new take (upload or record), type, send."""
        attach = ft.PopupMenuButton(icon=ft.Icons.ADD, tooltip="Add a new take", items=[
            ft.PopupMenuItem(content="Upload a recording", icon=ft.Icons.UPLOAD_FILE, on_click=lambda e: self.app.run(self.app.pick_take)),
            ft.PopupMenuItem(content="Record with the microphone", icon=ft.Icons.MIC_NONE, on_click=lambda e: self.app.run(self.app.record_take, self.app.new_take))])
        send = ft.IconButton(ft.Icons.ARROW_UPWARD, icon_color="#ffffff", bgcolor=theme.ACCENT, tooltip="Send", on_click=lambda e: self.app.run(self.send))
        box = ft.Container(ft.Row([attach, self.question, send], vertical_alignment=ft.CrossAxisAlignment.END, spacing=4), padding=ft.Padding.only(left=6, right=8, top=4, bottom=4),
                           border_radius=16, bgcolor=ft.Colors.SURFACE_CONTAINER_LOW, border=ft.Border.all(1, ft.Colors.OUTLINE_VARIANT))
        return ft.Container(ft.Row([ft.Container(box, max_width=theme.MAX_WIDTH, expand=True)], alignment=ft.MainAxisAlignment.CENTER), padding=ft.Padding.only(left=24, right=24, top=8, bottom=16))

    def _log_controls(self):
        return [w.bubble(entry["text"], entry["kind"] == "me") for entry in self.take.log]

    def _problem_bars(self):
        chips = []
        for bar, (severity, t) in bars(self.data["events"], self.data["bars"]).items():
            chips.append(ft.Container(ft.Text(str(bar), size=13, weight=ft.FontWeight.W_500, color="#ffffff" if severity is not None else None), width=38, height=34,
                                      alignment=ft.Alignment.CENTER, border_radius=8, ink=True, tooltip=f"Bar {bar}",
                                      bgcolor=theme.severity_color(severity) if severity is not None else ft.Colors.SURFACE_CONTAINER_HIGH, on_click=lambda e, t=t: self.app.run(self.seek, t)))
        return ft.Column([w.muted("Coloured bars have a problem; tap one to hear it.", 12), ft.Row(chips, wrap=True, spacing=6, run_spacing=6)], spacing=8)

    def _events(self):
        events = sorted(self.data["events"], key=lambda e: -e["severity"])
        tiles = []
        for e in events[:EVENTS_SHOWN]:
            title, detail = event_line(e)
            tiles.append(ft.Container(ft.Row([ft.Container(width=8, height=8, border_radius=4, bgcolor=theme.severity_color(e["severity"])),
                                              ft.Column([ft.Text(title, size=14, weight=ft.FontWeight.W_500), w.muted(detail, 12)], spacing=0, expand=True),
                                              ft.Icon(ft.Icons.PLAY_ARROW_ROUNDED, size=18, color=ft.Colors.ON_SURFACE_VARIANT)], spacing=12, vertical_alignment=ft.CrossAxisAlignment.CENTER),
                                      padding=ft.Padding.symmetric(horizontal=10, vertical=7), border_radius=8, ink=True,
                                      on_click=lambda _, t=max(0.0, e["start"] - 1.0): self.app.run(self.seek, t)))
        more = [w.muted(f"and {len(events) - EVENTS_SHOWN} smaller ones", 12)] if len(events) > EVENTS_SHOWN else []
        return ft.Column([w.muted("Most important moments", 12)] + (tiles or [w.muted("No problems were found.")]) + more, spacing=2)

    # ---- behaviour ----------------------------------------------------------------------------------------------------
    async def seek(self, seconds):
        if self.video is not None:
            await self.video.seek(ft.Duration(milliseconds=int(seconds * 1000)))
            await self.video.play()

    def show_feedback(self, text=None, error=None):
        """The feedback area: paragraphs of the teacher's words, a spinner while writing, or the problem with a retry."""
        box = self.feedback_box.controls
        box.clear()
        if text is not None:
            box += [ft.Text(p.strip(), size=15, selectable=True) for p in text.split("\n\n") if p.strip()]
        elif error is not None:
            box += [ft.Row([ft.Icon(ft.Icons.ERROR_OUTLINE, size=18, color=theme.OK), ft.Text(error, expand=True)], spacing=8),
                    ft.TextButton("Try again", icon=ft.Icons.REFRESH, on_click=lambda e: self.app.run(self.write_feedback))]
        else:
            box += [ft.Row([ft.ProgressRing(width=16, height=16, stroke_width=2), w.muted("Writing feedback...")], spacing=12)]
        if w.mounted(self.feedback_box):
            self.feedback_box.update()

    async def write_feedback(self):
        """Write the feedback for this piece (the model call runs off the interface thread) and show it, or why it could not be written."""
        if self.report.feedback:
            return self.show_feedback(self.report.feedback["text"])
        self.show_feedback()
        try:
            self.show_feedback((await asyncio.to_thread(self.app.controller.write_feedback))["text"])
        except Exception as e:                                    # ollama.LLMError is readable; anything else is shown as it is rather than lost
            self.show_feedback(error=str(e))

    async def send(self):
        text = self.question.value.strip() if self.question.value else ""
        if text:
            self.question.value = ""
            await self.say(text)

    async def say(self, text, shown=True):
        """One turn of the conversation: show the student's words (unless `shown` is False) and a waiting line, ask the model (off the interface thread), show its answer."""
        self.log.controls += ([w.bubble(text, True)] if shown else []) + [w.bubble("...", False)]
        await self._refresh()
        try:
            reply = await asyncio.to_thread(self.app.controller.ask, text, shown)
        except Exception as e:
            reply = str(e)
        self.log.controls[-1] = w.bubble(reply, False)
        await self._refresh()

    async def new_take_reply(self):
        """A new take has been analysed and is on screen: the teacher says how it went."""
        await self.say(TAKE_MESSAGE, shown=False)

    async def _refresh(self):
        for c in (self.log, self.question):
            if w.mounted(c):
                c.update()
        if w.mounted(self.scroller):
            await self.scroller.scroll_to(offset=-1, duration=250)             # to the end of the conversation


