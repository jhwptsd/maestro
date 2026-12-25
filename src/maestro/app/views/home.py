# The new-piece screen: your playing, the score, optionally a professional recording, then Analyze.
#
# What is offered follows what is installed (utils/capabilities.py): PDF and image scores need Audiveris, and what is missing is said at the bottom.
import flet as ft

from maestro import instruments
from maestro.app import theme, widgets as w
from maestro.utils import capabilities

MEDIA = ["wav", "mp3", "m4a", "aac", "flac", "ogg", "mp4", "mov", "m4v", "webm", "mkv"]
SCORE = ["musicxml", "xml", "mxl", "mid", "midi"]
SCORE_SCANNED = ["pdf", "png", "jpg", "jpeg", "tif", "tiff"]          # these need the music reader (Audiveris)


def filename(path):
    return path.replace("\\", "/").rsplit("/", 1)[-1]


def step(number, title, hint, chosen, on_clear, actions):
    """One thing to provide: its title and hint, and either the file chosen (with a way to undo it) or the ways to provide it."""
    body = ft.Row([ft.Icon(ft.Icons.CHECK, size=18, color=theme.GOOD), ft.Text(filename(chosen), expand=True, max_lines=1, overflow=ft.TextOverflow.ELLIPSIS),
                   ft.TextButton("Change", on_click=on_clear)], spacing=8, vertical_alignment=ft.CrossAxisAlignment.CENTER) if chosen else ft.Row(actions, spacing=10)
    return w.card(ft.Column([ft.Row([ft.Text(f"{number}.", color=ft.Colors.ON_SURFACE_VARIANT), ft.Text(title, weight=ft.FontWeight.W_600)], spacing=6),
                             w.muted(hint, 12), body], spacing=8))


def missing_note():
    """What is not installed, as one quiet line (None when everything is)."""
    missing = [name for name, works, _ in capabilities.summary() if not works]
    return w.muted("Not installed: " + ", ".join(m.lower() for m in missing) + ". Maestro uses what is installed instead; Settings says how to get the rest.", 12) if missing else None


def instrument_picker(app):
    """What is played: one chip per instrument, the chosen one filled (it sets the pitch range, the part read from the score and the teacher)."""
    chips = [ft.Container(ft.Text(i.label, size=13, weight=ft.FontWeight.W_500, color="#ffffff" if i.name == app.controller.instrument else None),
                          padding=ft.Padding.symmetric(horizontal=14, vertical=7), border_radius=16, ink=True,
                          bgcolor=theme.ACCENT if i.name == app.controller.instrument else ft.Colors.SURFACE_CONTAINER_HIGH,
                          on_click=lambda e, n=i.name: (app.controller.set_instrument(n), app.home())) for i in instruments.INSTRUMENTS.values()]
    row = ft.Row([ft.Text("Instrument", color=ft.Colors.ON_SURFACE_VARIANT), *chips], spacing=8, wrap=True, run_spacing=6, vertical_alignment=ft.CrossAxisAlignment.CENTER)
    inst = instruments.get(app.controller.instrument)
    if capabilities.pose_ready(inst.name):
        return row
    need = "MediaPipe (pip install mediapipe)" if inst.pose_model == "mediapipe" else "VioPose (see the README)"
    return ft.Column([row, w.muted(f"Bowing and posture need {need}; without it Maestro still listens to the {inst.label.lower()} (pitch, rhythm, tone, expression).", 12)], spacing=6)


def build(app):
    """The new-piece screen as one control."""
    c, caps = app.controller, capabilities.detect()
    pick_video = lambda e: app.run(app.pick_video)
    forget = lambda setter: lambda e: (setter(None), app.home())
    steps = [step(1, "Your playing", "A recording of you playing the piece, with sound (video is welcome: it adds bowing and posture).", c.video, forget(c.set_video),
                  [w.quiet_button("Record", ft.Icons.MIC_NONE, lambda e: app.run(app.record_take)), w.quiet_button("Choose a file", ft.Icons.FOLDER_OPEN, pick_video)]),
             step(2, "The score", "MusicXML or MIDI" + (", PDF or an image" if caps["scan_reader"] else " (PDF and image scores need Audiveris)") + ".", c.score, forget(c.set_score),
                  [w.quiet_button("Choose a file", ft.Icons.FOLDER_OPEN, lambda e: app.run(app.pick_score))]),
             step(3, "A professional recording (optional)", "Your teacher can then say how your playing differs from theirs; their choices are shown as choices, not as the answer.",
                  c.reference, forget(c.set_reference), [w.quiet_button("Choose a file", ft.Icons.FOLDER_OPEN, lambda e: app.run(app.pick_reference))])]
    note = missing_note()
    body = ft.Column([w.heading("New piece", 26), w.muted("Add a recording and its score. Maestro listens, and your teacher talks it through with you.", 14), instrument_picker(app), *steps,
                      ft.Row([w.primary_button("Analyze", lambda e: app.run(app.start_analysis), enabled=c.ready)]), *([note] if note else [])], spacing=14)
    return ft.Column([w.centered(body)], scroll=ft.ScrollMode.AUTO, expand=True)
