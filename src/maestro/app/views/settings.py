# The settings screen: the writing model (download or choose) and what is installed.
import flet as ft

from maestro.app import theme, widgets as w
from maestro.utils import capabilities


def model_card(app, state):
    """The writing model: what is in use, what else is installed, and downloads of small models (they run on this computer through Ollama)."""
    if not state["running"]:
        return w.card(ft.Column([w.heading("Written feedback", 16), ft.Text("Ollama is not running", weight=ft.FontWeight.W_500, color=theme.OK),
                                 w.muted("The written feedback is made by a small model running on this computer through Ollama (ollama.com). Install it and start it, then come back.", 12)],
                                spacing=8))
    rows = [w.muted(f"Using {state['model']}." if state["model"] else "No model downloaded yet: choose one below.", 13)]
    installed = {m["id"] for m in state["installed"]}
    # Every model found in Ollama comes first (whatever it is called), then the suggested ones that are not downloaded yet.
    models = [(m["id"], m["label"], True) for m in state["installed"]] + [(m["id"], m["label"], False) for m in state["suggested"] if m["id"] not in installed]
    for mid, label, have in models:
        using = mid == state["model"]
        action = w.pill("In use", theme.GOOD) if using else w.pill("Use", theme.ACCENT) if have else w.pill("Download", theme.ACCENT)
        rows.append(ft.Container(ft.Row([ft.Column([ft.Text(mid, weight=ft.FontWeight.W_500), w.muted(label.split("(", 1)[-1].rstrip(")") if "(" in label else "Installed", 11)], spacing=1, expand=True), action],
                                        vertical_alignment=ft.CrossAxisAlignment.CENTER), padding=ft.Padding.symmetric(horizontal=12, vertical=8), border_radius=8, ink=True,
                                 border=ft.Border.all(1, ft.Colors.OUTLINE_VARIANT), on_click=(lambda e, mid=mid, h=have: app.run(app.use_model if h else app.get_model, mid))))
    return w.card(ft.Column([w.heading("Written feedback", 16)] + rows, spacing=8))


def installed_card():
    """What Maestro found on this computer, and how to get what is missing."""
    rows = [ft.Row([ft.Icon(ft.Icons.CHECK_CIRCLE if works else ft.Icons.REMOVE_CIRCLE_OUTLINE, size=18, color=theme.GOOD if works else ft.Colors.OUTLINE),
                    ft.Column([ft.Text(name, size=14, weight=ft.FontWeight.W_500), w.muted("Installed" if works else how, 12)], spacing=1, expand=True)],
                   spacing=12, vertical_alignment=ft.CrossAxisAlignment.START) for name, works, how in capabilities.summary()]
    return w.card(ft.Column([w.heading("What is installed", 16)] + rows, spacing=12))


def build(app, state):
    return ft.Column([w.centered(ft.Column([w.heading("Settings", 26), model_card(app, state), installed_card()], spacing=14, horizontal_alignment=ft.CrossAxisAlignment.STRETCH))],
                     scroll=ft.ScrollMode.AUTO, expand=True)
