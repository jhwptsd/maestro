# Small building blocks shared by the screens: text styles, a flat card, pills, buttons, the stat, chat bubbles.
import flet as ft

from maestro.app import theme


def muted(text, size=13, **kw):
    return ft.Text(text, size=size, color=ft.Colors.ON_SURFACE_VARIANT, **kw)


def heading(text, size=20, **kw):
    return ft.Text(text, size=size, weight=ft.FontWeight.W_600, **kw)


def card(content, padding=18, **kw):
    """A flat surface with a hairline border."""
    return ft.Container(content, padding=padding, border_radius=theme.RADIUS, bgcolor=ft.Colors.SURFACE_CONTAINER_LOW, border=ft.Border.all(1, ft.Colors.OUTLINE_VARIANT), **kw)


def section(title, trailing=None):
    """A small section heading with an optional control on the right."""
    return ft.Row([ft.Text(title, size=13, weight=ft.FontWeight.W_600, color=ft.Colors.ON_SURFACE_VARIANT)] + ([trailing] if trailing else []),
                  alignment=ft.MainAxisAlignment.SPACE_BETWEEN, vertical_alignment=ft.CrossAxisAlignment.CENTER)


def pill(text, color=theme.ACCENT):
    """A small rounded tag."""
    return ft.Container(ft.Text(text, size=12, weight=ft.FontWeight.W_500, color=color), padding=ft.Padding.symmetric(horizontal=10, vertical=3), border_radius=999,
                        bgcolor=ft.Colors.with_opacity(0.12, color))


def primary_button(label, on_click, enabled=True):
    """The one call to action: solid accent, dimmed and inert when it cannot be used yet."""
    return ft.Container(ft.Text(label, size=14, weight=ft.FontWeight.W_600, color="#ffffff"), padding=ft.Padding.symmetric(horizontal=22, vertical=12),
                        border_radius=theme.RADIUS, bgcolor=theme.ACCENT, ink=True, opacity=1 if enabled else 0.4, on_click=on_click if enabled else None)


def quiet_button(label, icon, on_click):
    """A plain outlined button for the secondary choices."""
    return ft.OutlinedButton(content=label, icon=icon, on_click=on_click)


def stat(label, value):
    """A number over its label (None: not assessed); the number takes the colour of the score."""
    color = theme.score_color(value) if value is not None else ft.Colors.ON_SURFACE_VARIANT
    return ft.Column([ft.Text("-" if value is None else f"{value:.0f}", size=26, weight=ft.FontWeight.W_600, color=color), muted(label.capitalize(), 12)], spacing=0,
                     horizontal_alignment=ft.CrossAxisAlignment.START)


def bubble(text, mine):
    """One chat message. The student's is a soft box on the right; the teacher's is plain text on the left, like a letter."""
    if mine:
        inner = ft.Container(ft.Text(text, selectable=True), padding=ft.Padding.symmetric(horizontal=14, vertical=9), border_radius=14,
                             bgcolor=ft.Colors.SURFACE_CONTAINER_HIGH, expand=True, expand_loose=True)
        return ft.Row([ft.Container(width=60), inner], alignment=ft.MainAxisAlignment.END)
    return ft.Container(ft.Text(text, selectable=True), padding=ft.Padding.only(right=40))


def centered(content, max_width=theme.MAX_WIDTH, padding=ft.Padding.symmetric(horizontal=24, vertical=18)):
    """A column of content centred in a wide window, full width in a narrow one."""
    return ft.Row([ft.Container(content, max_width=max_width, padding=padding, expand=True)], alignment=ft.MainAxisAlignment.CENTER,
                  vertical_alignment=ft.CrossAxisAlignment.START)


def mounted(control):
    """True when `control` is on a page (Flet raises instead of answering when it is not, e.g. in tests or before the screen is shown)."""
    try:
        return control.page is not None
    except RuntimeError:
        return False


def walk(control):
    """Every control below `control`, itself included (for tests and for finding things on a screen)."""
    yield control
    for attr in ("controls", "content", "title", "leading", "trailing", "actions", "items"):
        child = getattr(control, attr, None)
        for item in (child if isinstance(child, list) else [child] if child is not None else []):
            if isinstance(item, ft.Control):
                yield from walk(item)


def texts(control):
    """All the text shown below `control`, in order."""
    return [c.value for c in walk(control) if isinstance(c, ft.Text) and c.value is not None]
