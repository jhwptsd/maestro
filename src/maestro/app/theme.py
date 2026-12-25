# The look of the app: a warm paper-and-ink palette with one muted accent, light and dark, and the colours of a score or a problem.
#
# The surfaces are set explicitly (Material's own tinted ones look generic); everything else asks Material for its role (ft.Colors.SURFACE_CONTAINER ...), so the
# widgets follow whichever of the two themes the system is in. Only the three semantic colours (good / middling / bad) are fixed, muted so they read on both.
import flet as ft

ACCENT = "#b4532a"                 # terracotta
GOOD, OK, BAD = "#4f8a5b", "#c58a2b", "#b5483f"
SEVERITY = ("#c9a94a", OK, BAD)    # minor, moderate, severe
RADIUS = 12
MAX_WIDTH = 760                    # the conversation column: comfortable to read, not stretched across a wide window
SIDEBAR_WIDTH = 264

LIGHT = dict(surface="#faf9f5", on_surface="#2b2926", on_surface_variant="#6f6a62", surface_container_lowest="#ffffff", surface_container_low="#f5f3ee",
             surface_container="#efece5", surface_container_high="#e8e4dc", surface_container_highest="#e0dbd1", outline="#b9b2a5", outline_variant="#dcd7cc")
DARK = dict(surface="#1f1e1c", on_surface="#ece9e2", on_surface_variant="#a29c91", surface_container_lowest="#181715", surface_container_low="#252421",
            surface_container="#2b2a27", surface_container_high="#34322e", surface_container_highest="#3d3b37", outline="#6b665d", outline_variant="#3f3d38")


def score_color(value):
    """A 0-100 score: green from 85, amber from 60, else red."""
    return GOOD if value >= 85 else OK if value >= 60 else BAD


def severity_color(severity):
    """A problem's severity 0-1: minor, moderate, severe."""
    return SEVERITY[0 if severity < 0.34 else 1 if severity < 0.67 else 2]


def _scheme(colors):
    return ft.Theme(use_material3=True, color_scheme=ft.ColorScheme(primary=ACCENT, on_primary="#ffffff", primary_container=ACCENT, on_primary_container="#ffffff",
                                                                   error=BAD, **colors))


def apply(page):
    """Theme, background and spacing of the page: follows the system's light or dark setting."""
    page.title = "Maestro"
    page.padding = 0
    page.spacing = 0
    page.theme_mode = ft.ThemeMode.SYSTEM
    page.theme, page.dark_theme = _scheme(LIGHT), _scheme(DARK)
    page.bgcolor = ft.Colors.SURFACE
