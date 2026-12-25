# The sidebar: the app's name, a button for a new piece, the list of pieces worked on (newest first) and Settings.
import flet as ft

from maestro.app import theme, widgets as w


def row(content, active, on_click):
    """One clickable line of the sidebar; the active one is shaded."""
    return ft.Container(content, padding=ft.Padding.symmetric(horizontal=12, vertical=9), border_radius=8, ink=True, on_click=on_click,
                        bgcolor=ft.Colors.SURFACE_CONTAINER_HIGH if active else None)


def piece_row(app, piece, active):
    """A piece: its title, how many takes and the latest overall score, and a menu to delete it."""
    takes = piece.report.takes
    if piece.analyzing:                                        # (nothing to open or delete yet but its progress)
        detail, menu = "Analyzing...", ft.Container(ft.ProgressRing(width=14, height=14, stroke_width=2, color=theme.ACCENT), padding=ft.Padding.only(right=8))
    else:
        overall = takes[-1].data["scores"].get("overall")
        detail = f"{len(takes)} take" + ("s" if len(takes) != 1 else "") + (f" - {overall:.0f}" if overall is not None else "")
    menu = menu if piece.analyzing else ft.PopupMenuButton(icon=ft.Icons.MORE_HORIZ, icon_size=18, tooltip="More", items=[ft.PopupMenuItem(content="Delete", icon=ft.Icons.DELETE_OUTLINE,
                                                                                                           on_click=lambda e, i=piece.id: app.run(app.delete_piece, i))])
    label = ft.Column([ft.Text(piece.title, size=14, max_lines=1, overflow=ft.TextOverflow.ELLIPSIS, weight=ft.FontWeight.W_500), w.muted(detail, 12)], spacing=0, expand=True)
    return row(ft.Row([label, menu], spacing=0, vertical_alignment=ft.CrossAxisAlignment.CENTER), active, lambda e, i=piece.id: app.open_piece(i))


def build(app, active):
    """`active`: "new", "settings" or the id of the piece on screen."""
    c = app.controller
    new = row(ft.Row([ft.Icon(ft.Icons.ADD, size=18), ft.Text("New piece", size=14, weight=ft.FontWeight.W_500)], spacing=10), active == "new", lambda e: app.new_piece())
    pieces = [piece_row(app, p, active == p.id) for p in c.pieces] or [ft.Container(w.muted("Pieces you work on will be listed here.", 12), padding=12)]
    settings = row(ft.Row([ft.Icon(ft.Icons.SETTINGS_OUTLINED, size=18), ft.Text("Settings", size=14)], spacing=10), active == "settings", lambda e: app.settings())
    return ft.Container(ft.Column([ft.Container(ft.Text("Maestro", size=20, weight=ft.FontWeight.W_600), padding=ft.Padding.only(left=12, top=8, bottom=14)), new,
                                   ft.Container(w.section("Pieces"), padding=ft.Padding.only(left=12, right=12, top=18, bottom=4)),
                                   ft.Column(pieces, spacing=2, scroll=ft.ScrollMode.AUTO, expand=True), settings], spacing=2),
                        width=theme.SIDEBAR_WIDTH, padding=12, bgcolor=ft.Colors.SURFACE_CONTAINER_LOW, border=ft.Border(right=ft.BorderSide(1, ft.Colors.OUTLINE_VARIANT)))
