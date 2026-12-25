# The Flet app itself: the page, the navigation between screens, and the actions the screens trigger.
#
# `main(page)` is what Flet calls. `App` owns the page, the Controller (the logic) and the services (file picker, microphone); the views in
# views/ are built from it and call back into it (`app.run(action)` runs an async action on the event loop or a plain one in a thread, so nothing slow
# ever runs on the interface). The page is the sidebar (the pieces) beside one screen; navigating is replacing the screen.
import asyncio
import inspect
import os

import flet as ft
import flet_audio_recorder as far

from maestro.app import theme, widgets as w
from maestro.app.controller import Controller
from maestro.app.views import analyzing, home, settings, sidebar
from maestro.app.views.capture import RecordSheet
from maestro.app.views.report import PieceView
from maestro.utils import capabilities
from maestro.utils.errors import InputError, ToolMissingError


class App:
    def __init__(self, page, controller=None):
        self.page = page
        self.controller = controller or Controller()
        self.picker, self.recorder = ft.FilePicker(), far.AudioRecorder()
        page.services.extend([self.picker, self.recorder])
        self.report_view = None
        self.shell, self.active = None, "new"                        # the row holding the sidebar and the screen; what the sidebar marks

    # ---- plumbing -----------------------------------------------------------------------------------------------------
    def run(self, action, *args):
        """Run an action off the interface: a coroutine function on the event loop, a plain function in a thread."""
        return self.page.run_task(action, *args) if inspect.iscoroutinefunction(action) else self.page.run_thread(action, *args)

    def show(self, screen, active="new"):
        """Put `screen` on the page, beside the sidebar, in place of the current one. `active`: "new", "settings" or a piece's id (what the sidebar marks)."""
        if self.report_view:
            self.report_view.alive = False
            self.report_view = None
        self.page.controls.clear()
        self.active = active
        self.shell = ft.Row([sidebar.build(self, active), ft.Container(screen, expand=True)], spacing=0, expand=True)
        self.page.add(ft.SafeArea(self.shell, expand=True))
        self.page.update()

    def refresh_sidebar(self):
        """Rebuild the list of pieces without touching the screen (a piece analysed in the background has finished, or failed)."""
        if self.shell:
            self.shell.controls[0] = sidebar.build(self, self.active)
            self.page.update()

    def toast(self, message, error=False):
        self.page.show_dialog(ft.SnackBar(ft.Text(message, color="#ffffff"), bgcolor=theme.BAD if error else None, duration=6000 if error else 3000))

    # ---- screens ------------------------------------------------------------------------------------------------------
    def home(self):
        """The new-piece form (what has been chosen so far is kept)."""
        self.show(home.build(self))

    def new_piece(self):
        self.controller.new_piece()
        self.home()

    def open_piece(self, piece_id):
        piece = self.controller.open_piece(piece_id)
        if piece and piece.analyzing:                                 # still being analysed: show how far it is
            self.show(piece.progress.control, piece.id)
        elif piece:
            self.report()

    async def delete_piece(self, piece_id):
        await asyncio.to_thread(self.controller.delete_piece, piece_id)
        if self.controller.piece:
            self.report()
        else:
            self.home()

    def show_take(self, index):
        self.controller.report.index = index
        self.report()

    async def settings_screen(self):
        self.show(settings.build(self, await asyncio.to_thread(self.controller.model_state)), "settings")

    def settings(self):
        self.run(self.settings_screen)

    def report(self):
        """The piece on screen, at its current take; the feedback starts being written as it opens (nothing is written again once it exists)."""
        view = PieceView(self, self.controller.piece)
        self.show(view.control, self.controller.piece.id)          # (leaving a screen marks its view as gone, so the new one is set after)
        self.report_view = view
        self.run(view.write_feedback)

    # ---- what the screens ask for -------------------------------------------------------------------------------------
    async def pick_video(self):
        await self._pick(self.controller.set_video, home.MEDIA)

    async def pick_reference(self):
        await self._pick(self.controller.set_reference, home.MEDIA)

    async def pick_score(self):
        caps = capabilities.detect()
        await self._pick(self.controller.set_score, home.SCORE + (home.SCORE_SCANNED if caps["scan_reader"] else []))

    async def _pick(self, setter, extensions):
        files = await self.picker.pick_files(allow_multiple=False, file_type=ft.FilePickerFileType.CUSTOM, allowed_extensions=extensions)
        if not files:
            return
        setter(files[0].path)
        self.home()

    async def record_take(self, done=None):
        """Record with the microphone. `done(path)` gets the file (default: it becomes the recording and the new-piece screen is shown again)."""
        if done is None:
            def done(path):
                self.controller.set_video(path)
                self.home()
        await RecordSheet(self, done).open()

    def new_take(self, path):
        """A new take is ready (uploaded or recorded): analyse it."""
        self.run(self.add_take, path)

    async def pick_take(self):
        files = await self.picker.pick_files(allow_multiple=False, file_type=ft.FilePickerFileType.CUSTOM, allowed_extensions=home.MEDIA)
        if files:
            self.new_take(files[0].path)

    async def add_take(self, path):
        """Analyse a new take behind a small progress window, add it to the report, and have the teacher comment (the take's card shows how the scores moved)."""
        view = analyzing.Analyzing()
        dialog = ft.AlertDialog(modal=True, title=ft.Text("Listening to your new take"),
                                content=ft.Container(ft.Column([view.dial, ft.Container(view.label, padding=ft.Padding.symmetric(horizontal=8))], spacing=16,
                                                               horizontal_alignment=ft.CrossAxisAlignment.CENTER, tight=True), width=360, padding=8))
        self.page.show_dialog(dialog)
        running = True

        async def ticker():
            while running:
                view.tick()
                try:
                    self.page.update()
                except RuntimeError:                                  # the window was closed or reconnected: nothing left to draw on
                    return
                await asyncio.sleep(0.25)
        self.page.run_task(ticker)
        try:
            await asyncio.to_thread(self.controller.add_take, path, view.update)
        except (InputError, ToolMissingError) as e:
            running = False
            self.page.pop_dialog()
            return self.toast(str(e), error=True)
        except Exception as e:
            running = False
            self.page.pop_dialog()
            return self.toast(f"Something went wrong: {e}", error=True)
        running = False
        self.page.pop_dialog()
        self.report()                                                 # the new take is the one on screen
        await self.report_view.new_take_reply()

    async def use_model(self, model):
        try:
            await asyncio.to_thread(self.controller.choose_model, model)
        except Exception as e:
            return self.toast(str(e), error=True)
        await self.settings_screen()

    async def get_model(self, model):
        """Download a writing model with its progress shown on the settings screen's toast line, then choose it."""
        self.toast(f"Downloading {model}...")
        try:
            await asyncio.to_thread(self.controller.download_model, model, lambda fraction, label: None)
        except Exception as e:
            return self.toast(str(e), error=True)
        self.toast(f"{model} is ready.")
        await self.settings_screen()

    async def start_analysis(self):
        """Analyse the chosen files as a new piece. It is listed in the sidebar at once and the analysis goes on in the background, so the user can look at settings
        or other pieces meanwhile; when it is done the report opens if its progress is still on screen, else a note says it is ready."""
        try:
            piece, recording = self.controller.begin_piece()
        except InputError as e:
            return self.toast(str(e), error=True)
        piece.progress = view = analyzing.Analyzing()
        self.show(view.control, piece.id)

        async def ticker():
            while piece.analyzing:
                view.tick()
                if self.active == piece.id:                           # (only what is on screen needs drawing)
                    try:
                        self.page.update()
                    except RuntimeError:                              # the window was closed or reconnected: nothing left to draw on
                        return
                await asyncio.sleep(0.25)
        self.page.run_task(ticker)
        try:
            await asyncio.to_thread(self.controller.run_piece, piece, recording, view.update)
        except Exception as e:                                        # unusable files (InputError, ToolMissingError) read well as they are; anything else is a bug: say so briefly
            wrong = isinstance(e, (InputError, ToolMissingError))
            if self.active == piece.id:
                self.home()
            else:
                self.refresh_sidebar()
            return self.toast(str(e) if wrong else f"Something went wrong: {e}", error=True)
        if self.active == piece.id:
            self.controller.piece = piece
            self.report()
        else:
            self.refresh_sidebar()
            self.toast(f"{piece.title} is ready.")


WINDOW, WINDOW_MIN = (1000, 860), (720, 600)


def main(page):
    if os.environ.get("FLET_APP_STORAGE_DATA"):                  # the installed app keeps its settings in its own folder
        os.environ.setdefault("MAESTRO_CONFIG", os.environ["FLET_APP_STORAGE_DATA"])
    theme.apply(page)
    page.window.width, page.window.height = WINDOW
    page.window.min_width, page.window.min_height = WINDOW_MIN
    App(page).home()
