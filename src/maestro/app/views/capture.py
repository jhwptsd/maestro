# Recording a take with the microphone: a sheet with a big button and a timer.
#
# `RecordSheet` is an AlertDialog the App shows; it records a WAV (flet_audio_recorder) into the app's storage and hands the file to `done(path)`.
# The recorder is passed in (`recorder=`) so tests can stand in for the microphone. Each recording gets its own file name, so a take already analysed
# (the report plays it back) is never overwritten by the next one.
import asyncio
import time

import flet as ft
import flet_audio_recorder as far

from maestro.app import theme, widgets as w


def clock(seconds):
    return f"{int(seconds // 60)}:{int(seconds % 60):02d}"


class RecordSheet:
    """Record the playing with the microphone. `done(path)` gets the WAV file."""

    def __init__(self, app, done, recorder=None):
        self.app, self.done = app, done
        self.recorder, self.started, self.recording, self.alive = recorder or app.recorder, 0.0, False, True
        self.timer = ft.Text("0:00", size=34, weight=ft.FontWeight.W_800)
        self.hint = w.muted("Put the microphone where it hears you well, then press the red button.", 13, text_align=ft.TextAlign.CENTER)
        self.button = ft.Container(ft.Icon(ft.Icons.FIBER_MANUAL_RECORD, color="#ffffff", size=40), width=84, height=84, border_radius=42, bgcolor=theme.BAD,
                                   alignment=ft.Alignment.CENTER, ink=True, on_click=lambda e: app.run(self.toggle),
                                   shadow=ft.BoxShadow(blur_radius=24, color=ft.Colors.with_opacity(0.4, theme.BAD), offset=ft.Offset(0, 8)))
        stage = ft.Container(ft.Icon(ft.Icons.GRAPHIC_EQ, size=72, color=theme.ACCENT), height=150, alignment=ft.Alignment.CENTER)
        self.dialog = ft.AlertDialog(title=ft.Text("Record your playing"), content=ft.Container(ft.Column([stage, self.timer, self.hint, self.button], spacing=14,
                                                                                                         horizontal_alignment=ft.CrossAxisAlignment.CENTER), width=420),
                                     actions=[ft.TextButton("Cancel", on_click=lambda e: self.close())], on_dismiss=lambda e: self._stopped())

    async def open(self):
        """Show the sheet, after checking that there is a microphone to record with."""
        if not await self.recorder.has_permission():
            return self.app.toast("Maestro needs the microphone to record. Allow it in the system settings.", error=True)
        self.app.page.show_dialog(self.dialog)

    async def toggle(self):
        """The red button: start, or stop and hand over the file."""
        if not self.recording:
            self.started, self.recording = time.monotonic(), True
            self.button.bgcolor, self.hint.value = theme.OK, "Recording. Press again to stop."
            self.button.content = ft.Icon(ft.Icons.STOP_ROUNDED, color="#ffffff", size=40)
            path = str(self.app.controller.storage / f"take_{time.time_ns()}.wav")
            await self.recorder.start_recording(output_path=path, configuration=far.AudioRecorderConfiguration(encoder=far.AudioEncoder.WAV, channels=1, sample_rate=44100))
            self.app.page.run_task(self._tick)
            self._refresh()
            return
        self.recording = False
        path = await self.recorder.stop_recording()
        self.close()
        if path:
            self.done(str(path))

    async def _tick(self):
        while self.recording and self.alive:
            self.timer.value = clock(time.monotonic() - self.started)
            if w.mounted(self.timer):
                self.timer.update()
            await asyncio.sleep(0.5)

    def _stopped(self):
        self.alive = False

    def _refresh(self):
        for c in (self.button, self.hint):
            if w.mounted(c):
                c.update()

    def close(self):
        self.alive = False
        if w.mounted(self.dialog):
            self.app.page.pop_dialog()
