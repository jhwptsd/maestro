# The report's live traces and the pose skeleton (new file), drawn with flet_charts and flet.canvas from the data of gui/player.player_data.
#
# `Charts` builds one line chart per trace (pitch against the written notes, loudness, the error of every note, and with a pose the bow) and a playhead on
# each; `set_time(t)` moves the playheads with the video. `Skeleton` draws the estimated pose, front and side, at the frame of the video's time.
# Long traces are thinned to `POINTS` points so a phone can draw them.
import bisect

import flet as ft
import flet.canvas as cv
import flet_charts as fch

from maestro.app import theme
from maestro.app.widgets import mounted

POINTS = 500


def thin(t, y, limit=POINTS):
    """(t, y) lists -> at most `limit` points, dropping the gaps (None) of an unvoiced pitch trace."""
    pairs = [(a, b) for a, b in zip(t, y) if b is not None]
    step = max(1, len(pairs) // limit)
    return pairs[::step]


def _axis(show=True, size=34):
    return fch.ChartAxis(show_labels=show, label_size=size, show_min=False, show_max=False)


class Charts:
    """The trace charts of a report. `controls`: [(title, control)]; `set_time(t)` places every playhead.

    A playhead is a thin red line laid over the chart (a Stack), moved by changing its `left`: the chart itself, with its hundreds of points, is never re-sent,
    which is what made the first version lag. The line is placed from the chart's width (the chart reports it when it is laid out) and the room the left axis takes."""
    AXIS = 40                                    # width reserved for the left axis labels
    BOTTOM = 26                                  # height reserved for the bottom axis labels

    def __init__(self, traces):
        self.controls, self._heads, self._widths = [], [], {}
        T = traces
        pitch = thin(T["pitch"]["t"], T["pitch"]["midi"])
        if pitch:
            written = [(s, m) for n in T["pitch"]["score"] for s, m in ((n["start"], n["midi"]), (n["end"], n["midi"]))]
            self._add("Pitch against the written notes", [(written, ft.Colors.OUTLINE, 2.0, True), (pitch, theme.ACCENT, 2.0, False)])
        loud = thin(T["loudness"]["t"], T["loudness"]["db"])
        if loud:
            self._add("Loudness (dB)", [(loud, theme.ACCENT_2, 2.0, False)])
        notes = [(n["start"], n["cents"]) for n in T["notes"] if n.get("cents") is not None]
        if notes:
            self._add("How far each note is from pitch (cents)", [(notes, theme.OK, 2.0, False)], dots=True)
        bow = T.get("bow")
        if bow and bow.get("t"):
            self._add("Bow position", [(thin(bow["t"], bow["pos"]), theme.ACCENT, 2.0, False)])
        self.time = 0.0

    def _add(self, title, series, dots=False):
        lo = min(p[1] for s in series for p in s[0])
        hi = max(p[1] for s in series for p in s[0])
        pad = (hi - lo) * 0.08 or 1.0
        lo, hi = lo - pad, hi + pad
        data = [fch.LineChartData(points=[fch.LineChartDataPoint(x, y) for x, y in pts], color=color, stroke_width=width, curved=False,
                                  dash_pattern=[6, 4] if dashed else None, point=dots) for pts, color, width, dashed in series]
        xs = [p[0] for s in series for p in s[0]]
        chart = fch.LineChart(data_series=data, min_x=min(xs), max_x=max(xs), min_y=lo, max_y=hi, height=170, interactive=False,
                              left_axis=_axis(size=self.AXIS), bottom_axis=_axis(size=self.BOTTOM),
                              horizontal_grid_lines=fch.ChartGridLines(color=ft.Colors.with_opacity(0.1, "#808080")),
                              vertical_grid_lines=None, border=ft.Border.all(0, ft.Colors.TRANSPARENT),
                              on_size_change=lambda e, key=len(self._heads): self._resized(key, e.width))
        head = ft.Container(width=2, bgcolor=theme.BAD, left=self.AXIS, top=0, bottom=self.BOTTOM, opacity=0.9)
        self.controls.append((title, ft.Stack([chart, head], height=170)))
        self._heads.append((head, min(xs), max(xs)))

    def _resized(self, key, width):
        self._widths[key] = width
        self._place(key)

    def _place(self, key):
        head, lo, hi = self._heads[key]
        width = self._widths.get(key)
        if width and hi > lo:
            head.left = self.AXIS + (min(max(self.time, lo), hi) - lo) / (hi - lo) * (width - self.AXIS)
            if mounted(head):
                head.update()

    def set_time(self, t):
        self.time = t
        for key in range(len(self._heads)):
            self._place(key)


class Skeleton:
    """The pose as stick figures (front view left, side view right) on a canvas; `set_time(t)` picks the frame.

    The shapes are made once, one line per bone and one dot per hand in each view, and a frame only changes their coordinates, so what is sent to the screen is a few
    numbers (before, a fresh set of shapes and paints went out every frame). A bone or a hand that was not tracked is parked outside the canvas."""
    SIZE = 220
    OFF = -50.0                                                 # where untracked parts are parked

    def __init__(self, pose):
        self.pose, self.joints = pose, {j: i for i, j in enumerate(pose["joints"])}
        pts = [p for frame in pose["xyz"] for p in frame if p]
        self.bounds = tuple((min(p[k] for p in pts), max(p[k] for p in pts)) for k in range(3)) if pts else ((0, 1), (0, 1), (0, 1))
        bone = ft.Paint(color=theme.ACCENT, stroke_width=3, stroke_cap=ft.StrokeCap.ROUND, style=ft.PaintingStyle.STROKE)
        dots = {"r_hand": ft.Paint(color=theme.OK, style=ft.PaintingStyle.FILL), "l_hand": ft.Paint(color=theme.ACCENT_2, style=ft.PaintingStyle.FILL)}
        self.views = ((0, self.bounds[0][0], 0), (2, self.bounds[2][0], self.SIZE + 20))           # (axis drawn across, its minimum, left offset)
        self.lines = [[cv.Line(self.OFF, self.OFF, self.OFF, self.OFF, paint=bone) for _ in pose["edges"]] for _ in self.views]
        self.hands = [{n: cv.Circle(self.OFF, self.OFF, 6, paint=paint) for n, paint in dots.items() if n in self.joints} for _ in self.views]
        self.canvas = cv.Canvas(shapes=[s for v in range(2) for s in self.lines[v] + list(self.hands[v].values())], width=self.SIZE * 2 + 20, height=self.SIZE)
        self.frame = -1
        self.set_time(0.0)

    def place(self, frame):
        """Move the shapes to the pose of one frame."""
        size = self.SIZE
        (x0, x1), (y0, y1), (z0, z1) = self.bounds
        span = max(x1 - x0, y1 - y0, z1 - z0) or 1.0
        pts = self.pose["xyz"][frame]
        for v, (axis, lo, left) in enumerate(self.views):
            def at(p):
                return left + (p[axis] - lo) / span * (size - 20) + 10, size - 10 - (p[1] - y0) / span * (size - 20)
            for line, (a, b) in zip(self.lines[v], self.pose["edges"]):
                pa, pb = pts[self.joints[a]], pts[self.joints[b]]
                if pa and pb:
                    (line.x1, line.y1), (line.x2, line.y2) = at(pa), at(pb)
                else:
                    line.x1 = line.y1 = line.x2 = line.y2 = self.OFF
            for name, dot in self.hands[v].items():
                p = pts[self.joints[name]]
                dot.x, dot.y = at(p) if p else (self.OFF, self.OFF)

    def set_time(self, t):
        frame = min(max(0, round(t * self.pose["fps"])), len(self.pose["xyz"]) - 1)
        if frame != self.frame:
            self.frame = frame
            self.place(frame)
            if mounted(self.canvas):
                self.canvas.update()
