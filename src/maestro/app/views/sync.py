# Keeping the charts and the skeleton in time with the video (new file).
#
# Asking the player "where are you?" over the Flet connection takes tens of milliseconds, and moving several charts for every answer is heavier still, so the
# first version lagged and ran behind the picture. Now the player's own position events (and a slow poll as a safety net, for platforms that send few) only
# set an ANCHOR, and `PlaybackClock.time()` extrapolates from it with the local clock while the video is playing, so the screen can be redrawn as often as it
# likes without asking the player anything. A position that stops changing means the video is paused (the clock then holds still); a seek re-anchors at once.
import time

STALL = 0.45                      # seconds without a changed position: the video is paused
JITTER = 0.08                     # a reported position this close to the prediction is the player's rounding, not a correction


def seconds_of(value):
    """The position in an event or a method result as seconds: a Duration, or a number of milliseconds (None if it is neither)."""
    ms = getattr(value, "in_milliseconds", None)
    if ms is None:
        try:
            ms = float(value)
        except (TypeError, ValueError):
            return None
    return ms / 1000.0


class PlaybackClock:
    def __init__(self, now=time.monotonic):
        self.now = now
        self.anchor, self.wall, self.changed, self.last = 0.0, now(), None, None

    def report(self, seconds):
        """The player says it is at `seconds`."""
        now = self.now()
        if self.last is None or seconds != self.last:
            self.changed = now
        predicted = self.time()
        if self.playing() and abs(predicted - seconds) < JITTER:
            pass                                                  # on course: keep the smooth prediction
        else:
            self.anchor, self.wall = seconds, now
        self.last = seconds

    def seek(self, seconds):
        """The app moved the video: follow at once (and expect it to play, until the player says otherwise)."""
        now = self.now()
        self.anchor, self.wall, self.changed, self.last = seconds, now, now, seconds

    def playing(self):
        return self.changed is not None and self.now() - self.changed <= STALL

    def time(self):
        """Where the video is now, in seconds."""
        return self.anchor + (self.now() - self.wall if self.playing() else 0.0)
