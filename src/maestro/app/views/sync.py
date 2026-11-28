# Keeping the charts and the skeleton in time with the video (rewritten).
#
# What the screen needs is the video's position NOW. The player can only say where it was when it answered, and answers take time to travel, so the clock does
# three things: (1) every answer is treated as true for the moment it was taken, which is halfway between asking and hearing back (`sample(position, at)`), (2) while the
# video is playing the clock runs on by itself with the local clock, so the screen can be redrawn as often as it likes without asking anything, and (3) a
# new answer only NUDGES the running clock (by `GAIN` of the difference), so a slightly early or late answer never makes the pose jump back and forth; a big difference
# is a seek and is followed at once. Whether the video is playing is asked of the player directly (`set_playing`), never guessed from how often it speaks: the first
# version froze whenever the player sent few position events, and the second ran ahead of them and snapped back.
import time

SNAP = 0.35                       # a difference this large (seconds) is a seek: follow it at once
GAIN = 0.35                       # otherwise a new position moves the running clock this share of the way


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
        self.anchor, self.wall, self.is_playing = 0.0, now(), False

    def sample(self, seconds, at=None):
        """The player's position was `seconds` at the wall-clock moment `at` (default: now)."""
        at = self.now() if at is None else at
        if self.is_playing:
            predicted = self.anchor + (at - self.wall)
            error = seconds - predicted
            seconds = seconds if abs(error) > SNAP else predicted + GAIN * error
        self.anchor, self.wall = seconds, at

    def set_playing(self, playing):
        """The player says whether it is playing. Entering a pause holds the clock where it is; leaving it starts the clock from there."""
        if playing != self.is_playing:
            self.anchor, self.wall = self.time(), self.now()
            self.is_playing = playing

    def seek(self, seconds):
        """The app moved the video: follow at once (it is about to play)."""
        self.anchor, self.wall, self.is_playing = seconds, self.now(), True

    def time(self):
        """Where the video is now, in seconds."""
        return self.anchor + (self.now() - self.wall if self.is_playing else 0.0)
