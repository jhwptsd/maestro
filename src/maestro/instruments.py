# The instruments Maestro can listen to, and everything about them that the analysis needs to know.
#
# One table (`INSTRUMENTS`) holds what differs between a violin, a viola, a cello and a double bass: the range (which bounds the pitch search and the
# score clean-up), the open strings, the vibrato a player of it would use, how quickly its notes speak (timing and attack tolerances), and the words the
# teacher uses. Everything else in the pipeline asks `get(name)` instead of assuming a violin. Pitches are MIDI numbers of the SOUNDING notes.
from dataclasses import dataclass
from typing import Optional, Tuple

DEFAULT = "violin"


@dataclass(frozen=True)
class Instrument:
    name: str
    open_strings: Tuple[int, ...]          # MIDI pitch of each open string, lowest first
    min_midi: int                          # lowest / highest sounding note kept when reading a score (below / above are misreads)
    max_midi: int
    fmin: Optional[float]                  # pitch-search limits in Hz (None: the pitch backend's own default, which is made for the violin)
    fmax: Optional[float]
    vibrato_rate: Optional[Tuple[float, float]]    # comfortable vibrato rate in Hz; None: vibrato is not expected (the bass) and is not assessed
    vibrato_extent: Tuple[float, float]            # comfortable half peak-to-peak width in cents
    slowness: float                        # how slowly its notes speak relative to the violin: scales the timing and attack tolerances
    part_words: Tuple[str, ...]            # words (lower case, whole words) that mark its part's name in a multi-part score
    advice: str = ""                       # what a teacher of it keeps in mind (added to the teacher's instructions)
    pose_model: str = "viopose"            # which model finds the body: "viopose" (trained on violin playing: violin, viola) or "mediapipe" (any body: cello, bass)
    string_length_mm: float = 325.0        # vibrating string length (nut to bridge): the left hand's reach along the neck, for the visual pitch estimate
    hand_far_is_first: bool = True         # the left hand is furthest from the shoulder in first position (violin, viola); else it is closest (cello, bass: the neck
    #                                        points away from the player, so the hand comes down it, away from the shoulder, as the pitch rises)
    trust_hand_geometry: bool = True       # the uncalibrated hand-position pitch is good enough to be held against the audio (else only a calibrated one is)
    shoulder_rest: bool = True             # a tilted shoulder line can come from the shoulder rest's height (violin, viola)

    @property
    def label(self):
        return {"violin": "Violin", "viola": "Viola", "cello": "Cello", "bass": "Double bass"}[self.name]

    @property
    def first_position_mm(self):
        """Where a finger in the middle of first position presses, from the nut (about a minor third up: 55 mm on a 325 mm violin string)."""
        return self.string_length_mm * 55.0 / 325.0

    @property
    def teacher(self):
        """How the teacher is described in a prompt: 'violin teacher', 'double bass teacher'."""
        return f"{self.label.lower()} teacher"

    @property
    def sound(self):
        """The instrument as the tone prompts of the neural judge name it."""
        return self.label.lower()


INSTRUMENTS = {i.name: i for i in (
    # violin: G3 D4 A4 E5. Limits None so the pitch backends keep their long-tested violin defaults.
    Instrument("violin", (55, 62, 69, 76), 55, 108, None, None, (4.5, 8.0), (12, 45), 1.0, ("violin", "violino", "violon"),
               "Shifts are made along the neck while the hand stays close to the body; mention the string and position when the measurements allow it."),
    # viola: C3 G3 D4 A4, a fifth below the violin.
    Instrument("viola", (48, 55, 62, 69), 46, 96, 120.0, 1800.0, (4.5, 7.5), (12, 45), 1.1, ("viola", "alto", "alt", "bratsche"),
               "It is played like the violin but larger and heavier: the notes need more arm weight in the bow and a wider finger spacing, and the sound speaks a little later.",
               string_length_mm=370.0),
    # cello: C2 G2 D3 A3. Notes speak more slowly, the vibrato is a little slower and wider.
    Instrument("cello", (36, 43, 50, 57), 34, 88, 60.0, 1500.0, (4.0, 7.0), (12, 50), 1.25, ("cello", "violoncello", "violoncelle", "violonchelo"),
               "It is held between the knees and the left hand uses wide finger spacing, extensions and thumb position high on the fingerboard. The big strings speak slowly, so a note can \
sound late because of the bow's weight and speed at the start, not only the timing.",
               pose_model="mediapipe", string_length_mm=690.0, hand_far_is_first=False, trust_hand_geometry=False, shoulder_rest=False),
    # double bass: E1 A1 D2 G2 (sounding; it is written an octave higher). Slowest to speak; vibrato is rare. CREPE's floor is 32.7 Hz (C1).
    Instrument("bass", (28, 33, 38, 43), 27, 79, 38.0, 800.0, None, (10, 50), 1.5, ("bass", "contrabass", "double bass", "kontrabass", "contrabajo", "contrebasse"),
               "The strings are long and thick and speak slowly, so late notes are often a matter of starting the bow early and with enough weight; shifts are large and the hand \
must be set early. Vibrato is not expected and is not assessed. Low notes are heard against the room: do not over-read small pitch differences.",
               pose_model="mediapipe", string_length_mm=1040.0, hand_far_is_first=False, trust_hand_geometry=False, shoulder_rest=False),
)}


def get(name=None):
    """The Instrument called `name` (case-insensitive; None gives the violin). ValueError, readable, for an unknown name."""
    key = (name or DEFAULT).strip().lower()
    key = {"double bass": "bass", "double-bass": "bass", "contrabass": "bass", "upright bass": "bass"}.get(key, key)
    if key not in INSTRUMENTS:
        raise ValueError(f"Unknown instrument {name!r}. Choose one of: {', '.join(INSTRUMENTS)}.")
    return INSTRUMENTS[key]


def names():
    return list(INSTRUMENTS)
