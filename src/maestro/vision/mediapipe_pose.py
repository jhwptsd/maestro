# Body pose from any video with MediaPipe Pose (the pose model for instruments VioPose was not trained on: the cello and the double bass).
#
# VioPose is trained on violin playing and takes minutes; MediaPipe's pose landmarker is general (any body, any instrument), runs in a few seconds per
# minute of video on the CPU and installs with one pip package (`pip install mediapipe`). It gives, per frame, 33 body landmarks as "world" coordinates in
# metres (centred on the hips, y pointing down), which are converted here to the same 18 joints in millimetres as VioPose's (pose_io.VIOPOSE_JOINTS), so
# everything downstream (hands, bow axis, posture, visual pitch) is unchanged. Compared with VioPose the 3D is less exact (MediaPipe estimates depth from
# one camera with no model of the instrument) and the fingers are three points on the hand, not tracked individually: the bow arm and the
# left hand's travel are what is used, and both are visible to it.
#
# The model file (pose_landmarker_full.task, 9 MB, Apache-2.0) is downloaded once into the models folder (utils/paths.models_root) the first time it is
# needed. Frames are read through ffmpeg (already required), so OpenCV is not needed. Every failure is a PoseUnavailableError with a readable reason, which
# analyze() treats as "skip the movement analysis".
import subprocess
import urllib.request

import numpy as np

from maestro.utils.convert_video_type import probe
from maestro.utils.errors import PoseUnavailableError
from maestro.utils.ffmpeg import tool
from maestro.utils.paths import bundled_models, models_root
from maestro.vision.pose_io import VIOPOSE_JOINTS, pose_from_array

MODEL_URL = "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/latest/pose_landmarker_full.task"
MODEL_FILE = "pose_landmarker_full.task"
FPS = 30                          # the analysed video is converted to 30 fps (utils/convert_video_type), and so are the frames read here
MAX_WIDTH = 640                   # frames are scaled to this width for the model: more pixels do not make the landmarks better
LANDMARKS = {                     # MediaPipe landmark index of each of VioPose's joints
    "l_ankle": 27, "l_elbow": 13, "l_pelvis": 23, "l_knee": 25, "l_shoulder": 11, "l_wrist": 15,
    "r_ankle": 28, "r_elbow": 14, "r_pelvis": 24, "r_knee": 26, "r_shoulder": 12, "r_wrist": 16,
    "l_index": 19, "l_pinky": 17, "l_thumb": 21, "r_index": 20, "r_pinky": 18, "r_thumb": 22,
}
ORDER = [LANDMARKS[j] for j in VIOPOSE_JOINTS]


def model_path():
    """The pose landmarker model: in the models folder, else shipped with the app, else downloaded now (once) -> path. PoseUnavailableError if it cannot be had."""
    for path in (models_root() / "pose" / MODEL_FILE, bundled_models() / MODEL_FILE):
        if path.is_file():
            return path
    path = models_root() / "pose" / MODEL_FILE
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        part = path.with_suffix(".part")
        with urllib.request.urlopen(MODEL_URL, timeout=60) as response, open(part, "wb") as out:
            out.write(response.read())
        part.replace(path)
    except OSError as e:
        raise PoseUnavailableError(f"the pose model could not be downloaded ({e}); get {MODEL_URL} and put it in {path.parent}")
    return path


def landmarks_to_joints(world):
    """A MediaPipe world-landmark list (33 x (x, y, z) in metres) -> the (18, 3) joints in millimetres."""
    xyz = np.array([(p.x, p.y, p.z) for p in world], dtype=float)
    return xyz[ORDER] * 1000.0


def frames(video, fps=FPS):
    """Decode `video` through ffmpeg -> (width, height, an iterator of (height, width, 3) uint8 RGB frames at `fps`)."""
    info = probe(video)
    width = min(info.get("width") or MAX_WIDTH, MAX_WIDTH) // 2 * 2
    height = (info.get("height") or 480) * width // (info.get("width") or width) // 2 * 2
    proc = subprocess.Popen([tool("ffmpeg"), "-loglevel", "error", "-i", str(video), "-vf", f"fps={fps},scale={width}:{height}", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                            stdout=subprocess.PIPE)

    def read():
        size = width * height * 3
        try:
            while len(buffer := proc.stdout.read(size)) == size:
                yield np.frombuffer(buffer, np.uint8).reshape(height, width, 3)
        finally:
            proc.kill()
            proc.wait()
    return read()


def run_mediapipe(video, cancel=None):
    """Pose of the first person in `video` -> Pose (mm; NaN in the frames where nobody was found). PoseUnavailableError if MediaPipe is not installed, the model
    cannot be had, nobody is found at all, or `cancel` (a threading.Event) is set."""
    try:
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions, vision
    except ImportError:
        raise PoseUnavailableError("MediaPipe is not installed (pip install mediapipe)")
    options = vision.PoseLandmarkerOptions(base_options=BaseOptions(model_asset_path=str(model_path())), running_mode=vision.RunningMode.VIDEO)
    out = []
    with vision.PoseLandmarker.create_from_options(options) as landmarker:
        for i, rgb in enumerate(frames(video)):
            if cancel is not None and cancel.is_set():
                raise PoseUnavailableError("the pose estimation was cancelled")
            result = landmarker.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), round(i * 1000 / FPS))
            out.append(landmarks_to_joints(result.pose_world_landmarks[0]) if result.pose_world_landmarks else np.full((len(VIOPOSE_JOINTS), 3), np.nan))
    if not out or np.isnan(out).all():
        raise PoseUnavailableError("nobody was found in the video (the player must be in view)")
    return pose_from_array(np.stack(out), FPS)
