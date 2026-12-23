"""
perception.py — Node A: local edge perception
camera -> mediapipe pose+gesture -> moondream2 -> annotated display
"""
import math
import os
import re
import stat
import tempfile
import time
import threading
import unicodedata
from datetime import datetime
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
import ollama
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python.vision import (
    PoseLandmarker,
    PoseLandmarkerOptions,
    GestureRecognizer,
    GestureRecognizerOptions,
    RunningMode,
)
from rich.console import Console

from model_assets import MAX_MODEL_ASSET_BYTES
from config import (
    CAMERA_INDEX,
    CAPTURE_INTERVAL_SEC,
    MEDIAPIPE_CONFIDENCE,
    GREEN_BOX_COLOR,
    GREEN_BOX_THICKNESS,
    TEXT_COLOR,
    TEXT_FONT_SCALE,
    TEXT_THICKNESS,
    PERSON_BOX_PADDING,
    HAND_DOT_COLOR,
    HAND_LINE_COLOR,
    HAND_DOT_RADIUS,
    GESTURE_COLOR,
    MOONDREAM_MODEL,
    MOONDREAM_PROMPT,
    LOCAL_CLASSIFIER_MODEL,
    OLLAMA_HOST,
    OLLAMA_TIMEOUT_SEC,
    LOG_A,
)

console = Console()

_POSE_MODEL  = Path(__file__).parent / "pose_landmarker_lite.task"
_GESTURE_MODEL = Path(__file__).parent / "gesture_recognizer.task"
_MAX_DESCRIPTION_CHARS = 1000
_MAX_CONTEXT_CHARS = 2000
_MAX_TEXT_INPUT_CHARS = 20_000
_MAX_CLASSIFIER_RESPONSE_CHARS = 100
_MAX_MODEL_ASSET_BYTES = MAX_MODEL_ASSET_BYTES


def _read_runtime_model_asset(path: Path) -> bytes:
    """Return one bounded descriptor-owned model snapshot before camera activation."""
    path_metadata = os.lstat(path)
    if stat.S_ISLNK(path_metadata.st_mode):
        raise ValueError("model asset must not be a symbolic link")
    flags = os.O_RDONLY
    if hasattr(os, "O_CLOEXEC"):
        flags |= os.O_CLOEXEC
    if hasattr(os, "O_NONBLOCK"):
        flags |= os.O_NONBLOCK
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    descriptor = os.open(path, flags)
    try:
        metadata = os.fstat(descriptor)
        if not os.path.samestat(path_metadata, metadata):
            raise ValueError("model asset changed while opening")
        if not stat.S_ISREG(metadata.st_mode):
            raise ValueError("model asset must be a regular file")
        if metadata.st_size == 0:
            raise ValueError("model asset must not be empty")
        if metadata.st_size > _MAX_MODEL_ASSET_BYTES:
            raise ValueError("model asset exceeds the runtime size budget")
        chunks: list[bytes] = []
        remaining = _MAX_MODEL_ASSET_BYTES + 1
        while remaining:
            chunk = os.read(descriptor, min(1024 * 1024, remaining))
            if not chunk:
                break
            chunks.append(chunk)
            remaining -= len(chunk)
        asset = b"".join(chunks)
        final_metadata = os.fstat(descriptor)
        if (
            len(asset) > _MAX_MODEL_ASSET_BYTES
            or len(asset) != metadata.st_size
            or final_metadata.st_size != metadata.st_size
            or final_metadata.st_mtime_ns != metadata.st_mtime_ns
            or final_metadata.st_ctime_ns != metadata.st_ctime_ns
        ):
            raise ValueError("model asset changed while reading")
        return asset
    finally:
        os.close(descriptor)


def _next_video_timestamp_ms(started_at: float, previous_ms: int, *, now: float | None = None) -> int:
    """Return a strictly increasing MediaPipe timestamp from the monotonic clock."""
    current = time.monotonic() if now is None else now
    elapsed_ms = max(0, int((current - started_at) * 1000))
    return max(previous_ms + 1, elapsed_ms)


def _create_ollama_client(host: str = OLLAMA_HOST, timeout: float = OLLAMA_TIMEOUT_SEC):
    """Create a client whose connect/read/write/pool waits are explicitly bounded."""
    return ollama.Client(host=host, timeout=timeout)


_ollama_client = _create_ollama_client()

_latest_raw_frame: np.ndarray | None = None
_latest_frame_captured_at: float | None = None
_latest_frame_condition = threading.Condition()
_latest_frame_lock = _latest_frame_condition
_stop_event = threading.Event()
_session_generation = 0
_session_lock = threading.Lock()


def _clean_text(value: object, *, field: str, limit: int) -> str:
    if not isinstance(value, str):
        raise ValueError(f"{field} must be text")
    if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
        raise ValueError("text limit must be a positive integer")
    if limit > _MAX_CONTEXT_CHARS:
        raise ValueError(f"text limit must be at most {_MAX_CONTEXT_CHARS}")
    text = " ".join(value[:_MAX_TEXT_INPUT_CHARS].split())
    text = "".join(
        ch
        for ch in text
        if unicodedata.category(ch) not in {"Cc", "Cf", "Cs", "Zl", "Zp"}
    ).strip()
    if not text:
        raise ValueError(f"{field} must not be empty")
    if len(text) > limit:
        text = text[:limit].rstrip()
    return text


def _validate_frame(frame: object) -> np.ndarray:
    if not isinstance(frame, np.ndarray):
        raise ValueError("camera frame must be a numpy array")
    if frame.size == 0 or frame.ndim not in (2, 3):
        raise ValueError("camera frame has invalid dimensions")
    if frame.ndim == 3 and frame.shape[2] not in (1, 3, 4):
        raise ValueError("camera frame has unsupported channel count")
    if not np.issubdtype(frame.dtype, np.number) or np.issubdtype(
        frame.dtype, np.complexfloating
    ):
        raise ValueError("camera frame must contain real numeric pixels")
    if np.issubdtype(frame.dtype, np.floating) and not np.isfinite(frame).all():
        raise ValueError("camera frame contains non-finite pixels")
    return frame


def get_latest_frame(*, captured_after: float | None = None) -> np.ndarray | None:
    """Return an isolated frame copy, optionally requiring a fresh capture."""
    if captured_after is not None and (
        isinstance(captured_after, bool)
        or not isinstance(captured_after, (int, float))
        or not math.isfinite(captured_after)
    ):
        raise ValueError("captured_after must be a finite monotonic timestamp")
    with _latest_frame_lock:
        if _latest_raw_frame is None:
            return None
        if captured_after is not None and (
            _latest_frame_captured_at is None or _latest_frame_captured_at < captured_after
        ):
            return None
        return _latest_raw_frame.copy()


def wait_for_latest_frame(*, captured_after: float, timeout: float) -> np.ndarray | None:
    """Wait until a fresh frame arrives, shutdown starts, or the deadline expires."""
    if (
        isinstance(timeout, bool)
        or not isinstance(timeout, (int, float))
        or not math.isfinite(timeout)
        or not 0 < timeout <= 3600
    ):
        raise ValueError("frame wait timeout must be a finite number from 0 to 3600 seconds")
    if (
        isinstance(captured_after, bool)
        or not isinstance(captured_after, (int, float))
        or not math.isfinite(captured_after)
    ):
        raise ValueError("captured_after must be a finite monotonic timestamp")

    def _ready() -> bool:
        return _stop_event.is_set() or (
            _latest_raw_frame is not None
            and _latest_frame_captured_at is not None
            and _latest_frame_captured_at >= captured_after
        )

    with _latest_frame_condition:
        _latest_frame_condition.wait_for(_ready, timeout=timeout)
        if not _ready() or _stop_event.is_set() or _latest_raw_frame is None:
            return None
        return _latest_raw_frame.copy()


def _clear_latest_frame() -> None:
    global _latest_raw_frame, _latest_frame_captured_at
    with _latest_frame_condition:
        _latest_raw_frame = None
        _latest_frame_captured_at = None
        _latest_frame_condition.notify_all()


def _store_latest_frame(frame: np.ndarray) -> None:
    global _latest_raw_frame, _latest_frame_captured_at
    owned_frame = _validate_frame(frame).copy()
    with _latest_frame_condition:
        _latest_raw_frame = owned_frame
        _latest_frame_captured_at = time.monotonic()
        _latest_frame_condition.notify_all()


def _begin_perception_session() -> int:
    """Return a unique generation used to reject work left by an older session."""
    global _session_generation
    with _session_lock:
        _session_generation += 1
        return _session_generation


def _session_is_current(generation: int) -> bool:
    with _session_lock:
        return generation == _session_generation


def get_perception_session_generation() -> int:
    """Return the current generation for work that must not cross a restart."""
    with _session_lock:
        return _session_generation


def _session_should_run(generation: int) -> bool:
    """Keep capture work scoped to the generation that owns the camera."""
    return _session_is_current(generation) and not _stop_event.is_set()


_HAND_CONNECTIONS = [
    (0,1),(1,2),(2,3),(3,4),
    (0,5),(5,6),(6,7),(7,8),
    (0,9),(9,10),(10,11),(11,12),
    (0,13),(13,14),(14,15),(15,16),
    (0,17),(17,18),(18,19),(19,20),
    (5,9),(9,13),(13,17),
]

_GESTURE_LABEL = {
    "None":         "",
    "Closed_Fist":  "FIST",
    "Open_Palm":    "PALM",
    "Pointing_Up":  "POINT",
    "Thumb_Down":   "THUMB-",
    "Thumb_Up":     "THUMB+",
    "Victory":      "PEACE",
    "ILoveYou":     "ILY",
}


def _pose_confidence(landmarks: list) -> float:
    key_ids = {0, 11, 12, 23, 24}
    vals = []
    for i, landmark in enumerate(landmarks):
        if i not in key_ids:
            continue
        visibility = getattr(landmark, "visibility", None)
        if isinstance(visibility, bool) or not isinstance(visibility, (int, float)):
            continue
        if math.isfinite(visibility):
            vals.append(min(1.0, max(0.0, float(visibility))))
    return sum(vals) / len(vals) if vals else 0.0


def _get_person_bbox(
    landmarks: list, frame_h: int, frame_w: int
) -> tuple[int, int, int, int] | None:
    points = []
    for landmark in landmarks:
        visibility = getattr(landmark, "visibility", None)
        x = getattr(landmark, "x", None)
        y = getattr(landmark, "y", None)
        values = (visibility, x, y)
        if any(isinstance(value, bool) or not isinstance(value, (int, float)) for value in values):
            continue
        if not all(math.isfinite(value) for value in values):
            continue
        if visibility > MEDIAPIPE_CONFIDENCE:
            points.append((x * frame_w, y * frame_h))
    xs = [point[0] for point in points]
    ys = [point[1] for point in points]
    if not xs:
        return None
    x1 = max(0, int(min(xs)) - PERSON_BOX_PADDING)
    y1 = max(0, int(min(ys)) - PERSON_BOX_PADDING)
    x2 = max(0, min(frame_w, int(max(xs)) + PERSON_BOX_PADDING))
    y2 = max(0, min(frame_h, int(max(ys)) + PERSON_BOX_PADDING))
    if x2 <= x1 or y2 <= y1:
        return None
    return x1, y1, x2, y2


def _wrap_text(text: str, max_chars: int) -> list[str]:
    if (
        isinstance(max_chars, bool)
        or not isinstance(max_chars, int)
        or not 1 <= max_chars <= _MAX_DESCRIPTION_CHARS
    ):
        raise ValueError(
            f"text wrap limit must be an integer from 1 to {_MAX_DESCRIPTION_CHARS}"
        )

    words = text.split()
    lines, cur = [], ""
    for word in words:
        while len(word) > max_chars:
            if cur:
                lines.append(cur)
                cur = ""
            lines.append(word[:max_chars])
            word = word[max_chars:]
        if not word:
            continue
        if not cur:
            cur = word
        elif len(cur) + len(word) + 1 <= max_chars:
            cur = f"{cur} {word}"
        else:
            lines.append(cur)
            cur = word
    if cur:
        lines.append(cur)
    return lines or [""]


def _fit_label_lines(lines: list[str], max_lines: int) -> list[str]:
    """Keep an overlay inside its vertical budget and mark clipped model text."""
    if isinstance(max_lines, bool) or not isinstance(max_lines, int) or max_lines < 1:
        raise ValueError("label line budget must be a positive integer")
    if len(lines) <= max_lines:
        return lines
    visible = lines[:max_lines]
    last = visible[-1]
    visible[-1] = (last[:-1] + "…") if last else "…"
    return visible


def _draw_label(frame: np.ndarray, text: str, x: int, y: int, max_width: int = 380,
                color: tuple = None) -> None:
    if not text:
        return
    color = color or TEXT_COLOR
    font   = cv2.FONT_HERSHEY_SIMPLEX
    lh     = int(TEXT_FONT_SCALE * 38 + 8)
    mc     = max(8, max_width // max(1, int(TEXT_FONT_SCALE * 16)))
    lines  = _wrap_text(text, mc)
    fh, fw = frame.shape[:2]
    lines  = _fit_label_lines(lines, max(1, (fh - 10) // lh))
    bg_w   = min(
        max(cv2.getTextSize(l, font, TEXT_FONT_SCALE, TEXT_THICKNESS)[0][0] for l in lines) + 14,
        max(1, fw - 8),
    )
    bg_h   = lh * len(lines) + 10
    left   = min(max(0, x - 4), max(0, fw - bg_w - 4))
    top    = min(max(0, y - lh + 4), max(0, fh - bg_h))
    ov = frame.copy()
    cv2.rectangle(ov, (left, top), (min(fw - 1, left + bg_w), min(fh - 1, top + bg_h)), (0,0,0), -1)
    cv2.addWeighted(ov, 0.55, frame, 0.45, 0, frame)
    for i, line in enumerate(lines):
        cv2.putText(frame, line, (left + 4, top + lh + i*lh), font, TEXT_FONT_SCALE, color, TEXT_THICKNESS, cv2.LINE_AA)


def _draw_hand(frame: np.ndarray, hand_landmarks: list, gesture: str, handedness: str) -> None:
    fh, fw = frame.shape[:2]
    pts: list[tuple[int, int] | None] = []
    for landmark in hand_landmarks:
        x = getattr(landmark, "x", None)
        y = getattr(landmark, "y", None)
        if (
            isinstance(x, bool)
            or isinstance(y, bool)
            or not isinstance(x, (int, float))
            or not isinstance(y, (int, float))
            or not math.isfinite(x)
            or not math.isfinite(y)
        ):
            pts.append(None)
            continue
        pts.append((int(x * fw), int(y * fh)))
    for a, b in _HAND_CONNECTIONS:
        if a >= len(pts) or b >= len(pts) or pts[a] is None or pts[b] is None:
            continue
        pa, pb = pts[a], pts[b]
        if 0 <= pa[0] < fw and 0 <= pa[1] < fh and 0 <= pb[0] < fw and 0 <= pb[1] < fh:
            cv2.line(frame, pa, pb, HAND_LINE_COLOR, 1, cv2.LINE_AA)
    for i, point in enumerate(pts):
        if point is None:
            continue
        px, py = point
        if 0 <= px < fw and 0 <= py < fh:
            r = HAND_DOT_RADIUS + 2 if i in (4, 8, 12, 16, 20) else HAND_DOT_RADIUS
            cv2.circle(frame, (px, py), r, HAND_DOT_COLOR, -1, cv2.LINE_AA)
            cv2.circle(frame, (px, py), r, (0, 0, 0), 1, cv2.LINE_AA)
    label = _GESTURE_LABEL.get(gesture, gesture)
    if label and pts and pts[0] is not None:
        wx, wy = pts[0]
        side = "L" if handedness == "Left" else "R"
        tag = f"[{side}] {label}"
        cv2.putText(frame, tag, (wx - 20, max(0, wy - 12)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, GESTURE_COLOR, 2, cv2.LINE_AA)


def _draw_hud(frame: np.ndarray, now: float, last_t: float,
              person: bool, analyzing: bool, fps: float) -> None:
    fh, fw = frame.shape[:2]
    if analyzing:
        scan = "scanning..."
    else:
        nxt = max(0, CAPTURE_INTERVAL_SEC - (now - last_t))
        scan = f"next_scan={nxt:.0f}s"
    lines = [
        "CYBER-SUPEREGO v0.1",
        datetime.now().strftime("%H:%M:%S"),
        f"fps={fps:.1f}  person={'1' if person else '0'}",
        scan,
    ]
    font = cv2.FONT_HERSHEY_SIMPLEX
    lh, pad = 20, 8
    bg_x1 = fw - 230
    bg_y1 = fh - len(lines)*lh - pad*2
    ov = frame.copy()
    cv2.rectangle(ov, (bg_x1, bg_y1), (fw-4, fh-4), (0,0,0), -1)
    cv2.addWeighted(ov, 0.45, frame, 0.55, 0, frame)
    for i, line in enumerate(lines):
        c = (0,255,0) if i == 0 else (180,180,180)
        cv2.putText(frame, line, (bg_x1+pad, bg_y1+pad+lh+i*lh),
                    font, 0.42, c, 1, cv2.LINE_AA)


def query_moondream(frame_bgr: np.ndarray) -> str:
    frame_bgr = _validate_frame(frame_bgr)
    resized = cv2.resize(frame_bgr, (640, 480))
    fd, tmp_path = tempfile.mkstemp(suffix=".jpg")
    try:
        encoded, jpeg = cv2.imencode(".jpg", resized, [cv2.IMWRITE_JPEG_QUALITY, 90])
        if not encoded:
            raise RuntimeError("camera frame encoding failed")
        pending = memoryview(jpeg).cast("B")
        while pending:
            written = os.write(fd, pending)
            if written <= 0:
                raise OSError("camera frame temporary write made no progress")
            pending = pending[written:]
        os.close(fd)
        fd = -1
        response = _ollama_client.generate(
            model=MOONDREAM_MODEL,
            prompt=MOONDREAM_PROMPT,
            images=[tmp_path],
        )
        raw = getattr(response, "response", "")
        if not isinstance(raw, str) or not raw.strip():
            return "no activity"
        return _clean_text(raw, field="camera description", limit=_MAX_DESCRIPTION_CHARS)
    except ValueError:
        raise
    except Exception as exc:  # noqa: BLE001
        console.print(f"{LOG_A} moondream unavailable ({exc.__class__.__name__})")
        raise RuntimeError("moondream perception failed") from None
    finally:
        if fd >= 0:
            os.close(fd)
        Path(tmp_path).unlink(missing_ok=True)


_CLASSIFIER_PROMPT = """Is the person clearly doing an unplanned recreational activity instead of their intended work, study, exercise, or rest?
- scrolling social media / TikTok / Instagram
- taking selfie / posing in mirror / phone camera
- watching TV / television / a show / a movie / streaming / Netflix / video on screen
- playing video game / gaming / console
- lying in bed on phone

Use recent context to distinguish distraction from planned activity. Scrolling notes, watching a lecture or tutorial, exercising with a video, and intentional rest are not procrastination. If the activity or intent is ambiguous, answer no.

{context_section}If a recreational distraction is clearly present, answer yes. Otherwise answer no.

Description: {text}
Answer (yes or no):"""

# Only clear leisure signals without contrary session context bypass the local
# classifier. Context may identify the same activity as planned work or rest.
_UNHEALTHY_KEYWORDS = [
    'social media', 'tiktok', 'instagram',
    'selfie', 'taking a selfie',
    'watching television', 'watching tv', 'watching a show', 'watching a movie',
    'netflix',
    'playing video game', 'playing a game', 'gaming',
]

_CLASSIFIER_REQUIRED_PATTERNS = (
    r"\b(?:not|isn't|isnt|aren't|arent|wasn't|wasnt|weren't|werent|never|without)\b",
    r"\bno longer\b",
    r"\b(?:but|instead|background)\b",
    r"\bsomeone else\b",
    r"\b(?:is|was|turned|switched) off\b",
    r"\b(?:lecture|tutorial|lesson|class|course|workout|exercise|training|study|studying|notes?|resting)\b",
)


def _can_shortcut_unhealthy(text: str) -> bool:
    """Return whether a description is an unambiguous leisure signal."""
    return (
        any(keyword in text for keyword in _UNHEALTHY_KEYWORDS)
        and not any(re.search(pattern, text) for pattern in _CLASSIFIER_REQUIRED_PATTERNS)
    )


def _classifier_verdict(value: object) -> str | None:
    """Parse a bounded leading yes/no answer from the local classifier."""
    if not isinstance(value, str):
        return None
    match = re.match(
        r"^(yes|no)(?=$|\s|[.!?,:;](?:\s|$))",
        value[:_MAX_CLASSIFIER_RESPONSE_CHARS].strip().lower(),
    )
    return match.group(1) if match else None


def classify_behavior(vision_text: str, context: str = "") -> tuple[bool, bool]:
    is_healthy = _qwen_health_check(vision_text, context)
    should_escalate = not is_healthy
    console.print(
        f"{LOG_A} cerebellum → healthy={'yes' if is_healthy else 'no'} "
        f"escalate={'yes' if should_escalate else 'no'}"
    )
    return is_healthy, should_escalate


def _deliver_state_callback(
    callback,
    text: str,
    timestamp: str,
    is_healthy: bool,
    should_escalate: bool,
    *,
    session_generation: int | None = None,
) -> bool:
    """Publish an analysis only while the perception session is still active."""
    if (
        callback is None
        or _stop_event.is_set()
        or (
            session_generation is not None
            and not _session_is_current(session_generation)
        )
    ):
        return False
    callback(text, timestamp, is_healthy, should_escalate)
    return True


def _qwen_health_check(vision_text: str, context: str = "") -> bool:
    vision_text = _clean_text(vision_text, field="vision text", limit=_MAX_DESCRIPTION_CHARS)
    if context:
        context = _clean_text(context, field="classifier context", limit=_MAX_CONTEXT_CHARS)
    text_lower = vision_text.lower()
    if not context and _can_shortcut_unhealthy(text_lower):
        console.print(f"{LOG_A} qwen → keyword match → unhealthy")
        return False
    try:
        context_section = (
            f"Recent context (use this to adjust your judgment):\n{context}\n\n"
            if context else ""
        )
        prompt = _CLASSIFIER_PROMPT.format(context_section=context_section, text=vision_text)
        response = _ollama_client.generate(model=LOCAL_CLASSIFIER_MODEL, prompt=prompt)
        verdict = _classifier_verdict(getattr(response, "response", ""))
        if verdict == "yes":
            console.print(f"{LOG_A} qwen → yes → unhealthy")
            return False
        if verdict == "no":
            console.print(f"{LOG_A} qwen → no → healthy")
            return True
        console.print(f"{LOG_A} qwen → unclear response → healthy (default)")
        return True
    except Exception as exc:  # noqa: BLE001
        console.print(f"{LOG_A} qwen unavailable ({exc.__class__.__name__})")
        return True


def _analyze_snapshot(
    snap: np.ndarray,
    *,
    get_context,
    session_generation: int,
) -> tuple[str, bool, bool, float] | None:
    """Run one staged analysis only while its perception session still owns it."""
    if not _session_should_run(session_generation):
        return None
    started_at = time.monotonic()
    console.print(f"{LOG_A} dispatching moondream")
    text = query_moondream(snap)
    moondream_elapsed = time.monotonic() - started_at
    if not _session_should_run(session_generation):
        return None
    context = get_context() if get_context else ""
    if not _session_should_run(session_generation):
        return None
    is_healthy, should_escalate = classify_behavior(text, context)
    if not _session_should_run(session_generation):
        return None
    return text, is_healthy, should_escalate, moondream_elapsed


def run_perception_loop(state_callback=None, get_context=None):
    _clear_latest_frame()
    _stop_event.set()
    session_generation = _begin_perception_session()
    model_assets = []
    for p, name in [(_POSE_MODEL, "pose_landmarker_lite.task"),
                    (_GESTURE_MODEL, "gesture_recognizer.task")]:
        try:
            model_assets.append(_read_runtime_model_asset(p))
        except (OSError, ValueError) as exc:
            console.print(f"{LOG_A} invalid model: {name} ({exc.__class__.__name__})")
            return
    pose_model_asset, gesture_model_asset = model_assets

    _stop_event.clear()
    console.print(f"{LOG_A} cam={CAMERA_INDEX} interval={CAPTURE_INTERVAL_SEC}s  q/ESC to quit")
    cap = cv2.VideoCapture(CAMERA_INDEX)
    try:
        if not cap.isOpened():
            console.print(f"{LOG_A} cannot open camera")
            return
        return _run_open_camera(
            cap,
            state_callback=state_callback,
            get_context=get_context,
            session_generation=session_generation,
            pose_model_asset=pose_model_asset,
            gesture_model_asset=gesture_model_asset,
        )
    finally:
        cap.release()
        if _session_is_current(session_generation):
            _stop_event.set()
            _clear_latest_frame()
            cv2.destroyAllWindows()


def _run_open_camera(
    cap,
    state_callback=None,
    get_context=None,
    *,
    session_generation: int,
    pose_model_asset: bytes,
    gesture_model_asset: bytes,
):
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    last_t      = [0.0]
    behavior    = ["waiting for scan..."]
    lock        = threading.Lock()
    busy        = [False]
    frame_count = [0]
    fps_t       = [time.monotonic()]
    fps_val     = [0.0]

    def _analyze(snap: np.ndarray):
        try:
            result = _analyze_snapshot(
                snap,
                get_context=get_context,
                session_generation=session_generation,
            )
            if result is None or not _session_should_run(session_generation):
                return
            text, is_healthy, should_escalate, moondream_elapsed = result
            ts = datetime.now().strftime("%H:%M:%S")
            with lock:
                behavior[0] = text
            console.print(f"{LOG_A} [{ts}] moondream={moondream_elapsed:.1f}s -> description ready")
            _deliver_state_callback(
                state_callback,
                text,
                ts,
                is_healthy,
                should_escalate,
                session_generation=session_generation,
            )
        except Exception as exc:  # noqa: BLE001
            console.print(f"{LOG_A} analyze failed ({exc.__class__.__name__})")
        finally:
            with lock:
                busy[0] = False

    pose_opts = PoseLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_buffer=pose_model_asset),
        running_mode=RunningMode.VIDEO,
        num_poses=1,
        min_pose_detection_confidence=MEDIAPIPE_CONFIDENCE,
        min_pose_presence_confidence=MEDIAPIPE_CONFIDENCE,
        min_tracking_confidence=MEDIAPIPE_CONFIDENCE,
    )
    gest_opts = GestureRecognizerOptions(
        base_options=mp_python.BaseOptions(model_asset_buffer=gesture_model_asset),
        running_mode=RunningMode.VIDEO,
        num_hands=2,
        min_hand_detection_confidence=MEDIAPIPE_CONFIDENCE,
        min_hand_presence_confidence=MEDIAPIPE_CONFIDENCE,
        min_tracking_confidence=MEDIAPIPE_CONFIDENCE,
    )

    with PoseLandmarker.create_from_options(pose_opts) as pose_det, \
         GestureRecognizer.create_from_options(gest_opts) as gest_det:
        console.print(f"{LOG_A} mediapipe ready  (pose + gesture)")
        started_at = time.monotonic()
        video_timestamp_ms = -1
        _gest_ok = True

        while _session_should_run(session_generation):
            ret, frame = cap.read()
            if not ret:
                console.print(f"{LOG_A} camera read failed")
                break
            raw_frame = frame.copy()
            _store_latest_frame(raw_frame)
            fh, fw    = frame.shape[:2]
            now       = time.monotonic()
            video_timestamp_ms = _next_video_timestamp_ms(
                started_at, video_timestamp_ms, now=now
            )
            ts_ms     = video_timestamp_ms
            frame_count[0] += 1
            dt = now - fps_t[0]
            if dt >= 1.0:
                fps_val[0] = frame_count[0] / dt
                frame_count[0] = 0
                fps_t[0] = now

            mp_img = mp.Image(image_format=mp.ImageFormat.SRGB,
                              data=np.ascontiguousarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
            pose_res = pose_det.detect_for_video(mp_img, ts_ms)
            person_detected = False
            for pose_lms in pose_res.pose_landmarks:
                bbox = _get_person_bbox(pose_lms, fh, fw)
                if not bbox:
                    continue
                x1, y1, x2, y2 = bbox
                conf = _pose_confidence(pose_lms)
                person_detected = True
                cv2.rectangle(frame, (x1, y1), (x2, y2), GREEN_BOX_COLOR, GREEN_BOX_THICKNESS)
                header = f"PERSON  {conf*100:.0f}%"
                cv2.putText(frame, header, (x1, max(14, y1 - 6)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.48,
                            GREEN_BOX_COLOR, 1, cv2.LINE_AA)
                with lock:
                    beh = behavior[0]
                avail = max(100, fw - min(x2+10, fw-10) - 8)
                _draw_label(frame, beh, min(x2+10, fw-10), y1+22, max_width=avail)

            if _gest_ok:
                try:
                    gest_res = gest_det.recognize_for_video(mp_img, ts_ms)
                except RuntimeError as exc:
                    console.print(f"{LOG_A} gesture unavailable ({exc.__class__.__name__})")
                    _gest_ok = False
                    gest_res = None
            else:
                gest_res = None

            for hi, hand_lms in enumerate(gest_res.hand_landmarks if gest_res else []):
                gesture_name = "None"
                if hi < len(gest_res.gestures) and gest_res.gestures[hi]:
                    gesture_name = gest_res.gestures[hi][0].category_name
                handedness = "Right"
                if hi < len(gest_res.handedness) and gest_res.handedness[hi]:
                    handedness = gest_res.handedness[hi][0].category_name
                _draw_hand(frame, hand_lms, gesture_name, handedness)

            if now - last_t[0] >= CAPTURE_INTERVAL_SEC and not busy[0]:
                with lock:
                    busy[0] = True
                last_t[0] = now
                threading.Thread(target=_analyze, args=(raw_frame,), daemon=True).start()

            _draw_hud(frame, now, last_t[0], person_detected, busy[0], fps_val[0])
            cv2.imshow("Cyber-Superego", frame)
            if cv2.waitKey(1) & 0xFF in (ord("q"), ord("Q"), 27):
                console.print(f"{LOG_A} quit")
                _stop_event.set()
                break

if __name__ == "__main__":
    run_perception_loop()
