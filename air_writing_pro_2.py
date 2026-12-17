"""
AIR WRITING PRO 3.0
Dibujo en el aire con detección 3D de dedos, filtro One Euro y deshacer/rehacer reales.

Instalación recomendada (Python 3.12):
    conda create -n airwriting python=3.12 -y
    conda activate airwriting
    python -m pip install mediapipe==0.10.21 opencv-contrib-python==4.11.0.86 numpy anthropic

Ejecución:
    python air_writing_pro_3.py                 (cámara 0, 1280x720)
    python air_writing_pro_3.py --camera 1      (otra cámara)

Gestos:
    ÍNDICE solo      -> dibujar
    PUÑO             -> levantar el lápiz
    PALMA ABIERTA    -> pausa
    SIGNO V          -> grosor (separa/junta índice y corazón)
    Mantén el índice sobre la paleta superior para elegir color o goma.

Teclas:
    C borrar todo | S guardar | Z deshacer | Y rehacer | +/- grosor
    F fondo cámara/negro | R analizar con IA | ESC o Q salir

El modelo hand_landmarker.task se descarga solo la primera vez.
La IA es opcional: define ANTHROPIC_API_KEY (y, si quieres, ANTHROPIC_MODEL).
"""

from __future__ import annotations

import argparse
import base64
import datetime
import math
import os
import platform
import textwrap
import threading
import time
import unicodedata
import urllib.request
from enum import Enum
from pathlib import Path
from typing import Optional, Sequence

import cv2
import numpy as np

try:
    import mediapipe as mp
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision as mp_vision
except ImportError as exc:  # pragma: no cover
    raise SystemExit(
        "Falta mediapipe. Instala con: python -m pip install mediapipe==0.10.21"
    ) from exc

try:
    import anthropic
except ImportError:
    anthropic = None


# ----------------------------- CONFIGURACIÓN -----------------------------

APP_NAME = "AIR WRITING PRO 3.0"
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "hand_landmarker.task"
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/1/hand_landmarker.task"
)
MODEL_MIN_BYTES = 1_000_000
SAVE_DIR = BASE_DIR / "capturas"

CAMERA_INDEX = 0
CAMERA_WIDTH = 1280
CAMERA_HEIGHT = 720
CAMERA_FOURCC = "MJPG"          # "" para no forzar formato
DETECTION_WIDTH = 960           # ancho al que se reduce la imagen para inferir
MAX_READ_FAILURES = 150         # lecturas fallidas seguidas antes de abortar

MAX_HANDS = 1
MIN_DETECTION_CONFIDENCE = 0.55
MIN_PRESENCE_CONFIDENCE = 0.55
MIN_TRACKING_CONFIDENCE = 0.55

# (nombre, color BGR). La última entrada es siempre la goma.
PALETTE = [
    ("VERDE", (20, 255, 57)),
    ("ROJO", (10, 10, 255)),
    ("AZUL", (255, 110, 0)),
    ("CYAN", (255, 255, 0)),
    ("LIMA", (0, 255, 189)),
    ("ROSA", (180, 0, 255)),
    ("NARANJA", (0, 165, 255)),
    ("BORRAR", (0, 0, 0)),
]
ERASER_INDEX = len(PALETTE) - 1
PALETTE_H = 72
DWELL_TIME = 0.65               # segundos sobre una casilla para seleccionarla

BRUSH_MIN = 2                   # diámetros en píxeles
BRUSH_MAX = 60
BRUSH_DEFAULT = 10
BRUSH_STEP = 2
BRUSH_SMOOTHING = 0.35
SPREAD_RANGE = (0.15, 0.85)     # separación índice-corazón / tamaño de palma
ERASER_MIN, ERASER_MAX = 28, 120

MIN_STEP_PX = 1.0               # no dibujar segmentos más cortos que esto
JUMP_LIMIT_FRAC = 0.30          # salto máx. entre fotogramas (fracción del ancho)
MAX_UNDO = 20

AI_DEFAULT_MODEL = "claude-sonnet-5-5"
AI_RESULT_TTL = 30.0            # segundos que se muestra la respuesta
AI_MAX_SIDE = 1568
AI_PROMPT = (
    "Transcribe el texto manuscrito visible en esta imagen (trazos negros sobre "
    "fondo blanco). Si no hay texto, describe brevemente el dibujo. "
    "Responde en español y de forma concisa."
)

FONT = cv2.FONT_HERSHEY_SIMPLEX


# ----------------------------- SUAVIZADO -----------------------------

class OneEuroFilter:
    """Filtro One Euro: estable en reposo y reactivo cuando el movimiento acelera."""

    def __init__(self, min_cutoff: float = 1.25, beta: float = 0.025,
                 derivative_cutoff: float = 1.0):
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.derivative_cutoff = derivative_cutoff
        self.reset()

    def reset(self) -> None:
        self.x_prev: Optional[float] = None
        self.dx_prev = 0.0
        self.t_prev = 0.0

    @staticmethod
    def _alpha(cutoff: float, dt: float) -> float:
        tau = 1.0 / (2.0 * math.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)

    def __call__(self, value: float, timestamp: float) -> float:
        if self.x_prev is None:
            self.x_prev, self.t_prev = value, timestamp
            return value

        dt = max(timestamp - self.t_prev, 1e-4)
        derivative = (value - self.x_prev) / dt
        a_d = self._alpha(self.derivative_cutoff, dt)
        dx_hat = a_d * derivative + (1.0 - a_d) * self.dx_prev
        cutoff = self.min_cutoff + self.beta * abs(dx_hat)
        a = self._alpha(cutoff, dt)
        filtered = a * value + (1.0 - a) * self.x_prev

        self.x_prev, self.dx_prev, self.t_prev = filtered, dx_hat, timestamp
        return filtered


class PointSmoother:
    def __init__(self):
        self.fx = OneEuroFilter()
        self.fy = OneEuroFilter()

    def reset(self) -> None:
        self.fx.reset()
        self.fy.reset()

    def update(self, x: float, y: float, timestamp: float) -> tuple[float, float]:
        return self.fx(float(x), timestamp), self.fy(float(y), timestamp)


# ----------------------------- GESTOS -----------------------------

class Pose(Enum):
    NONE = "SIN MANO"
    DRAW = "DIBUJANDO"
    SIZE = "GROSOR"
    FIST = "LAPIZ ARRIBA"
    PALM = "PAUSA"
    OTHER = "LAPIZ ARRIBA"


def landmarks_to_array(landmarks, width: int, height: int) -> np.ndarray:
    """(21, 3) en píxeles. z usa la escala del ancho, como MediaPipe."""
    pts = np.empty((len(landmarks), 3), dtype=np.float32)
    for i, lm in enumerate(landmarks):
        pts[i] = (lm.x * width, lm.y * height, lm.z * width)
    return pts


def _angle(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    """Ángulo 3D en b, en grados."""
    v1, v2 = a - b, c - b
    denom = float(np.linalg.norm(v1) * np.linalg.norm(v2))
    if denom < 1e-6:
        return 0.0
    cosine = float(np.dot(v1, v2)) / denom
    return math.degrees(math.acos(max(-1.0, min(1.0, cosine))))


def _dist(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.linalg.norm(a - b))


def finger_is_extended(pts: np.ndarray, mcp: int, pip: int, dip: int, tip: int,
                       min_angle: float = 143.0, min_ratio: float = 1.35) -> bool:
    """Ángulo de la articulación + longitud 3D + punta más lejos de la muñeca que el PIP."""
    angle = _angle(pts[mcp], pts[pip], pts[dip])
    ratio = _dist(pts[tip], pts[mcp]) / max(_dist(pts[pip], pts[mcp]), 1e-6)
    away = _dist(pts[tip], pts[0]) > _dist(pts[pip], pts[0])
    return angle >= min_angle and ratio >= min_ratio and away


def classify_fingers(pts: np.ndarray) -> tuple[bool, bool, bool, bool, bool]:
    """Extendido (pulgar, índice, corazón, anular, meñique)."""
    thumb_angle = _angle(pts[2], pts[3], pts[4])
    thumb_ratio = _dist(pts[4], pts[2]) / max(_dist(pts[3], pts[2]), 1e-6)
    thumb = thumb_angle >= 140.0 and thumb_ratio >= 1.20
    return (
        thumb,
        finger_is_extended(pts, 5, 6, 7, 8),
        finger_is_extended(pts, 9, 10, 11, 12),
        finger_is_extended(pts, 13, 14, 15, 16),
        finger_is_extended(pts, 17, 18, 19, 20),
    )


def classify_pose(fingers: Sequence[bool]) -> Pose:
    _, index, middle, ring, pinky = fingers
    if index and middle and ring and pinky:
        return Pose.PALM
    if index and middle and not ring and not pinky:
        return Pose.SIZE
    if index and not (middle or ring or pinky):
        return Pose.DRAW
    if not (index or middle or ring or pinky):
        return Pose.FIST
    return Pose.OTHER


def finger_spread(pts: np.ndarray) -> float:
    """Separación índice-corazón normalizada por el tamaño de la palma."""
    palm = max(_dist(pts[0], pts[9]), 1.0)
    return _dist(pts[8], pts[12]) / palm


class FingerDebouncer:
    """Un dedo solo cambia de estado tras `confirm` fotogramas seguidos distintos."""

    def __init__(self, confirm: int = 2):
        self.confirm = confirm
        self.reset()

    def reset(self) -> None:
        self.state: Optional[list[bool]] = None
        self.pending = [0] * 5

    def update(self, raw: Sequence[bool]) -> tuple[bool, ...]:
        if self.state is None:
            self.state = list(raw)
            return tuple(self.state)
        for i, value in enumerate(raw):
            if value == self.state[i]:
                self.pending[i] = 0
            else:
                self.pending[i] += 1
                if self.pending[i] >= self.confirm:
                    self.state[i] = value
                    self.pending[i] = 0
        return tuple(self.state)


# ----------------------------- LIENZO -----------------------------

class DrawingCanvas:
    """
    Lienzo BGRA con alfa PREMULTIPLICADO: los bordes antialias que dibuja OpenCV
    (que mezcla los 4 canales hacia 0) son exactamente alfa premultiplicado.
    """

    def __init__(self, width: int, height: int, max_history: int = MAX_UNDO):
        self.width, self.height = width, height
        self.pixels = np.zeros((height, width, 4), dtype=np.uint8)
        self.max_history = max_history
        self._undo: list[np.ndarray] = []
        self._redo: list[np.ndarray] = []

    @property
    def size(self) -> tuple[int, int]:
        return self.width, self.height

    def is_empty(self) -> bool:
        return not self.pixels[:, :, 3].any()

    # --- historial ---
    def begin_stroke(self) -> None:
        self._undo.append(self.pixels.copy())
        del self._undo[:-self.max_history]
        self._redo.clear()

    def undo(self) -> bool:
        if not self._undo:
            return False
        self._redo.append(self.pixels.copy())
        self.pixels = self._undo.pop()
        return True

    def redo(self) -> bool:
        if not self._redo:
            return False
        self._undo.append(self.pixels.copy())
        self.pixels = self._redo.pop()
        return True

    def clear(self) -> bool:
        if self.is_empty():
            return False
        self.begin_stroke()
        self.pixels[:] = 0
        return True

    # --- pintura ---
    @staticmethod
    def _value(color, erase: bool) -> tuple[int, int, int, int]:
        return (0, 0, 0, 0) if erase else (int(color[0]), int(color[1]), int(color[2]), 255)

    def stamp(self, point, diameter: float, color, erase: bool = False) -> None:
        radius = max(1, int(round(diameter / 2)))
        cv2.circle(self.pixels, point, radius, self._value(color, erase), -1, cv2.LINE_AA)

    def segment(self, p0, p1, diameter: float, color, erase: bool = False) -> None:
        thickness = max(1, int(round(diameter)))
        cv2.line(self.pixels, p0, p1, self._value(color, erase), thickness, cv2.LINE_AA)
        self.stamp(p1, diameter, color, erase)  # extremo redondo, sin huecos en curvas


def composite(base_bgr: np.ndarray, canvas_bgra: np.ndarray) -> np.ndarray:
    """Superpone el lienzo premultiplicado sobre `base_bgr` (no lo modifica)."""
    inverse_alpha = cv2.cvtColor(255 - canvas_bgra[:, :, 3], cv2.COLOR_GRAY2BGR)
    faded = cv2.multiply(base_bgr, inverse_alpha, scale=1.0 / 255.0)
    return cv2.add(faded, canvas_bgra[:, :, :3])


def unpremultiply(canvas_bgra: np.ndarray) -> np.ndarray:
    """BGRA premultiplicado -> BGRA recto, para guardar PNG con transparencia correcta."""
    data = canvas_bgra.astype(np.float32)
    alpha = data[:, :, 3:4]
    color = np.where(alpha > 0, data[:, :, :3] * 255.0 / np.maximum(alpha, 1.0), 0.0)
    return np.concatenate([np.clip(color + 0.5, 0, 255), alpha], axis=2).astype(np.uint8)


def write_png(path: Path, image: np.ndarray) -> None:
    """imencode + write_bytes: cv2.imwrite falla con rutas con acentos en Windows."""
    ok, encoded = cv2.imencode(".png", image)
    if not ok:
        raise RuntimeError("No se pudo codificar el PNG.")
    path.write_bytes(encoded.tobytes())


def prepare_ai_image(canvas_bgra: np.ndarray) -> Optional[bytes]:
    """Recorta al dibujo y lo pasa a tinta negra sobre blanco (óptimo para OCR)."""
    alpha = canvas_bgra[:, :, 3]
    ys, xs = np.nonzero(alpha > 16)
    if ys.size == 0:
        return None
    pad = 32
    h, w = alpha.shape
    y0, y1 = max(int(ys.min()) - pad, 0), min(int(ys.max()) + pad + 1, h)
    x0, x1 = max(int(xs.min()) - pad, 0), min(int(xs.max()) + pad + 1, w)
    ink = 255 - alpha[y0:y1, x0:x1]
    longest = max(ink.shape)
    if longest > AI_MAX_SIDE:
        factor = AI_MAX_SIDE / longest
        ink = cv2.resize(ink, None, fx=factor, fy=factor, interpolation=cv2.INTER_AREA)
    ok, encoded = cv2.imencode(".png", ink)
    return encoded.tobytes() if ok else None


# ----------------------------- INTERFAZ -----------------------------

def to_ascii(text: str) -> str:
    """Las fuentes de OpenCV no tienen acentos/ñ: se normalizan para mostrarlos."""
    normalized = unicodedata.normalize("NFKD", text)
    return normalized.encode("ascii", "ignore").decode("ascii")


def put_text(img, text, org, scale=0.5, color=(255, 255, 255), thickness=1):
    """Texto con sombra del MISMO grosor (un contorno más grueso desalinea el espaciado)."""
    shadow = (org[0] + 1, org[1] + 1)
    cv2.putText(img, text, shadow, FONT, scale, (0, 0, 0), thickness, cv2.LINE_AA)
    cv2.putText(img, text, org, FONT, scale, color, thickness, cv2.LINE_AA)


def darken(img, y0: int, y1: int, factor: float = 0.4) -> None:
    y0, y1 = max(y0, 0), min(y1, img.shape[0])
    if y1 > y0:
        img[y0:y1] = (img[y0:y1] * factor).astype(np.uint8)


def draw_palette(frame, selected: int, hover: Optional[int], progress: float) -> None:
    h, w = frame.shape[:2]
    bar_h = min(PALETTE_H, h)
    roi = frame[:bar_h]
    overlay = roi.copy()
    cell_w = w / len(PALETTE)

    for i, (name, bgr) in enumerate(PALETTE):
        x1, x2 = int(i * cell_w), int((i + 1) * cell_w)
        cv2.rectangle(overlay, (x1, 0), (x2, bar_h), bgr, -1)
        cv2.rectangle(overlay, (x1, 0), (x2 - 1, bar_h - 1), (90, 90, 90), 1)
        if i == selected:
            cv2.rectangle(overlay, (x1 + 2, 2), (x2 - 2, bar_h - 2), (255, 255, 255), 3)
        if i == hover and progress > 0:
            cv2.rectangle(overlay, (x1, bar_h - 6),
                          (x1 + int((x2 - x1) * progress), bar_h), (255, 255, 255), -1)
        luminance = 0.299 * bgr[2] + 0.587 * bgr[1] + 0.114 * bgr[0]
        text_color = (0, 0, 0) if luminance > 140 else (255, 255, 255)
        cv2.putText(overlay, name, (x1 + 6, 28), FONT, 0.43, text_color, 1, cv2.LINE_AA)

    frame[:bar_h] = cv2.addWeighted(overlay, 0.92, roi, 0.08, 0)


def draw_hud(frame, brush: int, fps: float, pose: Pose, fingers, ai_text: str,
             ai_busy: bool, toast: str) -> None:
    h, w = frame.shape[:2]
    lines = [
        f"Grosor: {brush}px | FPS: {fps:.0f} | {pose.value}",
        "INDICE=dibujar | PUNO=levantar | PALMA=pausa | V=grosor (separa los dedos)",
        "C=borrar  S=guardar  Z/Y=deshacer/rehacer  +/-=grosor  F=fondo  R=IA  ESC=salir",
    ]
    base_y = h - 16 - 21 * (len(lines) - 1)
    darken(frame, base_y - 22, h, 0.45)
    for i, line in enumerate(lines):
        put_text(frame, line, (12, base_y + i * 21), 0.48, (225, 225, 225))

    names = ("P", "I", "M", "A", "Q")
    flags = " ".join(f"{n}:{int(bool(s))}" for n, s in zip(names, fingers))
    put_text(frame, "DEDOS " + flags, (12, PALETTE_H + 26), 0.55, (0, 255, 220), 2)

    if ai_text:
        max_chars = max(20, (w - 24) // 9)
        wrapped = textwrap.wrap(to_ascii(ai_text), max_chars)[:6] or [""]
        top = base_y - 30 - 21 * (len(wrapped) - 1)
        darken(frame, top - 22, base_y - 22, 0.45)
        for i, line in enumerate(wrapped):
            put_text(frame, line, (12, top + i * 21), 0.5,
                     (0, 200, 255) if not ai_busy else (180, 180, 180))

    if toast:
        text = to_ascii(toast)
        size = cv2.getTextSize(text, FONT, 0.7, 2)[0]
        x = max((w - size[0]) // 2, 8)
        put_text(frame, text, (x, PALETTE_H + 70), 0.7, (255, 255, 255), 2)


# ----------------------------- IA OPCIONAL -----------------------------

class AIWorker:
    def __init__(self):
        api_key = os.environ.get("ANTHROPIC_API_KEY", "").strip()
        self.model = os.environ.get("ANTHROPIC_MODEL", AI_DEFAULT_MODEL)
        self.client = None
        if anthropic is not None and api_key:
            self.client = anthropic.Anthropic(api_key=api_key, timeout=45.0, max_retries=1)
        self._lock = threading.Lock()
        self._text = ""
        self._busy = False
        self._stamp = 0.0

    def start(self, canvas_bgra: np.ndarray) -> Optional[str]:
        """Lanza el análisis. Devuelve un mensaje si no se pudo iniciar."""
        if self.client is None:
            return "IA no configurada: instala anthropic y define ANTHROPIC_API_KEY"
        snapshot = canvas_bgra.copy()
        png = prepare_ai_image(snapshot)
        if png is None:
            return "El lienzo esta vacio"
        with self._lock:
            if self._busy:
                return "Ya hay un analisis en curso"
            self._busy = True
            self._text = "Analizando dibujo..."
            self._stamp = time.monotonic()
        threading.Thread(target=self._run, args=(png,), daemon=True).start()
        return None

    def _run(self, png: bytes) -> None:
        try:
            response = self.client.messages.create(
                model=self.model,
                max_tokens=400,
                messages=[{
                    "role": "user",
                    "content": [
                        {"type": "image", "source": {
                            "type": "base64", "media_type": "image/png",
                            "data": base64.b64encode(png).decode("ascii")}},
                        {"type": "text", "text": AI_PROMPT},
                    ],
                }],
            )
            text = "".join(
                block.text for block in response.content
                if getattr(block, "type", "") == "text"
            ).strip() or "(sin respuesta)"
            print(f"\n[IA] {text}\n")
        except Exception as exc:  # noqa: BLE001 - se muestra en pantalla
            text = f"Error IA: {exc}"
            print(f"\n[IA] {text}\n")
        with self._lock:
            self._text, self._busy, self._stamp = text, False, time.monotonic()

    def status(self) -> tuple[str, bool]:
        with self._lock:
            if self._busy:
                return self._text, True
            if self._text and time.monotonic() - self._stamp > AI_RESULT_TTL:
                self._text = ""
            return self._text, False


# ----------------------------- MODELO Y CÁMARA -----------------------------

def ensure_model() -> bytes:
    """Devuelve los bytes del modelo, descargándolo de forma atómica si falta."""
    if not (MODEL_PATH.exists() and MODEL_PATH.stat().st_size > MODEL_MIN_BYTES):
        print("Descargando modelo oficial de MediaPipe...")
        part = MODEL_PATH.with_suffix(".part")
        try:
            with urllib.request.urlopen(MODEL_URL, timeout=30) as response, \
                    open(part, "wb") as out:
                while chunk := response.read(1 << 16):
                    out.write(chunk)
            if part.stat().st_size <= MODEL_MIN_BYTES:
                raise RuntimeError("archivo descargado incompleto")
            os.replace(part, MODEL_PATH)
        except Exception as exc:
            part.unlink(missing_ok=True)
            raise RuntimeError(
                "No se pudo descargar hand_landmarker.task. "
                f"Descárgalo manualmente desde:\n{MODEL_URL}\n"
                f"Guárdalo junto a este script. Detalle: {exc}"
            ) from exc
    # Se carga como bytes: MediaPipe no siempre abre rutas con caracteres no ASCII.
    return MODEL_PATH.read_bytes()


def create_landmarker(model_bytes: bytes):
    options = mp_vision.HandLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_buffer=model_bytes),
        running_mode=mp_vision.RunningMode.VIDEO,
        num_hands=MAX_HANDS,
        min_hand_detection_confidence=MIN_DETECTION_CONFIDENCE,
        min_hand_presence_confidence=MIN_PRESENCE_CONFIDENCE,
        min_tracking_confidence=MIN_TRACKING_CONFIDENCE,
    )
    return mp_vision.HandLandmarker.create_from_options(options)


def open_camera(index: int, width: int, height: int) -> cv2.VideoCapture:
    backends = [cv2.CAP_ANY]
    if platform.system() == "Windows":
        backends.insert(0, cv2.CAP_DSHOW)
    for backend in backends:
        cap = cv2.VideoCapture(index, backend)
        if not cap.isOpened():
            cap.release()
            continue
        if CAMERA_FOURCC:
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*CAMERA_FOURCC))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        for _ in range(30):  # algunas cámaras tardan en entregar el primer frame
            ok, frame = cap.read()
            if ok and frame is not None:
                return cap
            time.sleep(0.05)
        cap.release()
    raise RuntimeError(
        f"No se pudo abrir la cámara {index}. Cierra otras apps que la usen "
        "o prueba con --camera 1."
    )


# ----------------------------- APLICACIÓN -----------------------------

class AirWritingApp:
    def __init__(self, cap, landmarker, ai: AIWorker):
        self.cap = cap
        self.landmarker = landmarker
        self.ai = ai

        self.canvas: Optional[DrawingCanvas] = None
        self.smoother = PointSmoother()
        self.debouncer = FingerDebouncer(confirm=2)
        self.fingers: tuple[bool, ...] = (False,) * 5
        self.pose = Pose.NONE       # gesto estable (con antirruido)
        self.raw_pose = Pose.NONE   # gesto del fotograma actual, sin filtrar

        self.selected = 0
        self.hover: Optional[int] = None
        self.dwell_started = 0.0
        self.progress = 0.0

        self.brush = float(BRUSH_DEFAULT)
        self.black_background = False
        self.previous: Optional[tuple[int, int]] = None

        self.fps = 0.0
        self._last_frame_time = time.perf_counter()
        self._last_ts_ms = 0
        self._clean_frame: Optional[np.ndarray] = None
        self._toast_text = ""
        self._toast_until = 0.0
        self._shown_frames = 0

    # --- utilidades ---
    def toast(self, text: str, seconds: float = 1.8) -> None:
        self._toast_text = text
        self._toast_until = time.monotonic() + seconds

    @property
    def brush_px(self) -> int:
        return int(round(min(max(self.brush, BRUSH_MIN), BRUSH_MAX)))

    @property
    def eraser_px(self) -> int:
        return int(min(max(self.brush_px * 2, ERASER_MIN), ERASER_MAX))

    def _scene(self, frame: np.ndarray) -> np.ndarray:
        base = np.zeros_like(frame) if self.black_background else frame
        return composite(base, self.canvas.pixels)

    # --- visión ---
    def _detect(self, frame: np.ndarray, width: int, height: int) -> Optional[np.ndarray]:
        if width > DETECTION_WIDTH:
            small = cv2.resize(frame, (DETECTION_WIDTH, round(height * DETECTION_WIDTH / width)),
                               interpolation=cv2.INTER_AREA)
        else:
            small = frame
        rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        # El modo VIDEO exige marcas de tiempo estrictamente crecientes.
        self._last_ts_ms = max(int(time.monotonic() * 1000), self._last_ts_ms + 1)
        result = self.landmarker.detect_for_video(mp_image, self._last_ts_ms)
        if not result.hand_landmarks:
            return None
        return landmarks_to_array(result.hand_landmarks[0], width, height)

    # --- lógica por fotograma ---
    def process(self, raw_frame: np.ndarray) -> np.ndarray:
        frame = cv2.flip(raw_frame, 1)
        height, width = frame.shape[:2]
        if self.canvas is None or self.canvas.size != (width, height):
            self.canvas = DrawingCanvas(width, height)
            self.previous = None
        now = time.perf_counter()

        pts = self._detect(frame, width, height)
        tip: Optional[tuple[int, int]] = None

        if pts is not None:
            fx, fy = self.smoother.update(pts[8, 0], pts[8, 1], now)
            tip = (int(min(max(round(fx), 0), width - 1)),
                   int(min(max(round(fy), 0), height - 1)))
            raw_fingers = classify_fingers(pts)
            self.fingers = self.debouncer.update(raw_fingers)
            self.pose = classify_pose(self.fingers)
            self.raw_pose = classify_pose(raw_fingers)
            # Entrar en un gesto exige confirmación; salir es inmediato (ambas deben coincidir).
            if self.pose is Pose.SIZE and self.raw_pose is Pose.SIZE:
                lo, hi = SPREAD_RANGE
                target = float(np.interp(finger_spread(pts), [lo, hi], [BRUSH_MIN, BRUSH_MAX]))
                self.brush += (target - self.brush) * BRUSH_SMOOTHING
        else:
            self.smoother.reset()
            self.debouncer.reset()
            self.fingers = (False,) * 5
            self.pose = self.raw_pose = Pose.NONE

        self._update_palette(tip, width, now)
        self._update_drawing(tip, width)

        self._clean_frame = frame
        output = self._scene(frame)
        self._draw_overlays(output, pts, tip)
        draw_palette(output, self.selected, self.hover, self.progress)

        instant = 1.0 / max(now - self._last_frame_time, 1e-6)
        self.fps = instant if self.fps == 0 else self.fps * 0.88 + instant * 0.12
        self._last_frame_time = now

        ai_text, ai_busy = self.ai.status()
        toast = self._toast_text if time.monotonic() < self._toast_until else ""
        draw_hud(output, self.brush_px, self.fps, self.pose, self.fingers,
                 ai_text, ai_busy, toast)
        return output

    def _update_palette(self, tip, width: int, now: float) -> None:
        if tip is None or tip[1] >= PALETTE_H:
            self.hover, self.progress = None, 0.0
            return
        cell = min(int(tip[0] / (width / len(PALETTE))), len(PALETTE) - 1)
        if cell != self.hover:
            self.hover, self.dwell_started = cell, now
        if cell == self.selected:
            self.progress = 0.0
            return
        self.progress = min((now - self.dwell_started) / DWELL_TIME, 1.0)
        if self.progress >= 1.0:
            self.selected, self.progress = cell, 0.0
            self.toast(PALETTE[cell][0])

    def _update_drawing(self, tip, width: int) -> None:
        drawing = (self.pose is Pose.DRAW and self.raw_pose is Pose.DRAW
                   and tip is not None and tip[1] >= PALETTE_H)
        if not drawing:
            self.previous = None
            return

        erase = self.selected == ERASER_INDEX
        diameter = self.eraser_px if erase else self.brush_px
        color = PALETTE[self.selected][1]
        jump_limit = JUMP_LIMIT_FRAC * width

        if self.previous is None:
            self.canvas.begin_stroke()
            self.canvas.stamp(tip, diameter, color, erase)
            self.previous = tip
            return

        distance = math.hypot(tip[0] - self.previous[0], tip[1] - self.previous[1])
        if distance > jump_limit:          # salto de tracking: nuevo trazo, sin línea falsa
            self.canvas.begin_stroke()
            self.canvas.stamp(tip, diameter, color, erase)
            self.previous = tip
        elif distance >= MIN_STEP_PX:
            self.canvas.segment(self.previous, tip, diameter, color, erase)
            self.previous = tip

    def _draw_overlays(self, output, pts, tip) -> None:
        if pts is None or tip is None:
            return
        for i in (4, 8, 12, 16, 20):
            cv2.circle(output, (int(pts[i, 0]), int(pts[i, 1])), 3, (255, 255, 255), -1, cv2.LINE_AA)
        if tip[1] < PALETTE_H:
            return

        erase = self.selected == ERASER_INDEX
        color = (255, 255, 255) if erase else PALETTE[self.selected][1]
        if self.pose is Pose.SIZE:
            p8 = (int(pts[8, 0]), int(pts[8, 1]))
            p12 = (int(pts[12, 0]), int(pts[12, 1]))
            mid = ((p8[0] + p12[0]) // 2, (p8[1] + p12[1]) // 2)
            cv2.line(output, p8, p12, (255, 255, 255), 1, cv2.LINE_AA)
            cv2.circle(output, mid, max(1, self.brush_px // 2), color, 2, cv2.LINE_AA)
        else:
            diameter = self.eraser_px if erase else self.brush_px
            cv2.circle(output, tip, max(2, diameter // 2) + 3, color, 2, cv2.LINE_AA)
            cv2.circle(output, tip, 2, (255, 255, 255), -1, cv2.LINE_AA)

    # --- teclado ---
    def handle_key(self, key: int) -> bool:
        """Devuelve False para salir."""
        if key == -1:
            return True
        key &= 0xFF
        if key == 27:
            return False
        char = chr(key).lower()
        if char == "q":
            return False
        if char == "f":
            self.black_background = not self.black_background
            self.toast("Fondo negro" if self.black_background else "Fondo camara")
        elif char == "c":
            self.previous = None
            self.toast("Lienzo borrado (Z para recuperar)" if self.canvas.clear()
                       else "El lienzo ya esta vacio")
        elif char == "z":
            self.previous = None
            self.toast("Deshacer" if self.canvas.undo() else "Nada que deshacer")
        elif char == "y":
            self.previous = None
            self.toast("Rehacer" if self.canvas.redo() else "Nada que rehacer")
        elif char == "s":
            self._save()
        elif char == "r":
            message = self.ai.start(self.canvas.pixels)
            self.toast(message or "Analizando con IA...", 2.5)
        elif char in "+=]":
            self.brush = min(self.brush + BRUSH_STEP, BRUSH_MAX)
        elif char in "-_[":
            self.brush = max(self.brush - BRUSH_STEP, BRUSH_MIN)
        return True

    def _save(self) -> None:
        if self.canvas.is_empty():
            self.toast("Nada que guardar: el lienzo esta vacio")
            return
        stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        try:
            SAVE_DIR.mkdir(parents=True, exist_ok=True)
            transparent = SAVE_DIR / f"airwriting_{stamp}_transparente.png"
            write_png(transparent, unpremultiply(self.canvas.pixels))
            if self._clean_frame is not None:
                write_png(SAVE_DIR / f"airwriting_{stamp}_vista.png",
                          self._scene(self._clean_frame))
            print(f"Dibujo guardado: {transparent}")
            self.toast("Guardado en /capturas")
        except Exception as exc:  # noqa: BLE001
            print(f"Error al guardar: {exc}")
            self.toast("Error al guardar (mira la consola)", 3.0)

    # --- bucle principal ---
    def run(self) -> None:
        cv2.namedWindow(APP_NAME, cv2.WINDOW_NORMAL)
        failures = 0
        print(f"{APP_NAME} iniciado. Pulsa ESC para salir.")
        while True:
            ok, frame = self.cap.read()
            if not ok or frame is None:
                failures += 1
                if failures > MAX_READ_FAILURES:
                    raise RuntimeError("Se perdió la conexión con la cámara.")
                if not self.handle_key(cv2.waitKey(10)):
                    break
                continue
            failures = 0

            cv2.imshow(APP_NAME, self.process(frame))
            self._shown_frames += 1
            if not self.handle_key(cv2.waitKey(1)):
                break
            if self._shown_frames > 5 and self._window_closed():
                break

    @staticmethod
    def _window_closed() -> bool:
        try:
            return cv2.getWindowProperty(APP_NAME, cv2.WND_PROP_VISIBLE) < 1
        except cv2.error:
            return True


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=APP_NAME)
    parser.add_argument("--camera", type=int, default=CAMERA_INDEX, help="índice de cámara")
    parser.add_argument("--width", type=int, default=CAMERA_WIDTH)
    parser.add_argument("--height", type=int, default=CAMERA_HEIGHT)
    return parser.parse_args(argv)


def main(argv=None) -> None:
    args = parse_args(argv)
    model_bytes = ensure_model()
    cap = open_camera(args.camera, args.width, args.height)
    landmarker = None
    try:
        landmarker = create_landmarker(model_bytes)
        AirWritingApp(cap, landmarker, AIWorker()).run()
    except KeyboardInterrupt:
        pass
    finally:
        if landmarker is not None:
            landmarker.close()
        cap.release()
        cv2.destroyAllWindows()
        print(f"{APP_NAME} cerrado correctamente.")


if __name__ == "__main__":
    main()
