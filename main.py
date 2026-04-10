import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'  # sembunyikan log TFLite/MediaPipe

import cv2
import numpy as np
import mediapipe as mp
from math import hypot

# =========================
# Konfigurasi
# =========================
CAM_INDEX = 0
SMOOTHING = 0.25        # 0..1 (semakin besar semakin halus)
GRAB_HOLD_FRAMES = 3    # butuh N frame konsisten untuk konfirmasi grab/release

CANVAS_BG = (255, 255, 255)   # putih
CURSOR_COLOR = (0, 200, 0)    # hijau
OBJ_COLOR_IDLE = (255, 0, 0)  # biru (BGR)
OBJ_COLOR_DRAG = (0, 128, 255)# oranye
OBJ_RADIUS = 45               # radius objek (px)

# =========================
# MediaPipe Hands
# =========================
mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

# =========================
# Utilitas
# =========================
def to_px(lm, w, h, idx):
    pt = lm[idx]
    return int(pt.x * w), int(pt.y * h)

def palm_center(lm, w, h):
    """Hitung titik tengah telapak tangan"""
    palm_points = [
        lm[mp_hands.HandLandmark.WRIST],
        lm[mp_hands.HandLandmark.THUMB_CMC],
        lm[mp_hands.HandLandmark.INDEX_FINGER_MCP],
        lm[mp_hands.HandLandmark.MIDDLE_FINGER_MCP],
        lm[mp_hands.HandLandmark.RING_FINGER_MCP],
        lm[mp_hands.HandLandmark.PINKY_MCP],
    ]
    cx = int(sum(p.x for p in palm_points) / len(palm_points) * w)
    cy = int(sum(p.y for p in palm_points) / len(palm_points) * h)
    return (cx, cy)

def finger_states(lm):
    def is_open(tip, pip):
        return lm[tip].y < lm[pip].y
    return {
        "index":  is_open(mp_hands.HandLandmark.INDEX_FINGER_TIP,  mp_hands.HandLandmark.INDEX_FINGER_PIP),
        "middle": is_open(mp_hands.HandLandmark.MIDDLE_FINGER_TIP, mp_hands.HandLandmark.MIDDLE_FINGER_PIP),
        "ring":   is_open(mp_hands.HandLandmark.RING_FINGER_TIP,   mp_hands.HandLandmark.RING_FINGER_PIP),
        "pinky":  is_open(mp_hands.HandLandmark.PINKY_TIP,         mp_hands.HandLandmark.PINKY_PIP),
    }

def classify_gesture(lm):
    s = finger_states(lm)
    open_count = sum(1 for k in ("index","middle","ring","pinky") if s[k])
    if open_count == 4:
        return "OPEN"
    if open_count <= 1:
        return "GRAB"
    return "OTHER"

def clamp(x, lo, hi):
    return max(lo, min(hi, x))

def dist(a, b):
    return hypot(a[0]-b[0], a[1]-b[1])

# =========================
# Kamera init
# =========================
cap = cv2.VideoCapture(CAM_INDEX)
if not cap.isOpened():
    print("Tidak bisa membuka kamera.")
    raise SystemExit

ret, frame = cap.read()
if not ret:
    print("Gagal ambil frame awal.")
    raise SystemExit

h, w, _ = frame.shape
canvas = np.full((h, w, 3), CANVAS_BG, dtype=np.uint8)

# posisi awal 3 objek
objects = [
    {"center": [w//3, h//2], "dragging": False},
    {"center": [w//2, h//2], "dragging": False},
    {"center": [2*w//3, h//2], "dragging": False},
]

cursor = None
grab_frames = 0
release_frames = 0
current_state = "RELEASE"
mode_text = "IDLE"

print("Controls: [q]=quit, [r]=reset objek")

# =========================
# Main loop
# =========================
while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    rh, rw, _ = frame.shape
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb)

    gesture = "OTHER"
    cursor_draw = None

    if results.multi_hand_landmarks:
        for hand_lms in results.multi_hand_landmarks:
            lm = hand_lms.landmark
            gesture = classify_gesture(lm)

            # pakai titik tengah telapak
            palm_px = palm_center(lm, rw, rh)

            if cursor is None:
                cursor = list(palm_px)
            else:
                cursor[0] = int((1-SMOOTHING)*cursor[0] + SMOOTHING*palm_px[0])
                cursor[1] = int((1-SMOOTHING)*cursor[1] + SMOOTHING*palm_px[1])

            cursor_disp = (clamp(cursor[0], 0, w-1), clamp(cursor[1], 0, h-1))

            # ======================= Debounce =======================
            if gesture == "GRAB":
                grab_frames += 1
                release_frames = 0
            elif gesture == "OPEN":
                release_frames += 1
                grab_frames = 0
            else:
                grab_frames = max(0, grab_frames-1)
                release_frames = max(0, release_frames-1)

            if grab_frames >= GRAB_HOLD_FRAMES and current_state != "GRAB":
                current_state = "GRAB"
            if release_frames >= GRAB_HOLD_FRAMES and current_state != "RELEASE":
                current_state = "RELEASE"

            # ======================= Drag logic =======================
            if current_state == "GRAB":
                if not any(obj["dragging"] for obj in objects):
                    # cek objek mana yang kena cursor
                    for obj in objects:
                        if dist(cursor_disp, obj["center"]) <= OBJ_RADIUS:
                            obj["dragging"] = True
                            break
                # gerakin objek yang lagi didrag
                for obj in objects:
                    if obj["dragging"]:
                        obj["center"][0], obj["center"][1] = cursor_disp
            else:
                # RELEASE semua
                for obj in objects:
                    obj["dragging"] = False

            mp_draw.draw_landmarks(frame, hand_lms, mp_hands.HAND_CONNECTIONS)
            cursor_draw = tuple(cursor) if cursor else None
    else:
        cursor = None
        mode_text = ""

    # Kamera window
    cv2.putText(frame, f"Gesture: {gesture} | State: {current_state}", (10, 28),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (50, 200, 50), 2)
    cv2.imshow("Kamera (tracking)", frame)

    # Canvas window
    canvas_display = np.full_like(canvas, CANVAS_BG)
    for obj in objects:
        color = OBJ_COLOR_DRAG if obj["dragging"] else OBJ_COLOR_IDLE
        cv2.circle(canvas_display, tuple(obj["center"]), OBJ_RADIUS, color, -1)
        cv2.circle(canvas_display, tuple(obj["center"]), OBJ_RADIUS, (0,0,0), 2)

    if cursor_draw:
        cx, cy = cursor_draw
        cv2.circle(canvas_display, (cx, cy), 6, CURSOR_COLOR, -1)
        cv2.circle(canvas_display, (cx, cy), 12, CURSOR_COLOR, 2)

    cv2.putText(canvas_display, f"Mode: {mode_text}", (10, 28),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,0,0), 2)
    cv2.imshow("Canvas (objek draggable)", canvas_display)

    # Keyboard input
    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        break
    if key == ord('r'):
        # reset posisi objek
        objects = [
            {"center": [w//3, h//2], "dragging": False},
            {"center": [w//2, h//2], "dragging": False},
            {"center": [2*w//3, h//2], "dragging": False},
        ]

cap.release()
cv2.destroyAllWindows()
