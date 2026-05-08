import cv2
import mediapipe as mp
import numpy as np
import math
import random
import time

# -----------------------------
# Setup
# -----------------------------
mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

cap = cv2.VideoCapture(0)
if not cap.isOpened():
    raise RuntimeError("Cannot open webcam")

last_time = time.time()

# -----------------------------
# Gesture logic
# -----------------------------
def finger_states(lm, handedness_label):
    """
    Return [thumb, index, middle, ring, pinky] as 1(open) / 0(closed)
    """
    # Tips and PIPs for index/middle/ring/pinky
    tips = [4, 8, 12, 16, 20]
    pips = [3, 6, 10, 14, 18]

    states = [0, 0, 0, 0, 0]

    # Thumb: compare x based on left/right hand
    if handedness_label == "Right":
        states[0] = 1 if lm[tips[0]].x < lm[pips[0]].x else 0
    else:
        states[0] = 1 if lm[tips[0]].x > lm[pips[0]].x else 0

    # Other fingers: tip above pip => open
    for i in range(1, 5):
        states[i] = 1 if lm[tips[i]].y < lm[pips[i]].y else 0

    return states

def detect_gesture(lm, handedness_label):
    """
    Simple heuristic gestures:
    - open_palm: 11111
    - fist:      00000
    - peace:     01100 (index + middle)
    - ok_sign:   index tip near thumb tip
    - three:     01110 (index + middle + ring)
    """
    states = finger_states(lm, handedness_label)

    # OK sign: thumb tip near index tip
    p_thumb = np.array([lm[4].x, lm[4].y])
    p_index = np.array([lm[8].x, lm[8].y])
    ok_dist = np.linalg.norm(p_thumb - p_index)

    if ok_dist < 0.05 and states[2] == 1:
        return "ok_sign"

    pattern = "".join(map(str, states))
    if pattern == "11111":
        return "open_palm"
    if pattern == "00000":
        return "fist"
    if pattern == "01100":
        return "peace"
    if pattern == "01110":
        return "three"

    return "unknown"

# -----------------------------
# VFX helpers
# -----------------------------
def blend_overlay(frame, overlay, alpha=0.7):
    cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)

def draw_glow(frame, center, radius, color, layers=6, strength=0.08):
    x, y = center
    for i in range(layers, 0, -1):
        rr = int(radius * (i / layers))
        overlay = frame.copy()
        cv2.circle(overlay, (x, y), rr, color, -1, cv2.LINE_AA)
        blend_overlay(frame, overlay, strength)

def draw_chakra_aura(frame, center, radius, t):
    x, y = center

    pulse = int(10 * math.sin(t * 7.5))
    r = max(28, radius + pulse)

    # Soft volumetric aura.
    draw_glow(frame, (x, y), r + 48, (180, 120, 30), layers=8, strength=0.055)

    back = frame.copy()
    front = frame.copy()

    # Tilted rings create pseudo-3D depth.
    for i in range(4):
        rr = r + i * 16
        ax = rr
        ay = int(rr * (0.55 + 0.05 * math.sin(t * 2 + i)))
        angle = (t * 70 + i * 24) % 360
        color = (255 - i * 35, 120 + i * 30, 30)
        cv2.ellipse(back, (x, y + 3), (ax, ay), angle, 0, 360, color, 1, cv2.LINE_AA)
        cv2.ellipse(front, (x, y - 3), (ax, ay), angle + 14, 0, 360, (255, 220, 120), 1, cv2.LINE_AA)

    # Orbiting chakra nodes.
    for i in range(8):
        ang = t * 2.7 + i * (2 * math.pi / 8)
        ox = int(x + math.cos(ang) * (r + 24))
        oy = int(y + math.sin(ang) * (r * 0.55))
        cv2.circle(front, (ox, oy), 3, (255, 240, 170), -1, cv2.LINE_AA)

    # Depth sparks: far particles are dim/small, near particles are bright/bigger.
    for _ in range(36):
        ang = random.uniform(0, 2 * math.pi)
        dist = random.uniform(r * 0.8, r + 52)
        px = int(x + math.cos(ang) * dist)
        py = int(y + math.sin(ang) * dist * 0.65)
        near = random.random() > 0.5
        size = 2 if near else 1
        col = (255, 245, 170) if near else (190, 140, 70)
        target = front if near else back
        cv2.circle(target, (px, py), size, col, -1, cv2.LINE_AA)

    blend_overlay(frame, back, 0.4)
    blend_overlay(frame, front, 0.58)

def draw_rasengan(frame, center, radius, t):
    x, y = center
    r = max(30, radius)

    draw_glow(frame, (x, y), r + 26, (255, 170, 110), layers=7, strength=0.05)
    back = frame.copy()
    front = frame.copy()

    # Outer energy shell.
    cv2.circle(back, (x, y), r + 2, (255, 200, 150), 2, cv2.LINE_AA)

    # Latitudes and longitudes for a sphere feeling.
    for i in range(4):
        ax = int(r * (1.0 - i * 0.15))
        ay = int(r * (0.35 + i * 0.14))
        rot = (t * 85 + i * 26) % 360
        cv2.ellipse(back, (x, y), (ax, ay), rot, 0, 360, (255, 215, 170), 1, cv2.LINE_AA)
        cv2.ellipse(front, (x, y), (ax, ay), rot + 90, 0, 360, (255, 255, 245), 1, cv2.LINE_AA)

    # Spiral streaks with varying depth.
    for k in range(7):
        pts = []
        phase = t * 6.5 + k * 0.9
        for i in range(0, 95):
            ang = i * 0.21 + phase
            rr = (i / 95.0) * r
            px = int(x + rr * math.cos(ang))
            py = int(y + rr * math.sin(ang) * 0.85)
            pts.append([px, py])
        pts = np.array(pts, np.int32).reshape((-1, 1, 2))
        target = front if k % 2 == 0 else back
        cv2.polylines(target, [pts], False, (255, 255, 255), 1, cv2.LINE_AA)

    # Fast orbit particles to make the sphere look alive.
    for i in range(18):
        ang = t * 4.4 + i * (2 * math.pi / 18)
        px = int(x + math.cos(ang) * r * 0.85)
        py = int(y + math.sin(ang) * r * 0.45)
        cv2.circle(front, (px, py), 2, (255, 255, 240), -1, cv2.LINE_AA)

    blend_overlay(frame, back, 0.45)
    blend_overlay(frame, front, 0.62)

def draw_chidori(frame, center, radius, t):
    x, y = center
    r = max(30, radius)

    draw_glow(frame, (x, y), r + 24, (255, 120, 50), layers=7, strength=0.055)
    back = frame.copy()
    front = frame.copy()

    # Branched lightning with slight temporal sway.
    for _ in range(18):
        angle = random.uniform(0, 2 * math.pi) + math.sin(t * 12) * 0.08
        length = random.uniform(r * 0.9, r + 70)

        p0 = (x, y)
        p1 = (
            int(x + math.cos(angle) * length * 0.38 + random.uniform(-6, 6)),
            int(y + math.sin(angle) * length * 0.38 + random.uniform(-6, 6))
        )
        p2 = (
            int(x + math.cos(angle) * length * 0.72 + random.uniform(-8, 8)),
            int(y + math.sin(angle) * length * 0.72 + random.uniform(-8, 8))
        )
        p3 = (int(x + math.cos(angle) * length), int(y + math.sin(angle) * length))

        target = front if random.random() > 0.45 else back
        cv2.line(target, p0, p1, (255, 165, 60), 2, cv2.LINE_AA)
        cv2.line(target, p1, p2, (255, 210, 120), 2, cv2.LINE_AA)
        cv2.line(target, p2, p3, (255, 255, 210), 1, cv2.LINE_AA)

        # Small branch from p1.
        ba = angle + random.uniform(-0.9, 0.9)
        bl = random.uniform(12, 28)
        pb = (int(p1[0] + math.cos(ba) * bl), int(p1[1] + math.sin(ba) * bl))
        cv2.line(target, p1, pb, (255, 220, 140), 1, cv2.LINE_AA)

    # Charged center pulse.
    cv2.circle(front, (x, y), int(r * (0.18 + 0.04 * (1 + math.sin(t * 18)))), (255, 210, 130), -1, cv2.LINE_AA)
    blend_overlay(frame, back, 0.42)
    blend_overlay(frame, front, 0.67)

def draw_fire_style(frame, center, t):
    x, y = center
    back = frame.copy()
    front = frame.copy()

    # Layered fire plume with wobble to fake volume.
    for i in range(10):
        w = 20 + i * 13
        h = 22 + i * 17
        sway = int(math.sin(t * 7 + i * 0.8) * (4 + i * 0.6))
        cy = y - i * 17
        c1 = (20, min(255, 90 + i * 18), min(255, 210 + i * 5))
        c2 = (70, min(255, 150 + i * 10), 255)

        cv2.ellipse(back, (x + sway, cy), (w, h), 0, 200, 340, c1, -1, cv2.LINE_AA)
        cv2.ellipse(front, (x + sway // 2, cy - 2), (int(w * 0.58), int(h * 0.6)), 0, 200, 340, c2, -1, cv2.LINE_AA)

    # Outer shock ring.
    rr = 28 + int(7 * math.sin(t * 10))
    cv2.ellipse(front, (x, y + 10), (rr, int(rr * 0.35)), 0, 0, 360, (70, 210, 255), 2, cv2.LINE_AA)

    # Heat sparks and embers.
    for _ in range(36):
        px = x + random.randint(-70, 70)
        py = y - random.randint(0, 200)
        near = random.random() > 0.55
        size = 2 if near else 1
        col = (120, 230, 255) if near else (70, 140, 220)
        target = front if near else back
        cv2.circle(target, (px, py), size, col, -1, cv2.LINE_AA)

    blend_overlay(frame, back, 0.38)
    blend_overlay(frame, front, 0.6)


# -----------------------------
# Main loop
# -----------------------------
while True:
    ok, frame = cap.read()
    if not ok:
        break

    frame = cv2.flip(frame, 1)
    h, w = frame.shape[:2]
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb)

    gesture = "none"

    if result.multi_hand_landmarks and result.multi_handedness:
        hand_lm = result.multi_hand_landmarks[0]
        handed = result.multi_handedness[0].classification[0].label  # "Left"/"Right"

        lm = hand_lm.landmark
        mp_draw.draw_landmarks(frame, hand_lm, mp_hands.HAND_CONNECTIONS)

        gesture = detect_gesture(lm, handed)

        # Palm center from wrist and MCP joints
        palm_pts = [0, 5, 9, 13, 17]
        cx = int(sum(lm[i].x for i in palm_pts) / len(palm_pts) * w)
        cy = int(sum(lm[i].y for i in palm_pts) / len(palm_pts) * h)

        # Radius estimate from palm width
        p5 = np.array([lm[5].x * w, lm[5].y * h])
        p17 = np.array([lm[17].x * w, lm[17].y * h])
        rad = int(np.linalg.norm(p5 - p17) * 0.6)

        t = time.time()

        if gesture == "open_palm":
            draw_chakra_aura(frame, (cx, cy), rad + 10, t)
            cv2.putText(frame, "CHAKRA MODE", (20, 45), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 220, 120), 2)
        elif gesture == "ok_sign":
            draw_rasengan(frame, (cx, cy), rad + 20, t)
            cv2.putText(frame, "RASENGAN", (20, 45), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        elif gesture == "peace":
            draw_chidori(frame, (cx, cy), rad + 20, t)
            cv2.putText(frame, "CHIDORI", (20, 45), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 220, 120), 2)
        elif gesture == "three":
            draw_fire_style(frame, (cx, cy - 40), t)
            cv2.putText(frame, "FIRE STYLE", (20, 45), cv2.FONT_HERSHEY_SIMPLEX, 1, (120, 220, 255), 2)
        elif gesture == "fist":
            cv2.putText(frame, "HAND SIGN: CHARGE", (20, 45), cv2.FONT_HERSHEY_SIMPLEX, 1, (180, 255, 180), 2)

    # FPS
    now = time.time()
    fps = 1.0 / max(1e-6, (now - last_time))
    last_time = now
    cv2.putText(frame, f"FPS: {int(fps)}", (20, h - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (200, 255, 200), 2)
    cv2.putText(frame, f"Gesture: {gesture}", (20, h - 55), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (200, 220, 255), 2)

    cv2.imshow("Naruto Hand Gesture VFX", frame)
    key = cv2.waitKey(1) & 0xFF
    if key == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()