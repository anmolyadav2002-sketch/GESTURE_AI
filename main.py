import cv2
import pyautogui
import numpy as np
from gesture_classifier import GestureClassifier
from llm_controller import interpret
from virtual_hid import execute

classifier = GestureClassifier()
cap = cv2.VideoCapture(0)

screen_w, screen_h = pyautogui.size()
cam_w, cam_h = 1280, 720
cap.set(3, cam_w)
cap.set(4, cam_h)

prev_gesture = None
frame_count = 0
gesture_hold = 0
HOLD_FRAMES = 6
mode = "MOUSE"

keys = [
    ["Q","W","E","R","T","Y","U","I","O","P"],
    ["A","S","D","F","G","H","J","K","L"],
    ["Z","X","C","V","B","N","M","DEL","SPC"]
]

KEY_W, KEY_H = 100, 65
KEY_GAP = 6
KB_START_X = 40
KB_START_Y = 370

typed_text = ""
hover_key = None
last_pressed_key = None
pressed_display_count = 0
pinch_triggered = False

# Smoothing for finger position
smooth_x, smooth_y = 0, 0
SMOOTH = 0.4

# Pre-build keyboard base image once
kb_base = None

def build_keyboard_base():
    global kb_base
    kb_base = np.zeros((cam_h, cam_w, 3), dtype=np.uint8)
    for r, row in enumerate(keys):
        for c, key in enumerate(row):
            x, y = get_key_pos(r, c)
            cv2.rectangle(kb_base, (x, y), (x+KEY_W, y+KEY_H), (45, 45, 45), -1)
            cv2.rectangle(kb_base, (x, y), (x+KEY_W, y+KEY_H), (120, 120, 120), 1)
            label = key if key not in ("DEL","SPC") else key
            font_scale = 0.65 if len(key) > 1 else 0.85
            tw, _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 2)[0], 0
            tx = x + (KEY_W - tw[0]) // 2
            cv2.putText(kb_base, label, (tx, y + 42),
                        cv2.FONT_HERSHEY_SIMPLEX, font_scale, (220, 220, 220), 2)

def get_key_pos(r, c):
    x = KB_START_X + c * (KEY_W + KEY_GAP)
    if r == 1: x += (KEY_W + KEY_GAP) // 2
    if r == 2: x += (KEY_W + KEY_GAP)
    y = KB_START_Y + r * (KEY_H + KEY_GAP)
    return x, y

def get_hovered_key(fx, fy):
    for r, row in enumerate(keys):
        for c, key in enumerate(row):
            x, y = get_key_pos(r, c)
            if x < fx < x + KEY_W and y < fy < y + KEY_H:
                return (key, r, c)
    return None

def draw_keyboard(frame, hover=None, pressed=None):
    # Blend pre-built base
    mask = kb_base > 0
    frame[mask] = (frame[mask] * 0.3 + kb_base[mask] * 0.7).astype(np.uint8)

    # Highlight hovered key
    if hover:
        key, r, c = hover
        x, y = get_key_pos(r, c)
        cv2.rectangle(frame, (x+1, y+1), (x+KEY_W-1, y+KEY_H-1), (80, 80, 180), -1)
        label = key
        font_scale = 0.65 if len(key) > 1 else 0.85
        tw = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 2)[0]
        tx = x + (KEY_W - tw[0]) // 2
        cv2.putText(frame, label, (tx, y + 42),
                    cv2.FONT_HERSHEY_SIMPLEX, font_scale, (255, 255, 255), 2)

    # Show pressed key flash
    if pressed:
        key, r, c = pressed
        x, y = get_key_pos(r, c)
        cv2.rectangle(frame, (x+1, y+1), (x+KEY_W-1, y+KEY_H-1), (0, 200, 80), -1)
        label = key
        font_scale = 0.65 if len(key) > 1 else 0.85
        tw = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 2)[0]
        tx = x + (KEY_W - tw[0]) // 2
        cv2.putText(frame, label, (tx, y + 42),
                    cv2.FONT_HERSHEY_SIMPLEX, font_scale, (255, 255, 255), 2)

build_keyboard_base()

print("=================================")
print("  GestureAI - Stable Keyboard")
print("=================================")
print("  Press K = switch Mouse/Keyboard")
print("  Press Q = quit")
print("=================================")

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    landmarks = None

    if frame_count % 2 == 0:
        landmarks = classifier.get_landmarks(frame)

    if landmarks:
        ix_raw = landmarks[8].x
        iy_raw = landmarks[8].y

        # Smooth finger position to stop jitter
        raw_x = int(ix_raw * cam_w)
        raw_y = int(iy_raw * cam_h)
        smooth_x = int(smooth_x * (1 - SMOOTH) + raw_x * SMOOTH)
        smooth_y = int(smooth_y * (1 - SMOOTH) + raw_y * SMOOTH)

        gesture = classifier.classify(landmarks)

        if mode == "KEYBOARD":
            draw_keyboard(frame,
                          hover=get_hovered_key(smooth_x, smooth_y),
                          pressed=(last_pressed_key if pressed_display_count > 0 else None))

            hovered = get_hovered_key(smooth_x, smooth_y)
            hover_key = hovered

            # Pinch to press
            pinch_now = gesture == "PINCH"
            if pinch_now and not pinch_triggered and hovered:
                pinch_triggered = True
                key = hovered[0]
                last_pressed_key = hovered
                pressed_display_count = 12

                if key == "DEL":
                    typed_text = typed_text[:-1]
                    pyautogui.press("backspace")
                elif key == "SPC":
                    typed_text += " "
                    pyautogui.press("space")
                else:
                    typed_text += key.lower()
                    pyautogui.press(key.lower())

            if not pinch_now:
                pinch_triggered = False

            if pressed_display_count > 0:
                pressed_display_count -= 1
            else:
                last_pressed_key = None

            # Typed text bar
            cv2.rectangle(frame, (40, 320), (1240, 362), (20, 20, 20), -1)
            cv2.rectangle(frame, (40, 320), (1240, 362), (80, 80, 80), 1)
            display = typed_text[-55:] if len(typed_text) > 55 else typed_text
            cv2.putText(frame, display + "|", (50, 350),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 120), 2)

        else:
            # Mouse mode
            if gesture == "POINT":
                cursor_x = int(np.interp(ix_raw, [0.1, 0.9], [0, screen_w]))
                cursor_y = int(np.interp(iy_raw, [0.1, 0.9], [0, screen_h]))
                pyautogui.moveTo(cursor_x, cursor_y, duration=0.03)

            if gesture == prev_gesture:
                gesture_hold += 1
            else:
                gesture_hold = 0

            if gesture_hold == HOLD_FRAMES:
                if gesture not in ("UNKNOWN", "POINT"):
                    execute(interpret(gesture))

            color = (0, 255, 120) if gesture != "UNKNOWN" else (100, 100, 100)
            cv2.putText(frame, f"Gesture: {gesture}", (20, 65),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.3, color, 2)

        prev_gesture = gesture

        # Finger dot
        cv2.circle(frame, (smooth_x, smooth_y), 10, (0, 255, 120), -1)
        cv2.circle(frame, (smooth_x, smooth_y), 12, (255, 255, 255), 2)

    else:
        if mode == "KEYBOARD":
            draw_keyboard(frame)
        cv2.putText(frame, "No hand detected", (20, 65),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (100, 100, 100), 2)
        prev_gesture = None
        gesture_hold = 0

    # Mode label top bar
    mode_color = (0, 200, 255) if mode == "MOUSE" else (255, 180, 0)
    cv2.rectangle(frame, (0, 0), (cam_w, 28), (20, 20, 20), -1)
    cv2.putText(frame, f"MODE: {mode}   |   Press K to switch   |   Press Q to quit",
                (12, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, mode_color, 1)

    cv2.imshow("GestureAI", frame)
    frame_count += 1

    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        break
    elif key == ord('k'):
        mode = "KEYBOARD" if mode == "MOUSE" else "MOUSE"
        print(f"Switched to {mode} mode")

cap.release()
cv2.destroyAllWindows()
print("GestureAI stopped.")
