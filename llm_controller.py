import json

GESTURE_MAP = {
    "POINT":   {"action": "NONE",         "params": {}},
    "PEACE":   {"action": "SCROLL_UP",    "params": {"dy": 5}},
    "FIST":    {"action": "LEFT_CLICK",   "params": {}},
    "PINCH":   {"action": "RIGHT_CLICK",  "params": {}},
    "OPEN":    {"action": "SCROLL_DOWN",  "params": {"dy": -5}},
    "SHAKA":   {"action": "DOUBLE_CLICK", "params": {}},
}

def interpret(gesture, context=""):
    action = GESTURE_MAP.get(gesture, {"action": "NONE", "params": {}})
    print(f"  Gesture: {gesture} -> {action['action']}")
    return json.dumps(action)
