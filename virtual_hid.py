import pyautogui
import json
import time

pyautogui.FAILSAFE = True
pyautogui.PAUSE = 0.01

def execute(action_json: str):
    try:
        cmd = json.loads(action_json)
        action = cmd["action"]
        p = cmd.get("params", {})

        if action == "LEFT_CLICK":
            pyautogui.click(button="left")
            print("  -> Left clicked!")

        elif action == "RIGHT_CLICK":
            pyautogui.rightClick()
            print("  -> Right clicked!")

        elif action == "DOUBLE_CLICK":
            pyautogui.doubleClick()
            print("  -> Double clicked!")

        elif action == "SCROLL_UP":
            pyautogui.scroll(p.get("dy", 5))
            print("  -> Scrolled up!")

        elif action == "SCROLL_DOWN":
            pyautogui.scroll(p.get("dy", -5))
            print("  -> Scrolled down!")

        elif action == "NONE":
            pass

    except Exception as e:
        print(f"[Error] {e}")
