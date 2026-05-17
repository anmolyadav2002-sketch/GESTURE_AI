import cv2
import mediapipe as mp

class GestureClassifier:
    def __init__(self):
        BaseOptions = mp.tasks.BaseOptions
        HandLandmarker = mp.tasks.vision.HandLandmarker
        HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
        VisionRunningMode = mp.tasks.vision.RunningMode

        import urllib.request, os
        model_path = "hand_landmarker.task"
        if not os.path.exists(model_path):
            print("Downloading hand landmark model...")
            urllib.request.urlretrieve(
                "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task",
                model_path
            )
            print("Model downloaded!")

        options = HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=model_path),
            running_mode=VisionRunningMode.IMAGE,
            num_hands=1
        )
        self.detector = HandLandmarker.create_from_options(options)
        self.last_landmarks = None

    def get_landmarks(self, frame):
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = self.detector.detect(mp_image)
        if result.hand_landmarks:
            self.last_landmarks = result.hand_landmarks[0]
            return result.hand_landmarks[0]
        return None

    def classify(self, landmarks):
        lm = landmarks
        fingers = []
        fingers.append(1 if lm[4].x < lm[3].x else 0)
        for tip, pip in [(8,6),(12,10),(16,14),(20,18)]:
            fingers.append(1 if lm[tip].y < lm[pip].y else 0)
        if fingers == [0,1,0,0,0]: return "POINT"
        if fingers == [0,1,1,0,0]: return "PEACE"
        if fingers == [0,0,0,0,0]: return "FIST"
        if fingers == [1,0,0,0,1]: return "SHAKA"
        if fingers == [1,1,1,1,1]: return "OPEN"
        dist = abs(lm[4].x - lm[8].x) + abs(lm[4].y - lm[8].y)
        if dist < 0.06: return "PINCH"
        return "UNKNOWN"
