# ============================================================
# stress_score.py
# MediaPipe FaceLandmarker → numeric stress score 0-100
# Updated for mediapipe >= 0.10.x new API
# ============================================================
import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision
import urllib.request
import os


class StressScorer:

    def __init__(self):
        model_path = 'models/face_landmarker.task'
        if not os.path.exists(model_path):
            print("  Downloading MediaPipe face landmark model...")
            url = ('https://storage.googleapis.com/mediapipe-models/'
                   'face_landmarker/face_landmarker/float16/1/'
                   'face_landmarker.task')
            urllib.request.urlretrieve(url, model_path)
            print("  Download complete")

        base_options = mp_python.BaseOptions(
            model_asset_path=model_path)
        options = vision.FaceLandmarkerOptions(
            base_options             = base_options,
            output_face_blendshapes  = True,
            num_faces                = 1,
            min_face_detection_confidence = 0.5,
            min_tracking_confidence       = 0.5
        )
        self.landmarker = vision.FaceLandmarker.create_from_options(
            options)

        # landmark indices
        self.LEFT_EYEBROW  = [70, 63, 105, 66, 107]
        self.RIGHT_EYEBROW = [336, 296, 334, 293, 300]
        self.UPPER_LIP     = [13, 312, 311, 310, 415]
        self.LOWER_LIP     = [14, 317, 402, 318, 324]
        self.LIP_LEFT      = 61
        self.LIP_RIGHT     = 291
        self.LEFT_EYE      = [159, 145]
        self.RIGHT_EYE     = [386, 374]

        # calibration
        self.baseline           = None
        self.calibration_frames = 0
        self.CALIBRATION_COUNT  = 30

        # smoothing
        self.score_history = []
        self.HISTORY_LEN   = 30

    def _pt(self, landmarks, idx, w, h):
        lm = landmarks[idx]
        return np.array([lm.x * w, lm.y * h])

    def _eyebrow_dist(self, lm, w, h):
        l = self._pt(lm, self.LEFT_EYEBROW[0],  w, h)
        r = self._pt(lm, self.RIGHT_EYEBROW[0], w, h)
        return np.linalg.norm(l - r)

    def _lip_compress(self, lm, w, h):
        upper = np.mean([self._pt(lm, i, w, h)
                         for i in self.UPPER_LIP], axis=0)
        lower = np.mean([self._pt(lm, i, w, h)
                         for i in self.LOWER_LIP], axis=0)
        return np.linalg.norm(upper - lower)

    def _lip_width(self, lm, w, h):
        l = self._pt(lm, self.LIP_LEFT,  w, h)
        r = self._pt(lm, self.LIP_RIGHT, w, h)
        return np.linalg.norm(l - r)

    def _eye_open(self, lm, w, h):
        lt = self._pt(lm, self.LEFT_EYE[0],  w, h)
        lb = self._pt(lm, self.LEFT_EYE[1],  w, h)
        rt = self._pt(lm, self.RIGHT_EYE[0], w, h)
        rb = self._pt(lm, self.RIGHT_EYE[1], w, h)
        return (np.linalg.norm(lt - lb) +
                np.linalg.norm(rt - rb)) / 2

    def _face_width(self, lm, w, h):
        p1 = self._pt(lm, 234, w, h)
        p2 = self._pt(lm, 454, w, h)
        return np.linalg.norm(p1 - p2)

    def compute_score(self, frame):
        h, w = frame.shape[:2]

        rgb      = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(
            image_format = mp.ImageFormat.SRGB,
            data         = rgb)

        result = self.landmarker.detect(mp_image)

        if not result.face_landmarks:
            return None, None, None, None

        lm     = result.face_landmarks[0]
        face_w = self._face_width(lm, w, h)

        if face_w < 1:
            return None, None, None, None

        features = {
            'eyebrow_dist': self._eyebrow_dist(lm, w, h) / face_w,
            'lip_compress': self._lip_compress(lm, w, h) / face_w,
            'lip_width'   : self._lip_width(lm, w, h)   / face_w,
            'eye_open'    : self._eye_open(lm, w, h)    / face_w,
        }

        # calibration phase
        if self.calibration_frames < self.CALIBRATION_COUNT:
            if self.baseline is None:
                self.baseline = features.copy()
            else:
                for k in self.baseline:
                    self.baseline[k] = (
                        self.baseline[k] * 0.9 +
                        features[k]      * 0.1)
            self.calibration_frames += 1
            return 0, 'CALIBRATING', None, features

        # stress signals vs baseline
        eb = max(0, (self.baseline['eyebrow_dist'] -
                     features['eyebrow_dist']) /
                    (self.baseline['eyebrow_dist'] + 1e-6))
        lc = max(0, (self.baseline['lip_compress'] -
                     features['lip_compress']) /
                    (self.baseline['lip_compress'] + 1e-6))
        lw = max(0, (self.baseline['lip_width'] -
                     features['lip_width']) /
                    (self.baseline['lip_width'] + 1e-6))
        eo = abs(features['eye_open'] -
                 self.baseline['eye_open']) / (
                 self.baseline['eye_open'] + 1e-6)

        raw   = eb*40+ lc*25 + lw*20 + eo*15
        score = int(np.clip(raw * 200, 0, 100))

        self.score_history.append(score)
        if len(self.score_history) > self.HISTORY_LEN:
            self.score_history.pop(0)
        score = int(np.mean(self.score_history))

        level = ('LOW'      if score < 34 else
                 'MODERATE' if score < 67 else
                 'SEVERE')

        return score, level, None, features

    def reset_calibration(self):
        self.baseline           = None
        self.calibration_frames = 0
        self.score_history      = []
        print("  Calibration reset")