# ============================================================
# inference.py
# Webcam + model inference engine
# Optimizations: frame skipping + signal fusion + confidence
# ============================================================
import cv2
import numpy as np
import tensorflow as tf
import json
import threading
import time
import os
from PIL import Image
from app.stress_score import StressScorer

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'


class StressDetector:

    LEVEL_CONFIG = {
        'LOW'         : {'color': (0, 200, 0),
                         'bg'   : (0, 60, 0),
                         'label': 'LOW STRESS'},
        'MODERATE'    : {'color': (0, 165, 255),
                         'bg'   : (0, 60, 100),
                         'label': 'MODERATE STRESS'},
        'SEVERE'      : {'color': (0, 0, 255),
                         'bg'   : (80, 0, 0),
                         'label': 'SEVERE STRESS'},
        'CALIBRATING' : {'color': (200, 200, 0),
                         'bg'   : (60, 60, 0),
                         'label': 'CALIBRATING...'},
        'NO FACE'     : {'color': (128, 128, 128),
                         'bg'   : (40, 40, 40),
                         'label': 'NO FACE DETECTED'},
    }

    def __init__(self,
                 model_path  = 'models/resnet_savedmodel',
                 config_path = 'models/config.json'):

        print("  Loading config...")
        with open(config_path) as f:
            cfg = json.load(f)
        self.stress_classes = cfg['stress_classes']
        self.img_size       = cfg['img_size']

        print(f"  Loading model from {model_path} ...")
        self.model = tf.saved_model.load(model_path)
        self.infer = self.model.signatures['serving_default']
        print("  Model loaded OK")

        self.face_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades +
            'haarcascade_frontalface_default.xml')

        self.scorer = StressScorer()

        # thread safety
        self.lock    = threading.Lock()
        self.running = False
        self.cap     = None

        # shared state
        self.current_frame  = None
        self.current_level  = 'NO FACE'
        self.current_score  = 0
        self.frame_count    = 0
        self.emotion_counts = {
            'LOW': 0, 'MODERATE': 0, 'SEVERE': 0}

        # prediction smoothing
        self.pred_buffer = []
        self.BUFFER_SIZE = 30       # increased from 15 → 30

        # ── optimization: frame skip cache ──
        self._cached_level = 'LOW'
        self._cached_probs = np.array([0.33, 0.33, 0.34])
        self._cached_conf  = 0.0

        # ── optimization: fusion weights ──
        self.MODEL_WEIGHT    = 0.70
        self.LANDMARK_WEIGHT = 0.30

        # ── optimization: confidence threshold ──
        self.CONFIDENCE_THRESHOLD = 0.55

        # numeric score for each stress level
        self.LEVEL_SCORES = {
            'LOW'     : 15,
            'MODERATE': 50,
            'SEVERE'  : 85,
            'NO FACE' : 0
        }
        
        # cached landmark features
        self._cached_lm_score = 0
        self._cached_lm_level = 'NO FACE'

    def preprocess(self, face_gray):
        img = Image.fromarray(face_gray)
        img = img.resize(
            (self.img_size, self.img_size),
            Image.LANCZOS)
        arr = np.array(img, dtype=np.float32) / 255.0
        return arr.reshape(
            1, self.img_size, self.img_size, 1)

    def predict(self, face_gray):
        processed    = self.preprocess(face_gray)
        input_tensor = tf.constant(processed,
                                   dtype=tf.float32)
        output = self.infer(input_tensor)
        probs  = list(output.values())[0].numpy()[0]
        idx    = int(np.argmax(probs))
        return (self.stress_classes[idx],
                float(probs[idx]),
                probs)

    def vote(self, level):
        self.pred_buffer.append(level)
        if len(self.pred_buffer) > self.BUFFER_SIZE:
            self.pred_buffer.pop(0)
        counts = {}
        for p in self.pred_buffer:
            counts[p] = counts.get(p, 0) + 1
        return max(counts, key=counts.get)

    def fuse_signals(self, model_level,
                     landmark_score, confidence):
        """
        Score driven directly by 3 confidence values.
        LOW=80% MOD=12% SEV=9% → score ~15 → LOW
        LOW=22% MOD=25% SEV=52% → score ~64 → MODERATE
        """
        if model_level == 'NO FACE':
            return 'NO FACE', 0

        # score purely from probability distribution
        if len(self._cached_probs) == 3:
            model_numeric = (
                self._cached_probs[0] * 0   +
                self._cached_probs[1] * 50  +
                self._cached_probs[2] * 100
            )
        else:
            model_numeric = float(
                self.LEVEL_SCORES.get(model_level, 0))

        # landmark only adds if model is uncertain
        # model confidence above 0.6 → trust model fully
        # model confidence below 0.6 → blend with landmark
        if confidence >= 0.60:
            # model is confident — use model score only
            combined = model_numeric
        elif landmark_score > 0:
            # model uncertain — blend with landmark
            weight = (0.60 - confidence) / 0.60
            model_w    = 1.0 - weight * 0.35
            landmark_w = weight * 0.35
            combined = (model_numeric  * model_w +
                        landmark_score * landmark_w)
        else:
            combined = model_numeric

        combined = int(np.clip(combined, 0, 100))

        if combined < 33:
            final_level = 'LOW'
        elif combined < 67:
            final_level = 'MODERATE'
        else:
            final_level = 'SEVERE'

        return final_level, combined

    def draw(self, frame, face_box, level,
             lm_level, score, probs):
        h, w = frame.shape[:2]
        cfg  = self.LEVEL_CONFIG.get(
                   level,
                   self.LEVEL_CONFIG['NO FACE'])

        # face bounding box
        if face_box is not None:
            x, y, fw, fh = face_box
            cv2.rectangle(frame,
                          (x, y), (x+fw, y+fh),
                          cfg['color'], 2)

        # top banner
        cv2.rectangle(frame, (0, 0), (w, 55),
                      cfg['bg'], -1)
        cv2.putText(frame, cfg['label'],
                    (10, 38),
                    cv2.FONT_HERSHEY_DUPLEX,
                    1.1, cfg['color'], 2)

        # score bar
        bx, by, bw, bh = 10, 68, 280, 18
        filled = int(bw * score / 100)
        cv2.rectangle(frame,
                      (bx, by), (bx+bw, by+bh),
                      (50, 50, 50), -1)
        cv2.rectangle(frame,
                      (bx, by), (bx+filled, by+bh),
                      cfg['color'], -1)
        cv2.rectangle(frame,
                      (bx, by), (bx+bw, by+bh),
                      (150, 150, 150), 1)
        cv2.putText(frame, f'Score: {score}/100',
                    (bx, by - 4),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.45, (180, 180, 180), 1)

        # class probabilities
        py = 105
        cv2.putText(frame, 'Confidence:',
                    (10, py),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.45, (150, 150, 150), 1)

        prob_colors = [(0,200,0),(0,165,255),(0,0,255)]
        for i, (cls, prob) in enumerate(
                zip(self.stress_classes, probs)):
            py += 18
            bl  = int(140 * prob)
            cv2.rectangle(frame,
                          (10, py-12),
                          (10+bl, py),
                          prob_colors[i], -1)
            cv2.putText(frame,
                        f'{cls}: {prob*100:.0f}%',
                        (158, py),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.42, prob_colors[i], 1)

        # landmark level
        cv2.putText(frame,
                    f'Landmark: {lm_level}',
                    (w-200, 80),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.48, (180, 180, 180), 1)

        # frame count
        cv2.putText(frame,
                    f'Frame {self.frame_count} | Q=quit',
                    (10, h-8),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.4, (80, 80, 80), 1)

        return frame

    def process_frame(self, frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # ── landmark score (run every 2nd frame to save CPU) ──
        if self.frame_count % 2 == 0:
            res_score, res_level, _, _ = self.scorer.compute_score(frame)
            if res_score is not None:
                self._cached_lm_score = res_score
                self._cached_lm_level = res_level
        
        lm_score = self._cached_lm_score
        lm_level = self._cached_lm_level

        # ── face detection ──
        faces = self.face_cascade.detectMultiScale(
            gray, 1.1, 5, minSize=(80, 80))

        model_level = 'NO FACE'
        face_box    = None
        probs       = np.array([0.33, 0.33, 0.34])

        if len(faces) > 0:
            x, y, fw, fh = max(
                faces, key=lambda f: f[2]*f[3])
            face_box = (x, y, fw, fh)
            face_roi = gray[y:y+fh, x:x+fw]

            # ── optimization 1: frame skipping ──
            # run model every 3rd frame only
            if self.frame_count % 3 == 0:
                raw, conf, probs = self.predict(face_roi)

                # ── optimization 3: confidence threshold ──
                # only update if model is confident enough
                if conf >= self.CONFIDENCE_THRESHOLD:
                    self._cached_level = self.vote(raw)
                    self._cached_probs = probs
                    self._cached_conf  = conf
                # else keep previous cached result

            model_level = self._cached_level
            probs       = self._cached_probs

            self.emotion_counts[model_level] = \
                self.emotion_counts.get(
                    model_level, 0) + 1

        # ── optimization 2: fuse model + landmark ──
        final_level, fused_score = self.fuse_signals(
            model_level, lm_score,
            self._cached_conf)

        # use fused score for display
        display_score = fused_score if fused_score > 0 \
                        else lm_score

        # ── draw annotations ──
        annotated = self.draw(
            frame.copy(), face_box,
            final_level, lm_level,
            display_score, probs)

        self.frame_count += 1
        return annotated, final_level, display_score

    def start_webcam(self):
        self.cap = cv2.VideoCapture(0)
        if not self.cap.isOpened():
            print("ERROR: Cannot open webcam")
            return

        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH,  640)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        self.running = True

        print("  Webcam running — first 30 frames calibrating")
        print("  Press Q to quit\n")

        while self.running:
            ret, frame = self.cap.read()
            if not ret:
                break

            annotated, final_level, display_score = \
                self.process_frame(frame)

            with self.lock:
                self.current_frame = annotated
                self.current_level = final_level
                self.current_score = display_score

            cv2.imshow('Stress Detector', annotated)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

        self.stop()

    def get_jpeg(self):
        with self.lock:
            if self.current_frame is None:
                return None
            ok, buf = cv2.imencode(
                '.jpg', self.current_frame,
                [cv2.IMWRITE_JPEG_QUALITY, 80])
            return buf.tobytes() if ok else None

    def get_state(self):
        with self.lock:
            return {
                'level'         : self.current_level,
                'score'         : self.current_score,
                'frame_count'   : self.frame_count,
                'emotion_counts': self.emotion_counts.copy()
            }

    def stop(self):
        self.running = False
        if self.cap:
            self.cap.release()
        cv2.destroyAllWindows()