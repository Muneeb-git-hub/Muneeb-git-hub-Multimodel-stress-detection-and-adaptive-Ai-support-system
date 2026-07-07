import os
import subprocess
import tempfile
import logging
import numpy as np
import pandas as pd
import concurrent.futures
from faster_whisper import WhisperModel
from oct2py import Oct2Py  # Changed to use isolated instances for thread safety

import pickle

logger = logging.getLogger(__name__)

class MultimodalProcessor:
    def __init__(self, glove_path: str):
        self.glove_path = glove_path
        self.glove_embeddings = {}
        self.whisper_model = None
        
        # Load models into RAM once at startup
        self._load_glove()
        self._load_whisper()

    def _load_glove(self):
        pkl_path = self.glove_path.replace('.txt', '.pkl')
        
        if os.path.exists(pkl_path):
            logger.info(f"Loading GloVe from cached pickle {pkl_path} (This will be very fast)...")
            with open(pkl_path, 'rb') as f:
                self.glove_embeddings = pickle.load(f)
            logger.info(f"Loaded {len(self.glove_embeddings)} GloVe vectors from cache.")
            return

        logger.info(f"Loading GloVe 840B 300d from {self.glove_path} into RAM. This will take 15-20 minutes due to Docker volume limits on Windows...")
        if not os.path.exists(self.glove_path):
            logger.warning(f"GloVe file NOT found at {self.glove_path}. Text processing will return zeros.")
            return

        with open(self.glove_path, 'r', encoding='utf-8', buffering=1024*1024*16) as f:
            count = 0
            for line in f:
                if count >= 400000:  # Top 400k words is more than enough for spoken english
                    break
                # rsplit is up to 50x faster than split + join, crucial for 5.5GB files
                parts = line.rsplit(' ', 300)
                if len(parts) == 301:
                    word = parts[0]
                    try:
                        self.glove_embeddings[word] = np.asarray(parts[1:], dtype='float32')
                        count += 1
                    except ValueError:
                        continue
        
        logger.info(f"Loaded {len(self.glove_embeddings)} GloVe vectors. Saving to {pkl_path} for instant loading next time...")
        try:
            with open(pkl_path, 'wb') as f:
                pickle.dump(self.glove_embeddings, f, protocol=pickle.HIGHEST_PROTOCOL)
            logger.info("GloVe cache saved successfully!")
        except Exception as e:
            logger.warning(f"Could not save GloVe cache: {e}")

    def _load_whisper(self):
        logger.info("Loading Faster-Whisper base model...")
        self.whisper_model = WhisperModel("base", device="cpu", compute_type="int8")
        logger.info("Whisper model loaded.")

    def process_text(self, audio_path: str):
        """Extracts transcript and converts to 300D GloVe mean vector. Returns embedding, text, and voice_detected."""
        logger.info("Transcribing audio with Whisper...")
        segments, _ = self.whisper_model.transcribe(audio_path, beam_size=5)
        
        valid_segments = []
        import re
        for segment in segments:
            # Filter out silent/hallucinated segments
            if hasattr(segment, 'no_speech_prob') and segment.no_speech_prob > 0.6:
                continue
            # Ensure text has actual words, not just punctuation
            if re.search(r'[a-zA-Z0-9]', segment.text):
                valid_segments.append(segment.text.strip())
                
        text = " ".join(valid_segments).strip()
        logger.info(f"Transcript: {text}")

        voice_detected = bool(text)

        if not text or not self.glove_embeddings:
            return np.zeros((1, 300), dtype=np.float32), text, voice_detected

        words = text.split()
        vectors = []
        for w in words:
            vec = self.glove_embeddings.get(w, self.glove_embeddings.get(w.lower()))
            if vec is not None:
                vectors.append(vec)
        
        if len(vectors) == 0:
            logger.info("No words found in GloVe vocabulary, returning zero embedding.")
            return np.zeros((1, 300), dtype=np.float32), text, voice_detected

        embedding = np.mean(vectors, axis=0)
        return embedding.reshape(1, 300).astype(np.float32), text, voice_detected

    def process_audio(self, audio_path: str):
        """Extracts 74D COVAREP features using a thread-safe isolated Octave instance."""
        logger.info("Extracting COVAREP audio features via Octave...")
        try:
            app_dir = os.path.dirname(os.path.abspath(__file__))
            
            # Spin up an isolated Octave instance just for this thread to prevent IPC collisions
            with Oct2Py() as oc:
                oc.addpath(app_dir)
                features = oc.covarep_wrapper(audio_path)
                
            features_np = np.array(features, dtype=np.float32)
            
            if features_np.size == 0:
                logger.warning("COVAREP returned empty features. Using zeros.")
                return np.zeros((1, 74), dtype=np.float32)

            if features_np.ndim > 1:
                features_np = np.nanmean(features_np, axis=0)

            features_np = np.nan_to_num(features_np, nan=0.0, posinf=0.0, neginf=0.0)

            if len(features_np) < 74:
                padded = np.zeros(74, dtype=np.float32)
                padded[:len(features_np)] = features_np
                features_np = padded
            elif len(features_np) > 74:
                features_np = features_np[:74]

            logger.info("Audio feature extraction complete.")
            return features_np.reshape(1, 74)
        except Exception as e:
            logger.error(f"Error extracting audio features: {e}", exc_info=True)
            return np.zeros((1, 74), dtype=np.float32)

    def process_visual(self, video_path: str):
        """Extracts 713D OpenFace features."""
        logger.info("Extracting OpenFace visual features...")
        with tempfile.TemporaryDirectory() as tmpdir:
            try:
                cmd = [
                    "/opt/openface/build/bin/FeatureExtraction",
                    "-f", video_path,
                    "-out_dir", tmpdir,
                    "-2Dfp", "-3Dfp", "-pdmparams", "-pose", "-aus", "-gaze"
                ]
                subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True)
                
                base_name = os.path.splitext(os.path.basename(video_path))[0]
                csv_file = os.path.join(tmpdir, f"{base_name}.csv")
                
                if not os.path.exists(csv_file):
                    raise FileNotFoundError("OpenFace did not output a CSV file.")

                df = pd.read_csv(csv_file)
                df.columns = df.columns.str.strip()
                
                face_detected = True
                if 'success' in df.columns:
                    if df['success'].mean() < 0.1:
                        face_detected = False
                else:
                    face_detected = not df.empty
                
                excluded_cols = ['frame', 'face_id', 'timestamp', 'confidence', 'success']
                feature_cols = [c for c in df.columns if c not in excluded_cols]
                feature_cols = feature_cols[:713]
                
                mean_features = df[feature_cols].mean().values.astype(np.float32)
                
                if len(mean_features) < 713:
                    padded = np.zeros(713, dtype=np.float32)
                    padded[:len(mean_features)] = mean_features
                    mean_features = padded
                    
                logger.info("Visual feature extraction complete.")
                return mean_features.reshape(1, 713), face_detected
                
            except Exception as e:
                logger.error(f"Error extracting visual features: {e}", exc_info=True)
                
                # Fallback face detection using OpenCV if OpenFace crashes
                logger.info("OpenFace failed. Falling back to OpenCV for face detection...")
                fallback_face_detected = False
                try:
                    import cv2
                    cap = cv2.VideoCapture(video_path)
                    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
                    
                    frame_count = 0
                    faces_found = 0
                    # Scan up to the first 150 frames (approx 5 seconds) to find a face
                    while cap.isOpened() and frame_count < 150:
                        ret, frame = cap.read()
                        if not ret:
                            break
                        
                        # Process every 5th frame for speed
                        if frame_count % 5 == 0:
                            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                            faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))
                            if len(faces) > 0:
                                faces_found += 1
                                # If we see a face in at least 2 distinct frames, it's a real face
                                if faces_found >= 2:
                                    fallback_face_detected = True
                                    break
                        frame_count += 1
                    cap.release()
                    logger.info(f"OpenCV fallback face detection result: {fallback_face_detected}")
                except Exception as cv_e:
                    logger.error(f"OpenCV fallback failed: {cv_e}")
                    fallback_face_detected = True  # If OpenCV also fails, safely bypass check
                    
                return np.zeros((1, 713), dtype=np.float32), fallback_face_detected

    def extract_all(self, video_path: str, audio_path: str):
        """Runs Whisper, COVAREP, and OpenFace concurrently for massive speedup."""
        logger.info("Starting concurrent feature extraction...")
        
        with concurrent.futures.ThreadPoolExecutor(max_workers=3) as executor:
            future_text = executor.submit(self.process_text, audio_path)
            future_audio = executor.submit(self.process_audio, audio_path)
            future_visual = executor.submit(self.process_visual, video_path)
            
            t_feat, transcript, voice_detected = future_text.result()
            a_feat = future_audio.result()
            v_feat, face_detected = future_visual.result()
            
        logger.info("Concurrent extraction complete.")
        return t_feat, a_feat, v_feat, transcript, voice_detected, face_detected