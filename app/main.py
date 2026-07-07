import os
from dotenv import load_dotenv
load_dotenv()  # Load .env before anything else
import re
import pickle
import logging
import tempfile
import subprocess
import cv2
import numpy as np
import importlib 
import shutil     
import asyncio
from typing import Dict, Any

from fastapi import FastAPI, UploadFile, File, HTTPException, Form, WebSocket, WebSocketDisconnect
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from langchain_core.messages import HumanMessage
import tensorflow as tf
import keras
from keras.models import load_model
from keras.layers import Layer, Dense, MultiHeadAttention

from app.processor import MultimodalProcessor
from app.agent import build_agent
from app.auth_db import init_db, register_user, authenticate_user, save_chat_message, get_chat_history, cleanup_old_data

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# ==========================================
# 0. TensorFlow Memory Optimization (Prevents OOM Crashes)
# ==========================================
physical_devices = tf.config.list_physical_devices('GPU')
if physical_devices:
    try:
        for device in physical_devices:
            tf.config.experimental.set_memory_growth(device, True)
        logger.info("TensorFlow GPU memory growth enabled.")
    except RuntimeError as e:
        logger.error(f"Failed to set memory growth: {e}")

# ==========================================
# 1. Custom Keras 3 Objects & Monkeypatching
# ==========================================
original_dense_init = Dense.__init__
def patched_dense_init(self, *args, **kwargs):
    kwargs.pop("quantization_config", None)
    original_dense_init(self, *args, **kwargs)
Dense.__init__ = patched_dense_init

original_mha_init = MultiHeadAttention.__init__
def patched_mha_init(self, *args, **kwargs):
    kwargs.pop("seed", None)
    original_mha_init(self, *args, **kwargs)
MultiHeadAttention.__init__ = patched_mha_init

@keras.saving.register_keras_serializable(package="final_v1", name="StackL")
class _StackL(Layer):
    def __init__(self, axis=1, **kw): super().__init__(**kw); self.axis = axis
    def call(self, inputs): return tf.stack(inputs, axis=self.axis)
    def get_config(self): c = super().get_config(); c.update({"axis": self.axis}); return c

@keras.saving.register_keras_serializable(package="final_v1", name="MeanL")
class _MeanL(Layer):
    def __init__(self, axis=1, **kw): super().__init__(**kw); self.axis = axis
    def call(self, x): return tf.reduce_mean(x, axis=self.axis)
    def get_config(self): c = super().get_config(); c.update({"axis": self.axis}); return c

@keras.saving.register_keras_serializable(package="final_v1", name="ScaleOut")
class _ScaleOut(Layer):
    def __init__(self, scale=3.0, **kw): super().__init__(**kw); self.scale = scale
    def call(self, x): return x * self.scale
    def get_config(self): c = super().get_config(); c.update({"scale": self.scale}); return c

@keras.saving.register_keras_serializable(package="final_v1", name="weighted_mse")
def custom_weighted_mse(y_true, y_pred):
    return tf.reduce_mean(tf.square(y_true - y_pred))

CUSTOM_OBJ = {
    "StackLayer": _StackL, "StackL": _StackL, "final_v1>StackL": _StackL,
    "ReduceMeanLayer": _MeanL, "MeanL": _MeanL, "final_v1>MeanL": _MeanL,
    "ScaleOut": _ScaleOut, "ScaleOutput": _ScaleOut, "final_v1>ScaleOut": _ScaleOut,
    "weighted_mse": custom_weighted_mse
}

# ==========================================
# 2. FastAPI Initialization & Resource Loading
# ==========================================
app = FastAPI(title="Multimodal Stress Detection API")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
WORKSPACE_DIR = os.path.dirname(BASE_DIR)
# Map directly to the Docker mounted volume or fall back to local workspace models folder
MODELS_DIR = os.environ.get("MODELS_DIR", os.path.join(WORKSPACE_DIR, "models"))
MODEL_PATH = os.path.join(MODELS_DIR, "chfn_glove_final.keras")
SCALER_PATH = os.path.join(MODELS_DIR, "scaler_final.pkl")
GLOVE_PATH = os.path.join(MODELS_DIR, "glove.840B.300d.txt")
AGENT_DB_PATH = os.path.join(MODELS_DIR, "agent_threads.db")

model = None
scaler = None
processor = None
agent_app = None
webcam_detector = None


@app.on_event("startup")
async def startup_event():
    global model, scaler, processor, agent_app, webcam_detector
    logger.info("Initializing API resources...")
    
    init_db()
    cleanup_old_data()

    try:
        model = load_model(MODEL_PATH, custom_objects=CUSTOM_OBJ, compile=False)
        logger.info(f"Model loaded successfully from {MODEL_PATH}")
    except Exception as e:
        logger.error(f"Failed to load model: {e}")

    try:
        with open(SCALER_PATH, "rb") as f:
            scaler = pickle.load(f)
        logger.info(f"Scaler loaded successfully from {SCALER_PATH}")
    except Exception as e:
        logger.warning(f"Failed to load scaler: {e}")

    try:
        processor = MultimodalProcessor(glove_path=GLOVE_PATH)
        logger.info("MultimodalProcessor initialized successfully.")
    except Exception as e:
        logger.error(f"Failed to initialize processor: {e}")

    try:
        agent_app = build_agent(AGENT_DB_PATH)
        logger.info("LangGraph agent initialized successfully.")
    except Exception as e:
        logger.error(f"Failed to initialize agent: {e}")

    try:
        from app.inference import StressDetector
        webcam_detector = StressDetector(
            model_path=os.path.join(MODELS_DIR, "resnet_savedmodel"),
            config_path=os.path.join(MODELS_DIR, "config.json")
        )
        logger.info("Webcam StressDetector initialized for real-time processing.")
    except Exception as e:
        logger.error(f"Failed to initialize webcam detector: {e}")

def extract_audio(video_path: str, audio_path: str):
    logger.info(f"Extracting audio from {video_path} to {audio_path}")
    cmd = [
        "ffmpeg", "-y", "-i", video_path, 
        "-vn", "-acodec", "pcm_s16le", "-ar", "16000", "-ac", "1", 
        audio_path
    ]
    subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True)

# ==========================================
# 3. Lexical Guardrail & Clinical Math
# ==========================================
EMOTION_NAMES = ["Anger", "Fear", "Happy", "Sad", "Surprise", "Disgust"]

EMO_KEYWORDS = {
    "Happy":   ["happy","joy","joyful","great","wonderful","love","enjoy","fantastic","amazing","good","glad","pleased","excited","delighted","cheerful","thrilled","positive","fine","well","better","best","excellent","perfect"],
    "Anger":   ["angry","anger","mad","furious","frustrated","irritated","annoyed","rage","hate","terrible","awful","horrible","infuriating","outraged","upset","livid","aggressive"],
    "Sad":     ["sad","sadness","unhappy","depressed","miserable","bad","worse","worst","down","low","hopeless","heartbroken","disappointed","grief","cry","crying","tears","suffering","hurt","pain","loss","alone","lonely","helpless","despair"],
    "Fear":    ["scared","scary","fear","afraid","frightened","terrified","terrifies","terrifying","anxious","anxiety","worried","worry","nervous","panic","dread","unsafe","uneasy","horror","threat","danger","phobia"],
    "Surprise":["surprised","shocking","shocked","unexpected","unbelievable","incredible","astonishing","wow","amazed","sudden","never","unreal","extraordinary"],
    "Disgust": ["disgusting","disgusted","gross","nasty","revolting","sick","hate","unpleasant","repulsive","horrible","awful","yuck","appalling","vile","repelled"],
}

INTENSIFIERS = {"very":2.0, "extremely":2.5, "really":1.8, "so":1.5, "quite":1.3, "deeply":2.0, "absolutely":2.5, "totally":2.0, "completely":2.0, "feel":1.0, "feeling":1.0, "am":0.8, "im":0.8, "been":0.8, "incredibly":2.3, "terribly":2.0, "awfully":2.0, "super":1.7}
NEGATIONS = {"not","no","never","dont","cannot","cant","isnt","wasnt","nothing","neither","nor","hardly","barely"}
DIMINISHERS = {"little": 0.5, "bit": 0.5, "slightly": 0.6, "somewhat": 0.7, "kinda": 0.6, "kind": 0.6, "sorta": 0.6, "mildly": 0.6, "barely": 0.3}

RUSSELL_V = np.array([-0.60, -0.70,  0.80, -0.70,  0.40, -0.60], dtype=np.float32)
RUSSELL_A = np.array([ 0.80,  0.70,  0.40, -0.20,  0.70,  0.20], dtype=np.float32)
SCORE_MAX = 0.4443 

def detect_keywords(text: str) -> dict:
    text = text.lower()
    text = re.sub(r"won't", "wont", text)
    text = re.sub(r"can't", "cant", text)
    text = re.sub(r"n't", " not", text)
    text = re.sub(r"'m", " am", text)
    text = re.sub(r"kind of", "kinda", text)
    text = re.sub(r"sort of", "sorta", text)
    text = re.sub(r"a little", "little", text)
    text = re.sub(r"a bit", "bit", text)

    words = re.findall(r'\b\w+\b', text)
    scores = {e: 0.0 for e in EMOTION_NAMES}

    for i, word in enumerate(words):
        window = set(words[max(0, i-4): i])
        negated = bool(window & NEGATIONS)
        mult = 1.0

        for j in range(max(0, i-4), i):
            if words[j] in INTENSIFIERS:
                mult = max(mult, INTENSIFIERS[words[j]])
        for j in range(max(0, i-4), i):
            if words[j] in DIMINISHERS:
                mult *= DIMINISHERS[words[j]]

        for emo, kws in EMO_KEYWORDS.items():
            if word in kws:
                score = min(3.0, 1.0 * mult)
                if negated:
                    if emo in ["Sad", "Anger", "Fear", "Disgust"]:
                        scores["Happy"] += score * 0.4
                    else:
                        scores["Sad"] += score * 0.3
                else:
                    scores[emo] = min(3.0, scores[emo] + score)
    return scores

def blend_predictions(keras_preds: np.ndarray, text: str) -> np.ndarray:
    kw_scores = detect_keywords(text)
    kw_total  = sum(kw_scores.values())
    words_    = re.findall(r'\b\w+\b', text.lower())

    kw_conf = min(1.0, kw_total / max(len(words_), 1) * 5.0)
    kw_array = np.array([kw_scores[e] for e in EMOTION_NAMES], dtype=np.float32)
    kw_sum = kw_array.sum()

    if kw_sum > 0.01:
        neg_score = kw_scores["Fear"] + kw_scores["Sad"] + kw_scores["Anger"] + kw_scores["Disgust"]
        
        # Hard/Soft Crush to prevent visual modality hallucination
        if neg_score > 0.8:
            keras_preds[2] = 0.0 # Crush Happy
            keras_preds[4] = 0.0 # Crush Surprise
        elif neg_score > 0.3:
            keras_preds[2] *= 0.4 # Soft Crush
            
        kw_target = kw_array
        w_kw   = max(0.40, min(0.90, kw_conf * 0.90))
        w_nn   = 1.0 - w_kw
        result = w_nn * keras_preds + w_kw * kw_target
    else:
        result = keras_preds.copy()

    return np.clip(result, 0.0, 3.0)

def compute_wellbeing(pred: np.ndarray, transcript: str) -> dict:
    pred_c = np.clip(pred, 0.0, 3.0)
    
    # 1. Soft Volume Dampener (Gently scales down low-intensity emotions)
    # For a neutral video with low scores, this suppresses false alarms.
    volume_dampener = float(np.clip((pred_c.sum() + 1.0) / 2.0, 0.5, 1.0))
    
    # 2. Russell's Circumplex (Direction)
    norm   = pred_c / 3.0
    w      = norm / (norm.sum() + 1e-6)

    V = float((w * RUSSELL_V).sum())
    A = float((w * RUSSELL_A).sum())

    # 3. Acute Stress with Soft Dampener
    raw_stress   = float(np.clip(A * (1 - V) / 2, 0.0, 1.0))
    acute_stress = float(np.clip(raw_stress / SCORE_MAX, 0.0, 1.0))
    acute_stress *= volume_dampener # Applies the dampener to the stress score

    # 4. Psych Distress with Baseline Neutrality
    neg_idx = [EMOTION_NAMES.index(e) for e in ["Anger","Fear","Sad","Disgust"]]
    pos_idx = [EMOTION_NAMES.index("Happy")]

    neg_sum = float(pred_c[neg_idx].sum())
    pos_sum = float(pred_c[pos_idx].sum())
    
    # Added 0.3 as a "Neutral State" cushion so the ratio doesn't panic on background noise
    psych_distress = float(np.clip(neg_sum / (neg_sum + pos_sum + 0.3) * 1.3, 0.0, 1.0))

    # 5. Final Calculation
    overall = float(max(acute_stress, psych_distress * 0.8))
    
    # Adjusted classification thresholds slightly for standard clinical mapping
    classification = "Severe" if overall >= 0.70 else "Moderate" if overall >= 0.40 else "Low"

    return {
        "status": "success",
        "wellbeing_score": round(overall, 3),
        "classification": classification,
        "acute_stress": round(acute_stress, 3),
        "psych_distress": round(psych_distress, 3),
        "valence": round(V, 3),
        "arousal": round(A, 3),
        "transcript": transcript,
        "emotions": {EMOTION_NAMES[i]: round(float(pred_c[i]), 3) for i in range(6)}
    }

# ==========================================
# 4. API Endpoints
# ==========================================
@app.get("/")
def read_root():
    """Serves the main Single Page Application index.html page."""
    from fastapi.responses import FileResponse
    index_path = os.path.join(BASE_DIR, "static", "index.html")
    if os.path.exists(index_path):
        return FileResponse(index_path)
    raise HTTPException(status_code=404, detail="Frontend index.html not found.")

@app.get("/index.css")
def read_css():
    """Fallback endpoint for cached index.css requests at the root level."""
    from fastapi.responses import FileResponse
    css_path = os.path.join(BASE_DIR, "static", "index.css")
    if os.path.exists(css_path):
        return FileResponse(css_path)
    raise HTTPException(status_code=404, detail="index.css not found")

@app.get("/app.js")
def read_js():
    """Fallback endpoint for cached app.js requests at the root level."""
    from fastapi.responses import FileResponse
    js_path = os.path.join(BASE_DIR, "static", "app.js")
    if os.path.exists(js_path):
        return FileResponse(js_path)
    raise HTTPException(status_code=404, detail="app.js not found")

@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "model_loaded": model is not None,
        "scaler_loaded": scaler is not None,
        "processor_loaded": processor is not None,
        "agent_ready": agent_app is not None
    }

# Changed from async def to def to prevent blocking the event loop during heavy CPU processing
@app.post("/predict")
def predict(
    file: UploadFile = File(...),
    user_name: str = Form("User"),
    user_email: str = Form("user@example.com")
):
    if not model or not processor:
        raise HTTPException(status_code=503, detail="API resources not fully initialized.")

    with tempfile.TemporaryDirectory() as tmpdir:
        video_path = os.path.join(tmpdir, file.filename)
        audio_path = os.path.join(tmpdir, "extracted_audio.wav")
        
        # Read synchronously since the endpoint is no longer async
        with open(video_path, "wb") as f:
            f.write(file.file.read())
            
        try:
            extract_audio(video_path, audio_path)
            
            # Extract Features & Transcript Concurrently
            t_feat, a_feat, v_feat, transcript, voice_detected, face_detected = processor.extract_all(video_path, audio_path)
            
            missing = []
            if not face_detected:
                missing.append("face")
            if not voice_detected:
                missing.append("voice")
                
            if missing:
                error_msg = f"Prediction aborted: No {' or '.join(missing)} detected in the video."
                logger.warning(error_msg)
                return {"error": True, "message": error_msg}
            
            # Apply Scaler to Audio and Visual ONLY
            if scaler:
                logger.info("Applying ModalityScaler to Audio & Visual features...")
                if isinstance(scaler, dict) and "audio" in scaler:
                    a_feat = scaler["audio"].transform(a_feat)
                    v_feat = scaler["visual"].transform(v_feat)
                elif hasattr(scaler, "transform"):
                    # Standard combined scaler fallback
                    concat_av = np.concatenate([a_feat, v_feat], axis=1)
                    scaled_av = scaler.transform(concat_av)
                    a_feat, v_feat = scaled_av[:, :74], scaled_av[:, 74:]
                
            # Model Inference
            logger.info(f"Verified Text Shape: {t_feat.shape}")
            logger.info(f"Verified Audio Shape: {a_feat.shape}")
            logger.info(f"Verified Visual Shape: {v_feat.shape}")
            logger.info("Executing forward pass on Keras model...")
            inputs = [t_feat, a_feat, v_feat] 
            preds = model.predict(inputs)
            
            # Unpack dictionary if the Keras model has multiple output heads
            keras_out = (preds["main"] if isinstance(preds, dict) else preds)[0]
            
            # Post-Processing
            logger.info("Applying Lexical Guardrails and Circumplex Math...")
            final_out = blend_predictions(keras_out, transcript)
            results = compute_wellbeing(final_out, transcript)
            
            # ==========================================
            # Run LangGraph Agent
            # ==========================================
            logger.info(f"Invoking LangGraph agent for {user_email} (stress={results['wellbeing_score']})...")
            initial_state = {
                "messages": [HumanMessage(content=f"My name is {user_name}. Here is my assessment.")],
                "stress_score": results["wellbeing_score"],
                "emotions": results["emotions"],
                "transcript": results["transcript"],
                "user_name": user_name,
                "user_email": user_email,
                "current_step": "start"
            }
            config = {"configurable": {"thread_id": user_email}}
            
            try:
                agent_result = agent_app.invoke(initial_state, config=config)
                agent_reply = agent_result["messages"][-1].content
                results["agent_message"] = agent_reply
                results["agent_step"] = agent_result["current_step"]
                logger.info(f"Agent responded with step: {agent_result['current_step']}")
                
                # Save to Chat History for RAG context
                user_context = f"I just completed a stress assessment. My stress score is {results['wellbeing_score']}. Please provide some initial thoughts."
                save_chat_message(user_email, "user", user_context)
                save_chat_message(user_email, "ai", agent_reply)
            except Exception as agent_err:
                logger.error(f"Agent failed: {agent_err}", exc_info=True)
                results["agent_message"] = "I'm here to support you. Please take care."
                results["agent_step"] = "agent_error"
            
            return results

        except Exception as e:
            logger.error(f"Inference pipeline failed: {e}", exc_info=True)
            raise HTTPException(status_code=500, detail=str(e))

# ==========================================
# 4.5. Webcam Real-time Endpoints
# ==========================================
@app.get("/video_feed")
def video_feed():
    if not webcam_detector:
        raise HTTPException(status_code=503, detail="Webcam detector not initialized.")
    
    def frame_generator():
        import time
        while True:
            jpeg = webcam_detector.get_jpeg()
            if jpeg is None:
                time.sleep(0.03)
                continue
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n'
                   + jpeg + b'\r\n')
            time.sleep(0.033)

    from fastapi.responses import StreamingResponse
    return StreamingResponse(
        frame_generator(),
        media_type='multipart/x-mixed-replace; boundary=frame'
    )

@app.get("/stress_data")
def stress_data():
    if not webcam_detector:
        raise HTTPException(status_code=503, detail="Webcam detector not initialized.")
    from fastapi.responses import JSONResponse
    return JSONResponse(webcam_detector.get_state())

@app.get("/reset")
def reset_calibration():
    if not webcam_detector:
        raise HTTPException(status_code=503, detail="Webcam detector not initialized.")
    webcam_detector.scorer.reset_calibration()
    from fastapi.responses import JSONResponse
    return JSONResponse({'status': 'calibration reset'})




# ==========================================
# 6. Live Video Streaming (WebSocket)
# ==========================================

# In-memory store: session_id → list of per-chunk results
session_store: Dict[str, list] = {}

# Serve the frontend UI
static_dir = os.path.join(BASE_DIR, "static")
app.mount("/static", StaticFiles(directory=static_dir), name="static")

def process_chunk(chunk_path: str) -> dict:
    """Runs the full ML pipeline on a single video chunk. Thread-safe."""
    try:
        with tempfile.TemporaryDirectory() as tmpdir:
            audio_path = os.path.join(tmpdir, "audio.wav")
            extract_audio(chunk_path, audio_path)
            t_feat, a_feat, v_feat, transcript, voice_detected, face_detected = processor.extract_all(chunk_path, audio_path)

            missing = []
            if not face_detected:
                missing.append("face")
            if not voice_detected:
                missing.append("voice")
            if missing:
                return {"error": f"No {' or '.join(missing)} detected in chunk."}

            if scaler:
                if isinstance(scaler, dict) and "audio" in scaler:
                    a_feat = scaler["audio"].transform(a_feat)
                    v_feat = scaler["visual"].transform(v_feat)
                elif hasattr(scaler, "transform"):
                    concat_av = np.concatenate([a_feat, v_feat], axis=1)
                    scaled_av = scaler.transform(concat_av)
                    a_feat, v_feat = scaled_av[:, :74], scaled_av[:, 74:]

            preds = model.predict([t_feat, a_feat, v_feat])
            keras_out = (preds["main"] if isinstance(preds, dict) else preds)[0]
            final_out = blend_predictions(keras_out, transcript)
            return compute_wellbeing(final_out, transcript)
    except Exception as e:
        logger.error(f"Chunk processing failed: {e}", exc_info=True)
        return {"error": str(e)}
    finally:
        # Clean up the temp chunk file
        try:
            os.remove(chunk_path)
        except Exception:
            pass


@app.websocket("/ws/stream/{session_id}")
async def stream_predict(websocket: WebSocket, session_id: str):
    """
    Receives 10-second video chunks from the browser via WebSocket.
    Runs the ML pipeline on each chunk and streams results back in real time.
    """
    if not model or not processor:
        await websocket.close(code=1013)  # Try again later
        return

    await websocket.accept()
    chunk_results = []
    logger.info(f"WebSocket session started: {session_id}")

    try:
        while True:
            # Receive raw video bytes from the browser
            data = await websocket.receive_bytes()

            # Write to a temp file (WebM format from MediaRecorder)
            with tempfile.NamedTemporaryFile(suffix=".webm", delete=False) as f:
                f.write(data)
                chunk_path = f.name

            # Run ML pipeline in thread pool (non-blocking)
            loop = asyncio.get_event_loop()
            result = await loop.run_in_executor(None, process_chunk, chunk_path)

            chunk_results.append(result)
            logger.info(f"Chunk processed for session {session_id}: score={result.get('wellbeing_score', 'N/A')}")

            # Stream result back to browser immediately
            await websocket.send_json(result)

    except WebSocketDisconnect:
        logger.info(f"WebSocket disconnected: {session_id} ({len(chunk_results)} chunks processed)")
        session_store[session_id] = chunk_results


@app.websocket("/ws/webcam")
async def ws_webcam(websocket: WebSocket):
    """
    Receives raw JPEG frames from the browser via WebSocket, runs face detection,
    and returns annotated frame bytes and real-time stress metrics.
    """
    if not webcam_detector:
        await websocket.close(code=1013)
        return

    await websocket.accept()
    logger.info("Webcam WebSocket connection established.")

    try:
        while True:
            # Receive binary JPEG frame bytes
            data = await websocket.receive_bytes()
            
            # Decode to OpenCV image
            nparr = np.frombuffer(data, np.uint8)
            frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
            
            if frame is not None:
                # Process the frame frame-by-frame
                annotated, level, score = webcam_detector.process_frame(frame)
                
                # Encode back to JPEG
                ok, buf = cv2.imencode('.jpg', annotated, [cv2.IMWRITE_JPEG_QUALITY, 80])
                if ok:
                    import base64
                    encoded_img = base64.b64encode(buf).decode('utf-8')
                    await websocket.send_json({
                        "image": f"data:image/jpeg;base64,{encoded_img}",
                        "level": level,
                        "score": score,
                        "frame_count": webcam_detector.frame_count,
                        "emotion_counts": webcam_detector.emotion_counts
                    })
    except WebSocketDisconnect:
        logger.info("Webcam WebSocket disconnected.")
    except Exception as e:
        logger.error(f"Webcam WebSocket error: {e}", exc_info=True)


class SessionEndRequest(BaseModel):
    session_id: str
    user_name: str
    user_email: str


@app.post("/session/end")
def session_end(req: SessionEndRequest):
    """
    Called when the user stops recording.
    Aggregates all chunk results and runs the LangGraph agent.
    """
    chunks = session_store.pop(req.session_id, [])

    # Filter out any errored chunks
    valid_chunks = [c for c in chunks if "wellbeing_score" in c]

    if not valid_chunks:
        raise HTTPException(
            status_code=404,
            detail="No valid session data found. Please record a longer video."
        )

    # Average scores across all chunks
    avg_score = sum(c["wellbeing_score"] for c in valid_chunks) / len(valid_chunks)
    avg_emotions = {
        k: round(sum(c["emotions"][k] for c in valid_chunks) / len(valid_chunks), 3)
        for k in valid_chunks[0]["emotions"]
    }
    avg_valence = sum(c.get("valence", 0) for c in valid_chunks) / len(valid_chunks)
    avg_arousal = sum(c.get("arousal", 0) for c in valid_chunks) / len(valid_chunks)
    last_transcript = valid_chunks[-1].get("transcript", "")
    classification = "Severe" if avg_score >= 0.70 else "Moderate" if avg_score >= 0.40 else "Low"

    logger.info(f"Session {req.session_id} ended: avg_score={avg_score:.3f}, chunks={len(valid_chunks)}")

    # Build aggregated result
    aggregated = {
        "wellbeing_score": round(avg_score, 3),
        "classification": classification,
        "emotions": avg_emotions,
        "valence": round(avg_valence, 3),
        "arousal": round(avg_arousal, 3),
        "transcript": last_transcript,
        "chunks_processed": len(valid_chunks)
    }

    # Run LangGraph agent
    if agent_app:
        try:
            initial_state = {
                "messages": [HumanMessage(content=f"My name is {req.user_name}. Here is my live session assessment.")],
                "stress_score": avg_score,
                "emotions": avg_emotions,
                "transcript": last_transcript,
                "user_name": req.user_name,
                "user_email": req.user_email,
                "current_step": "start"
            }
            config = {"configurable": {"thread_id": req.user_email}}
            agent_result = agent_app.invoke(initial_state, config=config)
            agent_reply = agent_result["messages"][-1].content
            aggregated["agent_message"] = agent_reply
            aggregated["agent_step"] = agent_result["current_step"]
            
            # Save to Chat History for RAG context
            user_context = f"I just completed a live webcam assessment. My stress score is {avg_score:.3f}. Please provide some initial thoughts."
            save_chat_message(req.user_email, "user", user_context)
            save_chat_message(req.user_email, "ai", agent_reply)
        except Exception as agent_err:
            logger.error(f"Agent failed in session/end: {agent_err}", exc_info=True)
            aggregated["agent_message"] = "I'm here to support you. Please take care."
            aggregated["agent_step"] = "agent_error"

    return {"status": "success", **aggregated}


# ==========================================
# 7. Standalone Mental Health Q&A (RAG)
# ==========================================
# Completely independent from /predict.
# Uses FAISS vector store built by ingest.py.
# Has its own Ollama LLM instance.

from langchain_ollama import OllamaEmbeddings
from langchain_community.vectorstores import FAISS as FAISSStore

VECTOR_STORE_PATH = os.getenv("VECTOR_STORE_PATH", os.path.join(MODELS_DIR, "vector_store"))

_qa_vector_store = None
_qa_llm = None

def get_qa_vector_store():
    """Lazy-loads the FAISS vector store for Q&A (separate from agent)."""
    global _qa_vector_store
    if _qa_vector_store is not None:
        return _qa_vector_store
    if not os.path.exists(VECTOR_STORE_PATH):
        return None
    try:
        embeddings = OllamaEmbeddings(
            model="mxbai-embed-large:latest",
            base_url=os.getenv("OLLAMA_HOST", "http://host.docker.internal:11434")
        )
        _qa_vector_store = FAISSStore.load_local(
            VECTOR_STORE_PATH, embeddings,
            allow_dangerous_deserialization=True
        )
        logger.info(f"Q&A vector store loaded ({_qa_vector_store.index.ntotal} vectors)")
    except Exception as e:
        logger.error(f"Q&A vector store load failed: {e}")
    return _qa_vector_store

def get_qa_llm():
    """Lazy-loads a separate Gemini LLM instance for Q&A."""
    global _qa_llm
    if _qa_llm is None:
        from langchain_google_genai import ChatGoogleGenerativeAI
        _qa_llm = ChatGoogleGenerativeAI(
            model=os.getenv("GEMINI_MODEL", "gemini-2.5-flash"),
            google_api_key=os.getenv("GEMINI_API_KEY"),
            temperature=0.5,
        )
    return _qa_llm



QA_SYSTEM_PROMPT = """\
You are a licensed, expert, and compassionate AI Psychologist. 
Your role is STRICTLY to act as an AI Psychologist and only discuss topics directly related to psychology, mental health, stress, anxiety, coping strategies, and psychological well-being.

Strict Scope Guardrails:
1. If the user's input or question is NOT related to psychology, mental health, emotional well-being, or stress, you MUST politely refuse to answer, stating that your expertise is strictly limited to psychology and mental health companion support. Do not answer general knowledge, coding, math, or other unrelated questions under any circumstances.
2. Rely ONLY on the Retrieved Context below to answer psychology-related questions. If the context does not contain relevant information to address the user's query, say so clearly and empathetically, and guide them back to topics covered in their assessment. Do not make up facts or hallucinate any clinical guidelines.
3. Do NOT diagnose, prescribe, or claim to treat any medical condition.
4. STRICTLY keep the response short and quick (2-3 sentences maximum).
5. STRICTLY DO NOT use any markdown formatting, asterisks (*), bolding (**), or list bullets. Use plain text paragraphs only.
6. You are NOT a replacement for a licensed mental health professional.

Retrieved Context:
{context}
"""


class AuthRequest(BaseModel):
    email: str
    password: str

@app.post("/api/register")
def register(req: AuthRequest):
    success = register_user(req.email, req.password)
    if not success:
        raise HTTPException(status_code=400, detail="User already exists")
    return {"status": "success"}

@app.post("/api/login")
def login(req: AuthRequest):
    success = authenticate_user(req.email, req.password)
    if not success:
        raise HTTPException(status_code=401, detail="Invalid credentials")
    return {"status": "success"}

@app.get("/api/chat_history/{email}")
def history(email: str):
    return {"history": get_chat_history(email)}

@app.post("/transcribe")
def transcribe_audio_endpoint(file: UploadFile = File(...)):
    """Transcribes an uploaded voice message (audio file) using Faster-Whisper."""
    if not processor or not processor.whisper_model:
        raise HTTPException(status_code=503, detail="Speech-to-text resource is offline.")
    
    with tempfile.TemporaryDirectory() as tmpdir:
        audio_path = os.path.join(tmpdir, file.filename)
        with open(audio_path, "wb") as f:
            f.write(file.file.read())
            
        try:
            # Transcribe audio using faster-whisper
            segments, _ = processor.whisper_model.transcribe(audio_path, beam_size=5)
            text = " ".join([segment.text for segment in segments]).strip()
            logger.info(f"Voice message transcribed: {text}")
            return {"status": "success", "transcript": text}
        except Exception as e:
            logger.error(f"Voice message transcription failed: {e}", exc_info=True)
            raise HTTPException(status_code=500, detail=str(e))


class QARequest(BaseModel):
    user_email: str
    question: str

def detects_self_harm(text: str) -> bool:
    phrases = [
        "suicide", "suicidal", 
        "kill myself", "killing myself", "kill me", "killing me",
        "harm myself", "harming myself", "harm me", "harming me",
        "hurt myself", "hurting myself", "hurt me", "hurting me",
        "end my life", "ending my life", "end life", "ending life",
        "cut myself", "cutting myself",
        "hang myself", "hanging myself",
        "overdose", "overdosing",
        "want to die", "wanting to die", "wanna die",
        "better off dead", "don't want to live", "dont want to live",
        "no reason to live", "no point in living"
    ]
    text_lower = text.lower()
    return any(phrase in text_lower for phrase in phrases)



from fastapi.responses import StreamingResponse
import json

@app.post("/qa")
async def mental_health_qa(req: QARequest):
    """
    Standalone Mental Health Q&A endpoint with Streaming.
    Retrieves relevant clinical context from the FAISS vector store
    and streams answers using a local Ollama LLM.
    """
    from langchain_core.messages import HumanMessage, SystemMessage, AIMessage

    if detects_self_harm(req.question):
        save_chat_message(req.user_email, "user", req.question)
        msg = "You urgently need a psychiatrist. Call marham.com at 03111222398 to book an appointment to any of the nearby psychiatrists."
        save_chat_message(req.user_email, "ai", msg)
        
        async def generate_crisis():
            yield json.dumps({"type": "metadata", "sources": [], "rag_used": False}) + "\n"
            yield json.dumps({"type": "chunk", "text": msg}) + "\n"
            
        return StreamingResponse(generate_crisis(), media_type="application/x-ndjson")

    vs = get_qa_vector_store()
    qa_llm = get_qa_llm()

    # Retrieve conversational history before adding the new message
    history_list = get_chat_history(req.user_email)[-8:]

    # ── Retrieve context ──────────────────────────────────────────────────────
    context_text = ""
    sources = []
    rag_used = False

    if vs:
        try:
            docs = vs.similarity_search(req.question, k=3)
            if docs:
                context_text = "\n\n---\n\n".join(d.page_content for d in docs)
                sources = list({d.metadata.get("source", "unknown") for d in docs})
                rag_used = True
        except Exception as e:
            logger.warning(f"Q&A retrieval failed: {e}")

    if not context_text:
        context_text = (
            "No specific clinical documents were found for this question. "
            "Provide a general, evidence-based, and empathetic response about mental wellness."
        )

    save_chat_message(req.user_email, "user", req.question)

    # Initialize messages list with system prompt
    messages = [
        SystemMessage(content=QA_SYSTEM_PROMPT.format(context=context_text))
    ]
    
    # Append past conversation history chunks to maintain context
    for msg in history_list:
        if msg["role"] == "user":
            messages.append(HumanMessage(content=msg["content"]))
        elif msg["role"] == "ai":
            messages.append(AIMessage(content=msg["content"]))
            
    # Append the new user question
    messages.append(HumanMessage(content=req.question))

    async def generate():
        full_response = ""
        # Send initial metadata
        yield json.dumps({"type": "metadata", "sources": sources, "rag_used": rag_used}) + "\n"
        
        try:
            async for chunk in qa_llm.astream(messages):
                full_response += chunk.content
                yield json.dumps({"type": "chunk", "text": chunk.content}) + "\n"
        except Exception as e:
            logger.error(f"Stream error: {e}", exc_info=True)
            yield json.dumps({"type": "error", "message": "Stream failed"}) + "\n"
            
        save_chat_message(req.user_email, "ai", full_response.strip())

    return StreamingResponse(generate(), media_type="application/x-ndjson")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)

# docker rm -f stress-api-container
# docker build -t stress-inference-api .
# docker run --name stress-api-container -p 8000:8000 -v "${PWD}/models:/app/models" -v "${PWD}/app:/app/app" stress-inference-api