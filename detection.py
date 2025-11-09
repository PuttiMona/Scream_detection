import os
import io
import numpy as np
import librosa
import tensorflow as tf
from datetime import datetime

# Path to the trained model
MODEL_PATH = os.path.join("scream_detector.keras")

# Load model at module import
try:
    model = tf.keras.models.load_model(MODEL_PATH)
    print(f"[detection] Model loaded from {MODEL_PATH}")
except Exception as e:
    print(f"[detection] Failed to load model: {e}")
    model = None


def extract_features(file_bytes, sr=None):
    """
    Convert raw audio bytes into features suitable for the model.
    By default: MFCC (40 dims) averaged across time.
    """
    try:
        audio, sr = librosa.load(io.BytesIO(file_bytes), sr=sr)
    except Exception:
        import tempfile
        with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp:
            tmp.write(file_bytes)
            tmp.flush()
            audio, sr = librosa.load(tmp.name, sr=sr)
            os.unlink(tmp.name)

    mfcc = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=40)
    mfcc_scaled = np.mean(mfcc.T, axis=0)
    return np.expand_dims(mfcc_scaled, axis=0)


def predict_scream(file_bytes):
    """
    Runs scream detection on given audio bytes.
    Returns: dict with prediction, score, timestamp
    """
    if model is None:
        raise RuntimeError("Model not loaded")

    features = extract_features(file_bytes)
    preds = model.predict(features)

    # Handle binary (sigmoid) or categorical (softmax) outputs
    if preds.ndim == 2 and preds.shape[1] == 2:
        score = float(preds[0][1])
        label = "scream" if np.argmax(preds, axis=1)[0] == 1 else "no_scream"
    else:
        score = float(preds[0])
        label = "scream" if score >= 0.5 else "no_scream"

    return {
        "label": label,
        "score": score,
        "timestamp": datetime.utcnow().isoformat()
    }
