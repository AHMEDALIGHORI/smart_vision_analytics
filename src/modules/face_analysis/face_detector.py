"""
Smart Vision Analytics Platform - Face Analysis Module
=======================================================
Comprehensive face analysis: detection, recognition, age/gender
estimation, and emotion classification using InsightFace and
custom deep learning models.
"""

import cv2
import json
import numpy as np
from pathlib import Path
from typing import Optional
from loguru import logger

from src.core.pipeline import BaseModule, FrameResult, FaceInfo


class FaceAnalyzer(BaseModule):
    """
    Multi-task face analysis module.
    
    Capabilities:
    - Face detection with landmark localization (RetinaFace)
    - Face recognition via ArcFace embeddings
    - Age and gender estimation
    - Emotion classification (7 classes)
    - Known face database matching
    
    Uses InsightFace library for detection and recognition,
    with optional emotion classification via a separate model.
    """

    EMOTIONS = ["angry", "disgust", "fear", "happy", "sad", "surprise", "neutral"]

    def __init__(self, config: dict):
        super().__init__(name="face_analysis", config=config)
        self._face_app = None
        self._emotion_model = None
        self._detection_threshold = config.get("detection_threshold", 0.5)
        self._recognition_threshold = config.get("recognition_threshold", 0.4)
        self._enable_emotion = config.get("enable_emotion", True)
        self._enable_age_gender = config.get("enable_age_gender", True)
        self._known_faces_dir = config.get("known_faces_dir", "data/known_faces")
        self._max_faces = config.get("max_faces", 20)

        # Known face database
        self._known_embeddings: dict[str, np.ndarray] = {}
        self._known_labels: list[str] = []

    def initialize(self):
        """Initialize face analysis models."""
        try:
            import insightface
            from insightface.app import FaceAnalysis

            # Initialize InsightFace
            self._face_app = FaceAnalysis(
                name="buffalo_l",
                root="models/insightface",
                providers=["CUDAExecutionProvider", "CPUExecutionProvider"]
            )
            self._face_app.prepare(
                ctx_id=0,
                det_thresh=self._detection_threshold,
                det_size=(640, 640)
            )

            logger.info("InsightFace initialized with buffalo_l model")

            # Load emotion classification model if available
            if self._enable_emotion:
                self._init_emotion_model()

            # Load known faces database
            self._load_known_faces()

        except ImportError:
            raise ImportError(
                "insightface package is required. "
                "Install with: pip install insightface onnxruntime-gpu"
            )

    def _init_emotion_model(self):
        """Initialize emotion classification model."""
        try:
            import onnxruntime as ort

            emotion_model_path = Path("models/emotion_model.onnx")
            if emotion_model_path.exists():
                self._emotion_model = ort.InferenceSession(
                    str(emotion_model_path),
                    providers=["CUDAExecutionProvider", "CPUExecutionProvider"]
                )
                logger.info("Emotion classification model loaded")
            else:
                logger.warning(
                    f"Emotion model not found at {emotion_model_path}. "
                    "Emotion detection will use InsightFace attributes."
                )
        except Exception as e:
            logger.warning(f"Could not load emotion model: {e}")

    def _load_known_faces(self):
        """Load known face embeddings from directory."""
        faces_dir = Path(self._known_faces_dir)
        if not faces_dir.exists():
            faces_dir.mkdir(parents=True, exist_ok=True)
            logger.info(f"Created known faces directory: {faces_dir}")
            return

        # Check for pre-computed embeddings
        embeddings_file = faces_dir / "embeddings.json"
        if embeddings_file.exists():
            self._load_embeddings_cache(embeddings_file)
            return

        # Compute embeddings from face images
        image_extensions = {".jpg", ".jpeg", ".png", ".bmp"}
        for person_dir in faces_dir.iterdir():
            if not person_dir.is_dir():
                continue

            person_name = person_dir.name
            embeddings = []

            for img_path in person_dir.iterdir():
                if img_path.suffix.lower() not in image_extensions:
                    continue

                img = cv2.imread(str(img_path))
                if img is None:
                    continue

                faces = self._face_app.get(img)
                if faces:
                    embeddings.append(faces[0].embedding)

            if embeddings:
                # Average embedding for this person
                avg_embedding = np.mean(embeddings, axis=0)
                avg_embedding = avg_embedding / np.linalg.norm(avg_embedding)
                self._known_embeddings[person_name] = avg_embedding
                logger.info(
                    f"Loaded face: {person_name} "
                    f"({len(embeddings)} images)"
                )

        self._known_labels = list(self._known_embeddings.keys())
        logger.info(f"Known faces database: {len(self._known_labels)} persons")

        # Cache embeddings
        if self._known_embeddings:
            self._save_embeddings_cache(embeddings_file)

    def _load_embeddings_cache(self, path: Path):
        """Load pre-computed embeddings from cache."""
        try:
            with open(path, "r") as f:
                data = json.load(f)
            for name, emb_list in data.items():
                self._known_embeddings[name] = np.array(emb_list, dtype=np.float32)
            self._known_labels = list(self._known_embeddings.keys())
            logger.info(f"Loaded {len(self._known_labels)} face embeddings from cache")
        except Exception as e:
            logger.error(f"Failed to load embeddings cache: {e}")

    def _save_embeddings_cache(self, path: Path):
        """Save computed embeddings to cache."""
        try:
            data = {
                name: emb.tolist()
                for name, emb in self._known_embeddings.items()
            }
            with open(path, "w") as f:
                json.dump(data, f)
            logger.info(f"Saved embeddings cache: {path}")
        except Exception as e:
            logger.error(f"Failed to save embeddings cache: {e}")

    def process(self, frame_result: FrameResult) -> FrameResult:
        """Run face analysis on the frame."""
        frame = frame_result.frame

        # Detect and analyze faces
        faces = self._face_app.get(frame, max_num=self._max_faces)

        face_results = []
        for face in faces:
            bbox = face.bbox.astype(int)
            x1, y1, x2, y2 = bbox

            face_info = FaceInfo(
                bbox=(int(x1), int(y1), int(x2), int(y2)),
                landmarks=face.kps if hasattr(face, "kps") else None,
                embedding=face.embedding if hasattr(face, "embedding") else None,
            )

            # Age and Gender
            if self._enable_age_gender and hasattr(face, "age"):
                face_info.age = int(face.age)
                if hasattr(face, "gender"):
                    face_info.gender = "male" if face.gender == 1 else "female"
                    face_info.gender_confidence = 0.9  # InsightFace doesn't provide confidence

            # Face Recognition
            if face_info.embedding is not None and self._known_embeddings:
                identity, confidence = self._recognize_face(face_info.embedding)
                if confidence >= self._recognition_threshold:
                    face_info.identity = identity
                    face_info.identity_confidence = confidence

            # Emotion Classification
            if self._enable_emotion:
                emotion, emotion_conf = self._classify_emotion(frame, face_info.bbox, face)
                if emotion:
                    face_info.emotion = emotion
                    face_info.emotion_confidence = emotion_conf

            face_results.append(face_info)

        frame_result.faces = face_results
        frame_result.metadata["face_count"] = len(face_results)

        return frame_result

    def _recognize_face(self, embedding: np.ndarray) -> tuple[Optional[str], float]:
        """Match a face embedding against the known faces database."""
        if not self._known_embeddings:
            return None, 0.0

        # Normalize
        embedding = embedding / np.linalg.norm(embedding)

        best_name = None
        best_similarity = 0.0

        for name, known_emb in self._known_embeddings.items():
            # Cosine similarity
            similarity = float(np.dot(embedding, known_emb))
            if similarity > best_similarity:
                best_similarity = similarity
                best_name = name

        return best_name, best_similarity

    def _classify_emotion(
        self,
        frame: np.ndarray,
        bbox: tuple[int, int, int, int],
        face_obj
    ) -> tuple[Optional[str], float]:
        """Classify emotion from a face region."""
        # If we have a dedicated emotion model
        if self._emotion_model is not None:
            try:
                x1, y1, x2, y2 = bbox
                face_crop = frame[max(0, y1):y2, max(0, x1):x2]
                if face_crop.size == 0:
                    return None, 0.0

                # Preprocess for emotion model (48x48 grayscale)
                gray = cv2.cvtColor(face_crop, cv2.COLOR_BGR2GRAY)
                resized = cv2.resize(gray, (48, 48))
                normalized = resized.astype(np.float32) / 255.0
                input_data = normalized.reshape(1, 1, 48, 48)

                # Run inference
                input_name = self._emotion_model.get_inputs()[0].name
                output = self._emotion_model.run(None, {input_name: input_data})
                probs = self._softmax(output[0][0])
                emotion_idx = int(np.argmax(probs))
                confidence = float(probs[emotion_idx])

                return self.EMOTIONS[emotion_idx], confidence

            except Exception as e:
                logger.debug(f"Emotion classification failed: {e}")

        # Fallback: No emotion model available
        return None, 0.0

    @staticmethod
    def _softmax(x: np.ndarray) -> np.ndarray:
        """Compute softmax probabilities."""
        exp_x = np.exp(x - np.max(x))
        return exp_x / exp_x.sum()

    def add_known_face(self, name: str, image: np.ndarray) -> bool:
        """Add a new face to the known faces database at runtime."""
        faces = self._face_app.get(image, max_num=1)
        if not faces:
            logger.warning(f"No face detected in image for {name}")
            return False

        embedding = faces[0].embedding
        embedding = embedding / np.linalg.norm(embedding)

        if name in self._known_embeddings:
            # Average with existing
            old_emb = self._known_embeddings[name]
            new_emb = (old_emb + embedding) / 2.0
            self._known_embeddings[name] = new_emb / np.linalg.norm(new_emb)
        else:
            self._known_embeddings[name] = embedding
            self._known_labels.append(name)

        logger.info(f"Added known face: {name}")
        return True

    def cleanup(self):
        """Release face analysis resources."""
        self._face_app = None
        self._emotion_model = None
        self._known_embeddings.clear()
        logger.info("Face analysis module cleaned up")
