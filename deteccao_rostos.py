from deepface import DeepFace
from typing import List, Dict
import numpy as np


def detectar_rostos(
    frame: np.ndarray, backend: str = "opencv", minimal_confidence: float = 0.0
) -> List[Dict[str, float]]:
    """
    Detecta rostos em um frame

    Args:
        frame: Frame do vídeo
        backend: Backend de detecção
        minimal_confidence: Confiança mínima

    Returns:
        Lista de rostos detectados com suas coordenadas e confiança
    """
    try:
        faces = DeepFace.extract_faces(
            frame, detector_backend=backend, enforce_detection=False, align=False
        )

        rostos_detectados = []
        for face in faces:
            if face["confidence"] > minimal_confidence:
                facial_area = face["facial_area"]
                rostos_detectados.append(
                    {
                        "x": facial_area["x"],
                        "y": facial_area["y"],
                        "w": facial_area["w"],
                        "h": facial_area["h"],
                        "confidence": face["confidence"],
                    }
                )

        return rostos_detectados

    except Exception as e:
        return []
