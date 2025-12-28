import cv2
from deepface import DeepFace
from typing import Dict, Optional
import numpy as np

def identificar_emocao(face_roi: np.ndarray) -> Dict[str, any]:
    """
    Identifica a emoção em uma região de rosto
    
    Args:
        face_roi: Região do rosto extraída do frame
        
    Returns:
        Dicionário com emoção dominante e score
    """
    try:
        emotion_analysis = DeepFace.analyze(
            face_roi,
            actions=['emotion'],
            enforce_detection=False,
            silent=True
        )
        
        if isinstance(emotion_analysis, list):
            emotion_analysis = emotion_analysis[0]
        
        emotion = emotion_analysis['dominant_emotion']
        emotion_score = emotion_analysis['emotion'][emotion]
        
        return {
            'emotion': emotion,
            'score': emotion_score
        }
    
    except:
        return {
            'emotion': 'neutral',
            'score': 0
        }

def desenhar_rosto_com_emocao(frame: np.ndarray, rosto: Dict[str, float], emocao: Dict[str, any], 
                               width: int, height: int, face_id: Optional[int] = None) -> np.ndarray:
    """
    Desenha o retângulo do rosto e a emoção no frame
    
    Args:
        frame: Frame do vídeo
        rosto: Dicionário com dados do rosto (x, y, w, h, confidence)
        emocao: Dicionário com emoção e score
        width: Largura do frame
        height: Altura do frame
        face_id: ID do rosto (opcional)
        
    Returns:
        Frame com as anotações desenhadas
    """
    # Cores para diferentes emoções
    emotion_colors = {
        'angry': (0, 0, 255),      # Vermelho
        'disgust': (0, 255, 255),  # Amarelo
        'fear': (255, 0, 255),     # Magenta
        'happy': (0, 255, 0),      # Verde
        'sad': (255, 0, 0),        # Azul
        'surprise': (255, 255, 0), # Ciano
        'neutral': (255, 255, 255) # Branco
    }
    
    # Tradução das emoções
    emotion_pt = {
        'angry': 'Raiva',
        'disgust': 'Nojo',
        'fear': 'Medo',
        'happy': 'Feliz',
        'sad': 'Triste',
        'surprise': 'Surpresa',
        'neutral': 'Neutro'
    }
    
    # Coordenadas do rosto
    x = max(0, rosto['x'])
    y = max(0, rosto['y'])
    x2 = min(width, rosto['x'] + rosto['w'])
    y2 = min(height, rosto['y'] + rosto['h'])
    
    # Cor baseada na emoção
    color = emotion_colors.get(emocao['emotion'], (0, 255, 0))
    
    # Desenha retângulo
    cv2.rectangle(frame, (x, y), (x2, y2), color, 2)
    
    # Adiciona ID da pessoa se disponível
    texto_id = f"Pessoa_{face_id + 1}" if face_id is not None else "Face"
    cv2.putText(frame, texto_id, (x + 10, y + 20),
               cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
    
    # Adiciona texto com confiança do rosto
    texto_face = f"Conf: {rosto['confidence']:.2f}"
    cv2.putText(frame, texto_face, (x + 10, y + 40),
               cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
    
    # Adiciona emoção
    emocao_texto = f"{emotion_pt.get(emocao['emotion'], emocao['emotion'])}: {emocao['score']:.1f}%"
    cv2.putText(frame, emocao_texto, (x + 10, y + 60),
               cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
    
    return frame
