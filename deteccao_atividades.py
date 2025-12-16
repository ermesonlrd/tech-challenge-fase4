import cv2
from typing import List, Dict
import numpy as np
from ultralytics import YOLO

def detectar_poses(frame: np.ndarray, model: YOLO, minimal_confidence: float = 0.0) -> List[Dict[str, any]]:
    """
    Detecta poses humanas usando YOLO
    
    Args:
        frame: Frame do vídeo
        model: Modelo YOLO de pose
        minimal_confidence: Confiança mínima
        
    Returns:
        Lista de poses detectadas com keypoints
    """
    try:
        results = model(frame, verbose=False)
        poses_detectadas = []
        
        for result in results:
            if result.keypoints is not None:
                keypoints = result.keypoints.data.cpu().numpy()
                
                for kp in keypoints:
                    # kp tem shape (17, 3) - 17 keypoints com (x, y, confidence)
                    if len(kp) > 0:
                        # Calcula confiança média dos keypoints visíveis
                        visible_kp = kp[kp[:, 2] > minimal_confidence]
                        if len(visible_kp) > 0:
                            avg_confidence = visible_kp[:, 2].mean()
                            poses_detectadas.append({
                                'keypoints': kp,
                                'confidence': avg_confidence
                            })
        
        return poses_detectadas
    
    except Exception as e:
        return []


def desenhar_poses(frame: np.ndarray, poses: List[Dict[str, any]], minimal_confidence: float = 0.5) -> np.ndarray:
    """
    Desenha os keypoints e esqueleto das poses no frame
    
    Args:
        frame: Frame do vídeo
        poses: Lista de poses detectadas
        minimal_confidence: Confiança mínima para desenhar keypoints
        
    Returns:
        Frame com as poses desenhadas
    """
    # Definição das conexões do esqueleto (COCO format)
    skeleton = [
        [16, 14], [14, 12], [17, 15], [15, 13], [12, 13],  # Cabeça e ombros
        [6, 12], [7, 13], [6, 7],  # Tronco
        [6, 8], [8, 10], [7, 9], [9, 11],  # Braços
        [12, 14], [14, 16], [13, 15], [15, 17]  # Pernas
    ]
    
    # Cores para diferentes partes do corpo
    colors = [
        (255, 0, 0), (255, 85, 0), (255, 170, 0), (255, 255, 0),
        (170, 255, 0), (85, 255, 0), (0, 255, 0), (0, 255, 85),
        (0, 255, 170), (0, 255, 255), (0, 170, 255), (0, 85, 255),
        (0, 0, 255), (85, 0, 255), (170, 0, 255), (255, 0, 255)
    ]
    
    for pose in poses:
        keypoints = pose['keypoints']
        
        # Desenha as conexões (esqueleto)
        for i, connection in enumerate(skeleton):
            pt1_idx, pt2_idx = connection[0] - 1, connection[1] - 1
            
            if pt1_idx < len(keypoints) and pt2_idx < len(keypoints):
                pt1 = keypoints[pt1_idx]
                pt2 = keypoints[pt2_idx]
                
                # Verifica se ambos os pontos são visíveis
                if pt1[2] > minimal_confidence and pt2[2] > minimal_confidence:
                    pt1_coord = (int(pt1[0]), int(pt1[1]))
                    pt2_coord = (int(pt2[0]), int(pt2[1]))
                    color = colors[i % len(colors)]
                    cv2.line(frame, pt1_coord, pt2_coord, color, 2)
        
        # Desenha os keypoints
        for i, kp in enumerate(keypoints):
            if kp[2] > minimal_confidence:  # Se o keypoint é visível
                x, y = int(kp[0]), int(kp[1])
                color = colors[i % len(colors)]
                cv2.circle(frame, (x, y), 4, color, -1)
                cv2.circle(frame, (x, y), 5, (255, 255, 255), 1)
    
    return frame


def classificar_acao(keypoints: np.ndarray, minimal_confidence: float = 0.0) -> str:
    """
    Classifica a ação da pessoa baseada nos keypoints
    
    Args:
        keypoints: Array de keypoints (17, 3) com (x, y, confidence)
        minimal_confidence: Confiança mínima para considerar keypoint
        
    Returns:
        String com a ação detectada
        
    Keypoints COCO (índices):
    0: nariz, 1-2: olhos, 3-4: orelhas
    5-6: ombros, 7-8: cotovelos, 9-10: pulsos
    11-12: quadris, 13-14: joelhos, 15-16: tornozelos
    """
    # Extrai keypoints principais
    nose = keypoints[0]
    left_eye = keypoints[1]
    right_eye = keypoints[2]
    left_shoulder = keypoints[5]
    right_shoulder = keypoints[6]
    left_elbow = keypoints[7]
    right_elbow = keypoints[8]
    left_wrist = keypoints[9]
    right_wrist = keypoints[10]
    left_hip = keypoints[11]
    right_hip = keypoints[12]
    left_knee = keypoints[13]
    right_knee = keypoints[14]
    left_ankle = keypoints[15]
    right_ankle = keypoints[16]
    
    # Verifica keypoints visíveis
    def is_visible(kp):
        return kp[2] > minimal_confidence
    
    # Calcula pontos médios
    shoulder_mid_y = (left_shoulder[1] + right_shoulder[1]) / 2 if is_visible(left_shoulder) and is_visible(right_shoulder) else None
    hip_mid_y = (left_hip[1] + right_hip[1]) / 2 if is_visible(left_hip) and is_visible(right_hip) else None
    knee_mid_y = (left_knee[1] + right_knee[1]) / 2 if is_visible(left_knee) and is_visible(right_knee) else None
    ankle_mid_y = (left_ankle[1] + right_ankle[1]) / 2 if is_visible(left_ankle) and is_visible(right_ankle) else None
    
    # 1. DEITADO - Múltiplas condições
    # Condição A: ombros e quadris no mesmo nível horizontal (diferença Y pequena)
    if shoulder_mid_y and hip_mid_y:
        if abs(shoulder_mid_y - hip_mid_y) < 50:
            return "Deitado"
    
    # Condição B: olhos na VERTICAL (um acima do outro) quando quadris não são visíveis
    if is_visible(left_eye) and is_visible(right_eye):
        if not (is_visible(left_hip) and is_visible(right_hip)):
            # Calcula diferença vertical entre olhos
            eye_vertical_diff = abs(left_eye[1] - right_eye[1])
            # Calcula diferença horizontal entre olhos
            eye_horizontal_diff = abs(left_eye[0] - right_eye[0])
            
            # Se a diferença vertical for maior que a horizontal, pessoa está deitada
            # Olhos normalmente estão alinhados horizontalmente (diferença vertical pequena)
            # Quando estão verticais, indica rotação de 90 graus = deitado
            if eye_vertical_diff > eye_horizontal_diff and eye_vertical_diff > 20:
                return "Deitado"
    
    # 2. LEVANTANDO BRAÇO - pulso acima do ombro
    if is_visible(left_wrist) and is_visible(left_shoulder):
        if left_wrist[1] < left_shoulder[1] - 50:
            return "Levantando Braco"
    
    if is_visible(right_wrist) and is_visible(right_shoulder):
        if right_wrist[1] < right_shoulder[1] - 50:
            return "Levantando Braco"   
    
    
    # 3. SENTADO - joelhos e quadris próximos em Y, tornozelos abaixo
    if hip_mid_y and knee_mid_y and ankle_mid_y:
        hip_knee_dist = abs(hip_mid_y - knee_mid_y)
        knee_ankle_dist = abs(knee_mid_y - ankle_mid_y)
        
        # Sentado: joelhos dobrados (joelhos próximos dos quadris)
        if hip_knee_dist < 100 and knee_ankle_dist > 30:
            return "Sentado"   
    
    
    # 4. EM PÉ - corpo vertical, pernas estendidas
    if shoulder_mid_y and hip_mid_y and ankle_mid_y:
        body_vertical = (hip_mid_y - shoulder_mid_y) > 80  # Corpo vertical
        legs_extended = (ankle_mid_y - hip_mid_y) > 80  # Pernas estendidas
        
        if body_vertical and legs_extended:
            return "Em Pe"
    
    return "Indeterminado"

def detectar_acoes(frame: np.ndarray, poses: List[Dict[str, any]], minimal_confidence: float = 0.0) -> List[Dict[str, any]]:
    """
    Detecta ações para cada pose
    
    Args:
        frame: Frame do vídeo
        poses: Lista de poses detectadas
        minimal_confidence: Confiança mínima
        
    Returns:
        Lista de poses com ações classificadas
    """
    poses_com_acoes = []
    
    for pose in poses:
        keypoints = pose['keypoints']
        acao = classificar_acao(keypoints, minimal_confidence)
        
        poses_com_acoes.append({
            'keypoints': keypoints,
            'confidence': pose['confidence'],
            'acao': acao
        })
    
    return poses_com_acoes


def desenhar_poses_com_acoes(frame: np.ndarray, poses: List[Dict[str, any]], minimal_confidence: float = 0.0) -> np.ndarray:
    """
    Desenha os keypoints, esqueleto e ações das poses no frame
    
    Args:
        frame: Frame do vídeo
        poses: Lista de poses com ações detectadas
        minimal_confidence: Confiança mínima para desenhar keypoints
        
    Returns:
        Frame com as poses e ações desenhadas
    """
    # Cores para diferentes ações
    action_colors = {
        'Deitado': (0, 0, 255),          # Vermelho
        'Sentado': (255, 0, 0),          # Azul
        'Em Pe': (0, 255, 0),            # Verde        
        'Levantando Braco': (255, 0, 255),  # Magenta
        'Indeterminado': (128, 128, 128)    # Cinza
    }
    
    # Definição das conexões do esqueleto
    skeleton = [
        [16, 14], [14, 12], [17, 15], [15, 13], [12, 13],
        [6, 12], [7, 13], [6, 7],
        [6, 8], [8, 10], [7, 9], [9, 11],
        [12, 14], [14, 16], [13, 15], [15, 17]
    ]
    
    frame_height = frame.shape[0]
    
    for pose in poses:
        keypoints = pose['keypoints']
        acao = pose.get('acao', 'Indeterminado')
        color = action_colors.get(acao, (255, 255, 255))
        
        # Desenha as conexões (esqueleto)
        for connection in skeleton:
            pt1_idx, pt2_idx = connection[0] - 1, connection[1] - 1
            
            if pt1_idx < len(keypoints) and pt2_idx < len(keypoints):
                pt1 = keypoints[pt1_idx]
                pt2 = keypoints[pt2_idx]
                
                if pt1[2] > minimal_confidence and pt2[2] > minimal_confidence:
                    pt1_coord = (int(pt1[0]), int(pt1[1]))
                    pt2_coord = (int(pt2[0]), int(pt2[1]))
                    cv2.line(frame, pt1_coord, pt2_coord, color, 2)
        
        # Desenha os keypoints
        for kp in keypoints:
            if kp[2] > minimal_confidence:
                x, y = int(kp[0]), int(kp[1])
                cv2.circle(frame, (x, y), 4, color, -1)
                cv2.circle(frame, (x, y), 5, (255, 255, 255), 1)
        
        # Adiciona texto da ação na PARTE INFERIOR do frame
        # Encontra o ponto mais baixo visível (pés/tornozelos)
        visible_points = keypoints[keypoints[:, 2] > minimal_confidence]
        if len(visible_points) > 0:
            bottom_point = visible_points[visible_points[:, 1].argmax()]
            text_x = int(bottom_point[0])
            text_y = min(int(bottom_point[1]) + 30, frame_height - 10)  # 30px abaixo do ponto mais baixo
            
            # Fundo para o texto
            text = acao
            font_scale = 0.8
            thickness = 2
            (text_width, text_height), baseline = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)
            
            # Centraliza o texto horizontalmente em relação ao corpo
            text_x = text_x - text_width // 2
            
            # Garante que o texto não saia do frame
            text_x = max(5, min(text_x, frame.shape[1] - text_width - 5))
            
            # Desenha fundo preto semi-transparente
            overlay = frame.copy()
            cv2.rectangle(overlay, 
                         (text_x - 5, text_y - text_height - 5),
                         (text_x + text_width + 5, text_y + baseline),
                         (0, 0, 0), -1)
            cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)
            
            # Texto
            cv2.putText(frame, text, (text_x, text_y),
                       cv2.FONT_HERSHEY_SIMPLEX, font_scale, color, thickness)
    
    return frame