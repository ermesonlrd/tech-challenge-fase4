import cv2
from tqdm import tqdm
from typing import List, Optional
from ultralytics import YOLO

from deteccao_rostos import detectar_rostos
from identificacao_emocoes import identificar_emocao, desenhar_rosto_com_emocao
from deteccao_atividades import desenhar_poses, detectar_poses, detectar_acoes, desenhar_poses_com_acoes

def detectar_rostos_video(video_entrada: str, video_saida: str = "video_com_rostos.mp4", 
                          backend: str = 'yolov8', minimal_confidence: float = 0.0,
                          detectar_pose: bool = False, classificar_acoes: bool = False,
                          pose_model: Optional[str] = 'yolov8n-pose.pt') -> None:
    """
    Detecta rostos e expressões emocionais em vídeo usando DeepFace
    
    Args:
        video_entrada: Caminho do vídeo de entrada
        video_saida: Caminho do vídeo de saída
        backend: Backend de detecção (yolov8, opencv, ssd, retinaface, mtcnn, dlib)
        minimal_confidence: Confiança mínima para considerar uma detecção (0.0 a 1.0)
        detectar_pose: Se True, detecta poses além de rostos
        classificar_acoes: Se True, classifica ações (deitado, sentado, em pé, etc.)
        pose_model: Modelo YOLO para detecção de pose
    """
    # Abre o vídeo
    cap = cv2.VideoCapture(video_entrada)
    
    if not cap.isOpened():
        print(f"Erro: Não foi possível abrir o vídeo {video_entrada}")
        return
    
    # Carrega modelo de pose se necessário
    yolo_pose = None
    if detectar_pose:
        print(f"Carregando modelo de pose: {pose_model}")
        yolo_pose = YOLO(pose_model)
    
    # Obtém propriedades do vídeo
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    print(f"Vídeo: {width}x{height} @ {fps}fps, {total_frames} frames")
    print(f"Backend: {backend} ✅")
    print(f"Confiança mínima: {minimal_confidence}")
    print(f"Detecção de pose: {'Ativada' if detectar_pose else 'Desativada'}")
    print(f"Detecção de ações: {'Ativada' if detectar_acoes else 'Desativada'}")
    
    # Configura o writer para salvar
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(video_saida, fourcc, fps, (width, height))
    
    faces_detectadas = 0
    poses_detectadas = 0
    
    # Barra de progresso com tqdm
    with tqdm(total=total_frames, desc="Processando vídeo", unit="frames") as pbar:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            # Detecta rostos no frame
            rostos = detectar_rostos(frame, backend, minimal_confidence)
            
            # Para cada rosto detectado
            for rosto in rostos:
                # Extrai a região do rosto
                x, y, w, h = rosto['x'], rosto['y'], rosto['w'], rosto['h']
                y2 = min(height, y + h)
                x2 = min(width, x + w)
                face_roi = frame[y:y2, x:x2]
                
                # Identifica a emoção
                emocao = identificar_emocao(face_roi)
                
                # Desenha rosto e emoção no frame
                frame = desenhar_rosto_com_emocao(frame, rosto, emocao, width, height)
                
                faces_detectadas += 1
            
            # Detecta poses se ativado
            if detectar_pose and yolo_pose is not None:
                poses = detectar_poses(frame, yolo_pose, minimal_confidence)
                
                # Classifica ações se ativado
                if classificar_acoes:
                    poses_com_acoes_list = detectar_acoes(frame, poses, minimal_confidence)
                    frame = desenhar_poses_com_acoes(frame, poses_com_acoes_list, minimal_confidence)
                else:
                    frame = desenhar_poses(frame, poses, minimal_confidence)
                
                poses_detectadas += len(poses)
            
            # Salva frame processado
            out.write(frame)
            
            # Atualiza barra de progresso
            pbar.update(1)
    
    # Libera recursos
    cap.release()
    out.release()
    
    print(f"\n✓ Concluído! Vídeo salvo: {video_saida}")
    print(f"Total de faces detectadas: {faces_detectadas}")
    if detectar_pose:
        print(f"Total de poses detectadas: {poses_detectadas}")


backends: List = ["retinaface", "yolov11m", "yolov12m", "opencv"]

if __name__ == "__main__":
    BACKEND = backends[1]
    VIDEO_ENTRADA = "Unlocking Facial Recognition_ Diverse Activities Analysis.mp4"
    VIDEO_SAIDA = f"video_com_rostos_{BACKEND}.mp4"
    MININAL_CONFIDENCE = 0.44
    POSE_MODEL='yolov8l-pose.pt'  # Modelos: n, s, m, l, x

    detectar_rostos_video(
        VIDEO_ENTRADA, 
        VIDEO_SAIDA, 
        BACKEND, 
        MININAL_CONFIDENCE, 
        detectar_pose=True,
        classificar_acoes=True,
        pose_model=POSE_MODEL)