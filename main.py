import cv2
from tqdm import tqdm
from typing import List, Optional
from ultralytics import YOLO

from deteccao_rostos import detectar_rostos
from identificacao_emocoes import identificar_emocao, desenhar_rosto_com_emocao
from deteccao_atividades import desenhar_poses, detectar_poses, detectar_acoes, desenhar_poses_com_acoes
from face_emotion_tracker import FaceEmotionTracker, gerar_relatorio_estatisticas


def detectar_rostos_video(video_entrada: str, video_saida: str = "video_com_rostos.mp4", 
                          backend: str = 'yolov8', minimal_confidence: float = 0.5,
                          detectar_pose: bool = False, classificar_acoes: bool = False,
                          identificar_rostos: bool = True, gerar_estatisticas: bool = True,
                          pose_model: Optional[str] = 'yolov8n-pose.pt',
                          arquivo_estatisticas: str = 'estatisticas_video.json',
                          threshold_similarity: float = 0.4,
                          face_model: str = 'Facenet512') -> None:
    """
    Detecta rostos e expressões emocionais em vídeo usando DeepFace
    
    Args:
        video_entrada: Caminho do vídeo de entrada
        video_saida: Caminho do vídeo de saída
        backend: Backend de detecção (yolov8, opencv, ssd, retinaface, mtcnn, dlib)
        minimal_confidence: Confiança mínima para considerar uma detecção (0.0 a 1.0)
        detectar_pose: Se True, detecta poses além de rostos
        classificar_acoes: Se True, classifica ações (deitado, sentado, em pé, etc.)
        identificar_rostos: Se True, identifica e rastreia rostos únicos
        gerar_estatisticas: Se True, gera relatório de estatísticas
        pose_model: Modelo YOLO para detecção de pose
        arquivo_estatisticas: Caminho do arquivo de estatísticas
        threshold_similarity: Limiar de similaridade (0.3-0.4: rigoroso, 0.5-0.6: balanceado, 0.7+: permissivo)
        face_model: Modelo de embedding (Facenet512, ArcFace, VGG-Face, SFace)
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
    
    # Inicializa gerenciador de rostos
    tracker = FaceEmotionTracker(
        threshold_similarity=threshold_similarity,
        model_name=face_model
    ) if identificar_rostos else None
    
    # Obtém propriedades do vídeo
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    print(f"Vídeo: {width}x{height} @ {fps}fps, {total_frames} frames")
    print(f"Backend: {backend} ✅")
    print(f"Confiança mínima: {minimal_confidence}")
    print(f"Detecção de pose: {'Ativada ✅' if detectar_pose else 'Desativada ❌'}")
    print(f"Classificação de ações: {'Ativada ✅' if classificar_acoes else 'Desativada ❌'}")
    print(f"Identificação de rostos: {'Ativada ✅' if identificar_rostos else 'Desativada ❌'}")
    print(f"Geração de estatísticas: {'Ativada ✅' if gerar_estatisticas else 'Desativada ❌'}")
    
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
            
            # Inicia novo frame no tracker
            if tracker:
                tracker.iniciar_novo_frame()
            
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
                
                # Identifica o rosto e registra emoção
                face_id = None
                if identificar_rostos and tracker and face_roi.size > 0:
                    face_id = tracker.identificar_ou_registrar_rosto(face_roi)
                    if face_id is not None:
                        tracker.registrar_emocao(face_id, emocao['emotion'])
                        tracker.marcar_rosto_detectado(face_id)
                
                # Desenha rosto e emoção no frame apenas se for válido
                # if face_id is not None or not identificar_rostos:
                #     frame = desenhar_rosto_com_emocao(frame, rosto, emocao, width, height, face_id)
                #     faces_detectadas += 1
                frame = desenhar_rosto_com_emocao(frame, rosto, emocao, width, height, face_id)
                faces_detectadas += 1

            # Detecta poses se ativado
            if detectar_pose and yolo_pose is not None:
                poses = detectar_poses(frame, yolo_pose, minimal_confidence)
                
                # Classifica ações se ativado
                if classificar_acoes:
                    poses_com_acoes_list = detectar_acoes(frame, poses, minimal_confidence)
                    
                    # Registra poses no tracker para estatísticas
                    if tracker and gerar_estatisticas:
                        for pose_data in poses_com_acoes_list:
                            tracker.registrar_pose(pose_data['acao'])
                    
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
    
    # Gera estatísticas se ativado
    if gerar_estatisticas and tracker:
        stats = tracker.obter_estatisticas()
        gerar_relatorio_estatisticas(stats, arquivo_estatisticas)


def main():
    backends: List = ["retinaface", "yolov11m", "yolov12m", "opencv"]
    BACKEND = backends[1]
    VIDEO_ENTRADA = "Unlocking Facial Recognition_ Diverse Activities Analysis.mp4"
    VIDEO_SAIDA = f"video_com_rostos_{BACKEND}.mp4"
    MININAL_CONFIDENCE = 0.44
    POSE_MODEL='yolov8m-pose.pt'  # Modelos: n, s, m, l, x
    FACE_MODEL='Facenet512' # Opções: Facenet, Facenet512, ArcFace, VGG-Face, SFace
    
    detectar_rostos_video(
        video_entrada=VIDEO_ENTRADA,
        video_saida=VIDEO_SAIDA,
        backend=BACKEND,
        minimal_confidence=MININAL_CONFIDENCE,
        detectar_pose=True,
        classificar_acoes=True,
        identificar_rostos=True,
        gerar_estatisticas=True,
        pose_model=POSE_MODEL,
        threshold_similarity=0.6,  # Ajuste aqui: 0.3-0.4 (rigoroso), 0.5-0.6 (balanceado)
        face_model=FACE_MODEL,   
        arquivo_estatisticas='estatisticas_video.json'
    )


if __name__ == "__main__":
    main()