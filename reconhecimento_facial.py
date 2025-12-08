import cv2
from tqdm import tqdm
from deteccao_rostos import detectar_rostos
from identificacao_emocoes import identificar_emocao, desenhar_rosto_com_emocao

def detectar_rostos_video(video_entrada: str, video_saida: str = "video_com_rostos.mp4", 
                          backend: str = 'opencv', minimal_confidence: float = 0.0) -> None:
    """
    Detecta rostos e expressões emocionais em vídeo usando DeepFace
    
    Args:
        video_entrada: Caminho do vídeo de entrada
        video_saida: Caminho do vídeo de saída
        backend: Backend de detecção (yolov8, opencv, ssd, retinaface, mtcnn, dlib)
        minimal_confidence: Confiança mínima para considerar uma detecção (0.0 a 1.0)
    """
    # Abre o vídeo
    cap = cv2.VideoCapture(video_entrada)
    
    if not cap.isOpened():
        print(f"Erro: Não foi possível abrir o vídeo {video_entrada}")
        return
    
    # Obtém propriedades do vídeo
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    print(f"Vídeo: {width}x{height} @ {fps}fps, {total_frames} frames")
    print(f"Backend: {backend} ✅")
    print(f"Confiança mínima: {minimal_confidence}")
    
    # Configura o writer para salvar
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(video_saida, fourcc, fps, (width, height))
    
    faces_detectadas = 0
    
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
            
            # Salva frame processado
            out.write(frame)
            
            # Atualiza barra de progresso
            pbar.update(1)
    
    # Libera recursos
    cap.release()
    out.release()
    
    print(f"\n✓ Concluído! Vídeo salvo: {video_saida}")
    print(f"Total de faces detectadas: {faces_detectadas}")


backends = ["retinaface", "yolov11m", "yolov12m", "opencv"]

if __name__ == "__main__":
    BACKEND = backends[1]
    VIDEO_ENTRADA = "Unlocking Facial Recognition_ Diverse Activities Analysis.mp4"
    VIDEO_SAIDA = f"video_com_rostos_{BACKEND}.mp4"
    MININAL_CONFIDENCE = 0.44

    detectar_rostos_video(VIDEO_ENTRADA, VIDEO_SAIDA, BACKEND, MININAL_CONFIDENCE)