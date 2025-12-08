import cv2
from deepface import DeepFace
from tqdm import tqdm


def detectar_rostos_video(
    video_entrada,
    video_saida="video_com_rostos.mp4",
    backend="opencv",
    mininal_confidence=0.0,
):
    """
    Detecta rostos em vídeo usando DeepFace com backend escolhido

    Args:
        video_entrada: Caminho do vídeo de entrada
        video_saida: Caminho do vídeo de saída
        backend: Backend de detecção (yolov8, opencv, ssd, retinaface, mtcnn, dlib)
        mininal_confidence: Confiança mínima para considerar uma detecção válida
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
    print(f"Confiança mínima: {mininal_confidence}")

    # Configura o writer para salvar
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(video_saida, fourcc, fps, (width, height))

    faces_detectadas = 0

    # Barra de progresso com tqdm
    with tqdm(total=total_frames, desc="Processando vídeo", unit="frames") as pbar:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            try:
                # Detecta rostos usando DeepFace
                faces = DeepFace.extract_faces(
                    frame,
                    detector_backend=backend,
                    enforce_detection=False,
                    align=False,
                )

                # Desenha retângulos nos rostos detectados
                for face in faces:
                    if face["confidence"] > mininal_confidence:
                        facial_area = face["facial_area"]
                        x, y, w, h = (
                            facial_area["x"],
                            facial_area["y"],
                            facial_area["w"],
                            facial_area["h"],
                        )
                        confidence = face["confidence"]

                        # Garante que as coordenadas estão dentro dos limites
                        x = max(0, x)
                        y = max(0, y)
                        x2 = min(width, x + w)
                        y2 = min(height, y + h)

                        # Desenha retângulo
                        cv2.rectangle(frame, (x, y), (x2, y2), (0, 255, 0), 2)

                        # Adiciona texto com confiança
                        texto = f"Face: {confidence:.2f}"
                        cv2.putText(
                            frame,
                            texto,
                            (x, y - 10),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.6,
                            (0, 255, 0),
                            2,
                        )

                        faces_detectadas += 1

            except Exception as e:
                # Mostra erro apenas na primeira vez
                if pbar.n == 0:
                    print(f"\nAviso: {str(e)}")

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
