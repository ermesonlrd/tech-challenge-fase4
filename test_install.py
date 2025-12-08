import cv2
from deepface import DeepFace
import face_recognition
import numpy
import tqdm
import tensorflow as tf
from tensorflow import keras


def test_backends():
    backends_testar = ["retinaface", "yolov11m", "yolov12m", "opencv"]

    for backend in backends_testar:
        try:
            # Tenta usar o backend
            img = cv2.imread("test_faces.jpg")
            DeepFace.extract_faces(
                img, detector_backend=backend, enforce_detection=False
            )
            print(f"✓ {backend} - FUNCIONANDO ✅")
        except Exception as e:
            print(f"✗ {backend} - ERRO ❌: {str(e)}")


def main():
    print("Bibliotecas foram instaladas corretamente!")
    print(
        "Número de GPUs disponíveis: ",
        len(tf.config.experimental.list_physical_devices("GPU")),
    )
    test_backends()


if __name__ == "__main__":
    main()
