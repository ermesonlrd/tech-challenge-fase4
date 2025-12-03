import cv2
import deepface
import face_recognition
import numpy
import tqdm
import tensorflow as tf
from tensorflow import keras

def main():
    print("Bibliotecas foram instaladas corretamente!")
    print('Número de GPUs disponíveis: ', len(tf.config.experimental.list_physical_devices('GPU')))

if __name__ == "__main__":
    main()