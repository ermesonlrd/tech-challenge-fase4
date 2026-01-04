# Tech Challenge Fase 4

Projeto de solução ao [desafio proposto](DESAFIO.md), criação de uma aplicação que utilize análise de vídeo.

## Ambiente e dependências

### Versões

- Debian 13.2
- Python 3.12
- Cuda 12.4

### Instalação do UV

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

### Instalando as dependências do projeto

```bash
# uv python install 3.12
# uv python pin 3.12
# uv add opencv-python
# uv add tqdm
# uv add tensorflow[and-cuda]
# uv add deepface
# uv add tf-keras

apt install cmake
# uv add face-recognition

# Install Yolo (pacotes grandes)
# uv add ultralytics

uv sync
```

### Testar instalação

```bash
uv run python test_install.py
```

## Rondando aplicação

```bash
uv run main.py
uv run python main.py
```

## Arquivos
* deteccao_rostos.py - Detecta rostos em um único frame usando DeepFace.extract_faces;
* identificacao_emocoes.py - Analisa a emoção de uma região facial e permite marcar e desenhar no frame. Utiliza DeepFace.analyze;
* deteccao_atividades.py - Detecta poses humanas utilizando modelo YOLO da biblioteca ultralytics (yolov8m-pose.pt).Classifica ação baseada nos keypoints (Deitado, Sentado, Em Pé, Levantando Braço);
* face_emotion_tracker.py - Rastreia rostos únicos e suas emoções/poses ao longo do vídeo. Utiliza a DeepFace.represent com um modelo de embedding (Facenet512 por padrão). Permite gerar relatório visual e JSON com todas as estatísticas.
* main.py - Arquivo princial. Processa vídeo completo detectando rostos, emoções, poses e gerando estatísticas.


## Detecção facial
Testes de backends do DeepFace.

### Comparação de Backends - Detecção de Rostos

GPU: NVIDIA GeForce GTX 1650

**RetinaFace**  
- **Tempo de Processamento:** 15:29
- **Rostos Identificados:** 4626
- **FPS:** 3.58frames/s
- **Erros observados:** Não conseguiu manter a identificação do rosto em close (00:43)

**YOLOv11m**  
- **Tempo de Processamento:** 03:07
- **Rostos Identificados:** 5258
- **FPS:** 17.75frames/s
- **Erros observados:** Identificou as costas da bailarina como um rosto (00:20, mas com confiança de 0.31). Identificou face inexistente (1:14)

**YOLOv12m**  
- **Tempo de Processamento:** 03:25
- **Rostos Identificados:** 5165
- **FPS:** 16.19frames/s
- **Erros observados:** Identificou face inexistente: 00:17/0.36, 00:18/0.29, 01:14/0.32

**OpenCV**  
- **Tempo de Processamento:** 02:37
- **Rostos Identificados:** 1319
- **FPS:** 21.06frames/s
- **Erros observados:** Não identificou muitas faces. Parece só funcionar bem quando o rosto está de frente.

---

Ajuste da confiança mínima para **0.44**.

**YOLOv11m**  
- **Tempo de Processamento:** 03:03
- **Rostos Identificados:** 5143
- **FPS:** 18.12frames/s
- **Erros observados:** Sem erros detectados.

**YOLOv12m**  
- **Tempo de Processamento:** 03:26
- **Rostos Identificados:** 5012
- **FPS:** 16.09frames/s
- **Erros observados:** Não identificou paciente com rosto enfaixado quando estava de perfil:  01:14 a 01:18

## Identificação de emoções
Emoções identificaficadas utilizando **DeepFace.analyze**. Um retângulo do rosto e a emoção são desenhados no frame. As emoções consideradas foram: 

```javascript
    'angry': 'Raiva',
        'disgust': 'Nojo',
        'fear': 'Medo',
        'happy': 'Feliz',
        'sad': 'Triste',
        'surprise': 'Surpresa',
        'neutral': 'Neutro'
```

## Identificação de rostos

O módulo face_emotion_tracker rastreia a identificação de rostos únicos utilizando um limiar de similaridade para considerar rostos como a mesma pessoa. Isso é feito utilizando a função **DeepFace.represent** com um Modelo de embedding. Nem todos os rostos são identificados.

## Detecção de Poses
Não foi possível utilizar o mediapipe devido a um conflito de versões com o TensorFlow. Os modelos de detecção de pose do YOLO foram utilizados. As ações são classificadas baseadas nos keypoints (Deitado, Sentado, Em Pé, Levantando Braço). As poses também são rastreadas e registradas para geração do relatório.

## Identificação de anomalias
A identificação das anomalias é realizada no momento da geração do relatório (obter_estatisticas) com critérios definidos.

## Geração de relatório
Gerado automaticamente ao final da execução do módulo main.
