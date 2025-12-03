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

## Reconhecimento facial
