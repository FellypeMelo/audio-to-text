# Audio-to-Text Transcription

Aplicação Python para transcrição de áudio com alta precisão usando OpenAI Whisper.

## Requisitos

- Python 3.10+
- FFmpeg instalado no sistema
- GPU com 3GB+ VRAM (recomendado) ou CPU

## Instalação

```bash
# Clonar/entrar no diretório
cd audio-to-text

# Criar ambiente virtual
python -m venv venv
source venv/bin/activate  # Linux/Mac
# ou: venv\Scripts\activate  # Windows

# Instalar dependências
pip install -r requirements.txt
```

## Uso Rápido

### Linux/Mac

```bash
./transcribe.sh input/*.mp3
./transcribe.sh audio.mp3 --format srt
./transcribe.sh audio.mp3 --model small --language pt
```

### Windows

```batch
transcribe.bat input\*.mp3
transcribe.bat audio.mp3 --format srt
transcribe.bat audio.mp3 --model small --language pt
```

### Python Direto

```bash
python -m src.main transcribe audio.mp3
python -m src.main transcribe *.mp3 --output-dir ./transcripts
python -m src.main info  # Ver informações do sistema
```

## Modelos Disponíveis

| Modelo   | VRAM   | Precisão | Velocidade |
| -------- | ------ | -------- | ---------- |
| `small`  | ~2.5GB | ~93%     | Rápido     |
| `medium` | ~5GB   | ~95%     | Moderado   |

Use `--model small` para processamento mais rápido ou `--model medium` (padrão) para maior precisão.

## Formatos

**Entrada:** MP3, WAV, M4A, FLAC, OGG, WMA, AAC, OPUS  
**Saída:** TXT, JSON, SRT

## Estrutura

```
audio-to-text/
├── input/              # Coloque seus áudios aqui
├── src/
│   ├── main.py         # CLI
│   ├── transcriber/    # Motor de transcrição
│   ├── audio/          # Processamento de áudio
│   ├── output/         # Formatadores de saída
│   └── config/         # Configurações
├── tests/              # Testes unitários
├── transcribe.sh       # Script Linux/Mac
└── transcribe.bat      # Script Windows
```

## Testes

```bash
pytest tests/ -v
```
