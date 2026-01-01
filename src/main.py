"""
CLI interface for audio-to-text transcription.

Provides a modern, user-friendly command-line interface using Typer.
"""

from pathlib import Path
from typing import Annotated, Optional

import typer
from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn
from rich.table import Table
from rich.panel import Panel

from src.config.settings import (
    TranscriptionSettings,
    OutputFormat,
    ModelSize,
    ComputeDevice,
)
from src.audio.processor import AudioProcessor, AudioProcessingError
from src.transcriber.engine import TranscriptionEngine, TranscriptionError
from src.output.formatters import FormatterFactory, OutputWriter


# Initialize Typer app and Rich console
app = typer.Typer(
    name="audio-to-text",
    help="🎙️ Transcrição de áudio com alta precisão usando Whisper",
    add_completion=False,
)
console = Console()


def show_banner():
    """Display application banner."""
    console.print(Panel.fit(
        "[bold blue]🎙️ Audio-to-Text Transcription[/]\n"
        "[dim]Powered by OpenAI Whisper[/]",
        border_style="blue"
    ))


@app.command()
def transcribe(
    files: Annotated[
        list[Path],
        typer.Argument(
            help="Arquivos de áudio para transcrever",
            exists=True,
            dir_okay=False,
        )
    ],
    output_dir: Annotated[
        Optional[Path],
        typer.Option(
            "--output-dir", "-o",
            help="Diretório de saída (padrão: mesmo do arquivo)",
        )
    ] = None,
    format: Annotated[
        str,
        typer.Option(
            "--format", "-f",
            help="Formato de saída: txt, json, srt",
        )
    ] = "txt",
    language: Annotated[
        Optional[str],
        typer.Option(
            "--language", "-l",
            help="Código do idioma (ex: pt, en). Auto-detecta se omitido.",
        )
    ] = None,
    model: Annotated[
        str,
        typer.Option(
            "--model", "-m",
            help="Tamanho do modelo: tiny, base, small, medium, large",
        )
    ] = "medium",
    device: Annotated[
        str,
        typer.Option(
            "--device", "-d",
            help="Dispositivo: auto, cuda, cpu",
        )
    ] = "auto",
    overwrite: Annotated[
        bool,
        typer.Option(
            "--overwrite",
            help="Sobrescrever arquivos existentes",
        )
    ] = False,
):
    """
    Transcreve arquivos de áudio para texto.
    
    Exemplos:
    
        # Transcrever um arquivo
        python -m src.main transcribe audio.mp3
        
        # Múltiplos arquivos com saída em SRT
        python -m src.main transcribe *.mp3 --format srt
        
        # Especificar idioma português
        python -m src.main transcribe audio.mp3 --language pt
    """
    show_banner()
    
    # Parse options
    try:
        output_format = OutputFormat(format.lower())
    except ValueError:
        console.print(f"[red]❌ Formato inválido: {format}[/]")
        console.print(f"Formatos suportados: {', '.join(FormatterFactory.get_supported_formats())}")
        raise typer.Exit(1)
    
    try:
        model_size = ModelSize(model.lower() if model != "large" else "large-v3")
    except ValueError:
        console.print(f"[red]❌ Modelo inválido: {model}[/]")
        console.print("Modelos suportados: tiny, base, small, medium, large")
        raise typer.Exit(1)
    
    try:
        compute_device = ComputeDevice(device.lower())
    except ValueError:
        console.print(f"[red]❌ Dispositivo inválido: {device}[/]")
        console.print("Dispositivos suportados: auto, cuda, cpu")
        raise typer.Exit(1)
    
    # Validate input files
    processor = AudioProcessor()
    try:
        valid_files = processor.validate_files(files)
    except AudioProcessingError as e:
        console.print(f"[red]❌ {e}[/]")
        raise typer.Exit(1)
    
    # Show file summary
    console.print(f"\n[bold]📁 Arquivos para processar:[/] {len(valid_files)}")
    for f in valid_files[:5]:  # Show first 5
        info = processor.get_audio_info(f)
        console.print(f"   • {f.name} ({info.duration_formatted})")
    if len(valid_files) > 5:
        console.print(f"   ... e mais {len(valid_files) - 5} arquivos")
    
    # Initialize engine
    settings = TranscriptionSettings(
        model_size=model_size,
        device=compute_device,
        language=language,
    )
    
    console.print(f"\n[bold]🤖 Carregando modelo:[/] {model_size.value}")
    console.print(f"[dim]   VRAM estimada: ~{model_size.vram_required_gb}GB[/]")
    
    try:
        engine = TranscriptionEngine(settings)
        model_info = engine.get_model_info()
        console.print(f"[green]✓ Modelo carregado ({model_info['device']})[/]\n")
    except TranscriptionError as e:
        console.print(f"[red]❌ Erro ao carregar modelo: {e}[/]")
        raise typer.Exit(1)
    
    # Setup output
    formatter = FormatterFactory.create(output_format)
    writer = OutputWriter(formatter, output_dir)
    
    # Transcribe files
    results = []
    errors = []
    
    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        TextColumn("[progress.percentage]{task.percentage:>3.0f}%"),
        console=console,
    ) as progress:
        
        for i, audio_file in enumerate(valid_files):
            task = progress.add_task(
                f"Transcrevendo {audio_file.name}...",
                total=100
            )
            
            def update_progress(msg: str, pct: float):
                progress.update(task, completed=pct * 100, description=msg)
            
            try:
                result = engine.transcribe(audio_file, on_progress=update_progress)
                output_path = writer.write(result, overwrite=overwrite)
                results.append((result, output_path))
                progress.update(task, completed=100, description=f"[green]✓ {audio_file.name}[/]")
                
            except (TranscriptionError, FileExistsError) as e:
                errors.append((audio_file, str(e)))
                progress.update(task, completed=100, description=f"[red]✗ {audio_file.name}[/]")
    
    # Summary
    console.print()
    
    if results:
        table = Table(title="📊 Resultados", show_header=True)
        table.add_column("Arquivo", style="cyan")
        table.add_column("Idioma")
        table.add_column("Duração")
        table.add_column("Palavras", justify="right")
        table.add_column("Saída", style="green")
        
        for result, output_path in results:
            minutes = int(result.duration // 60)
            seconds = int(result.duration % 60)
            table.add_row(
                result.source_path.name,
                result.language.upper(),
                f"{minutes}:{seconds:02d}",
                str(result.word_count),
                output_path.name
            )
        
        console.print(table)
    
    if errors:
        console.print("\n[red]❌ Erros:[/]")
        for audio_file, error in errors:
            console.print(f"   • {audio_file.name}: {error}")
    
    # Final status
    success_count = len(results)
    error_count = len(errors)
    
    if success_count > 0 and error_count == 0:
        console.print(f"\n[bold green]✅ {success_count} arquivo(s) transcrito(s) com sucesso![/]")
    elif success_count > 0:
        console.print(f"\n[yellow]⚠️ {success_count} sucesso, {error_count} erro(s)[/]")
    else:
        console.print(f"\n[bold red]❌ Falha na transcrição de todos os arquivos[/]")
        raise typer.Exit(1)


@app.command()
def info():
    """Mostra informações sobre o sistema e modelos disponíveis."""
    show_banner()
    
    # Check CUDA availability
    try:
        import torch
        cuda_available = torch.cuda.is_available()
        if cuda_available:
            gpu_name = torch.cuda.get_device_name(0)
            gpu_memory = torch.cuda.get_device_properties(0).total_memory / (1024**3)
            console.print(f"[green]✓ GPU disponível:[/] {gpu_name} ({gpu_memory:.1f}GB)")
        else:
            console.print("[yellow]⚠️ GPU não disponível, usando CPU[/]")
    except ImportError:
        console.print("[yellow]⚠️ PyTorch não instalado[/]")
    
    # Model info table
    console.print("\n[bold]📦 Modelos disponíveis:[/]")
    table = Table(show_header=True)
    table.add_column("Modelo")
    table.add_column("VRAM", justify="right")
    table.add_column("Precisão")
    table.add_column("Velocidade")
    
    models = [
        ("tiny", "~1GB", "~88%", "Muito rápido"),
        ("base", "~1.5GB", "~91%", "Rápido"),
        ("small", "~2.5GB", "~93%", "Moderado"),
        ("medium", "~5GB", "~95%", "Lento"),
        ("large", "~10GB", "~97%", "Muito lento"),
    ]
    
    for name, vram, accuracy, speed in models:
        table.add_row(name, vram, accuracy, speed)
    
    console.print(table)
    
    # Supported formats
    console.print("\n[bold]🎵 Formatos de áudio suportados:[/]")
    console.print("   MP3, WAV, M4A, FLAC, OGG, WMA, AAC, OPUS, WEBM, MP4")
    
    console.print("\n[bold]📄 Formatos de saída:[/]")
    console.print("   TXT (texto), JSON (estruturado), SRT (legendas)")


if __name__ == "__main__":
    app()
