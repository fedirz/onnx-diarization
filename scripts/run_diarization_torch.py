"""Run PyTorch speaker diarization on audio files and save RTTM outputs.

This script processes audio files using the PyTorch implementation of the
speaker diarization pipeline and saves the results in RTTM format.

Usage:
    # Process multiple files to directory
    python scripts/run_diarization_torch.py -f audio/*.wav --output output-dir/

    # Process multiple files to single RTTM
    python scripts/run_diarization_torch.py -f audio/*.wav --output results.rttm

    # Process single file
    python scripts/run_diarization_torch.py -f audio/file.wav --output result.rttm

    # With CUDA acceleration
    python scripts/run_diarization_torch.py -f audio/*.wav --output output/ --device cuda
"""

import argparse
import logging
from pathlib import Path

from pyannote.audio import Pipeline
from pyannote.core import Annotation
import torch

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


def save_rttm_to_file(annotation: Annotation, output_file: Path, mode: str = "w") -> None:
    """Save annotation to RTTM file."""
    output_file.parent.mkdir(parents=True, exist_ok=True)

    with output_file.open(mode) as f:
        for segment, _, label in annotation.itertracks(yield_label=True):
            line = (
                f"SPEAKER {annotation.uri} 1 {segment.start:.3f} {segment.duration:.3f} <NA> <NA> {label} <NA> <NA>\n"
            )
            f.write(line)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run PyTorch speaker diarization and save RTTM outputs")

    parser.add_argument(
        "-f",
        "--file",
        type=Path,
        nargs="+",
        required=True,
        help="Audio files to process (*.wav)",
    )

    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Output path (directory for multiple files per-file output, or file path for combined output)",
    )

    parser.add_argument(
        "--num-speakers",
        type=int,
        help="Exact number of speakers (overrides min/max)",
    )
    parser.add_argument(
        "--min-speakers",
        type=int,
        help="Minimum number of speakers",
    )
    parser.add_argument(
        "--max-speakers",
        type=int,
        help="Maximum number of speakers",
    )

    parser.add_argument(
        "--pytorch-pipeline",
        type=str,
        default="pyannote/speaker-diarization-community-1",
        help="PyTorch pipeline name or path (default: pyannote/speaker-diarization-community-1)",
    )

    parser.add_argument(
        "--device",
        type=str,
        default="cpu",
        choices=["cpu", "cuda"],
        help="Device to use for inference (default: cpu)",
    )

    args = parser.parse_args()

    audio_files = args.file
    output_path = args.output

    if not audio_files:
        logger.error("No audio files provided")
        return

    for audio_file in audio_files:
        if not audio_file.exists():
            logger.error(f"Audio file not found: {audio_file}")
            return

    is_output_dir = output_path.suffix == "" or output_path.is_dir()
    if is_output_dir:
        output_path.mkdir(parents=True, exist_ok=True)
        logger.info(f"Output directory: {output_path}")
    else:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        logger.info(f"Output file: {output_path}")

    logger.info(f"Device: {args.device.upper()}")
    logger.info(f"Audio files: {len(audio_files)}")

    torch_device = torch.device(args.device)
    logger.info(f"Loading PyTorch pipeline on {args.device}...")
    pipeline = Pipeline.from_pretrained(args.pytorch_pipeline)
    pipeline = pipeline.to(torch_device)
    logger.info("PyTorch pipeline loaded")

    for idx, audio_file in enumerate(audio_files, 1):
        uri = audio_file.stem

        try:
            logger.info(f"Processing file {idx}/{len(audio_files)}: {audio_file.name}")

            kwargs = {}
            if args.num_speakers is not None:
                kwargs["num_speakers"] = args.num_speakers
            if args.min_speakers is not None:
                kwargs["min_speakers"] = args.min_speakers
            if args.max_speakers is not None:
                kwargs["max_speakers"] = args.max_speakers

            result = pipeline(str(audio_file), **kwargs)

            if hasattr(result, "speaker_diarization"):
                annotation = result.speaker_diarization
            elif hasattr(result, "to_annotation"):
                annotation = result.to_annotation()
            else:
                annotation = result

            annotation.uri = uri

            if is_output_dir:
                output_file = output_path / f"{uri}.rttm"
                save_rttm_to_file(annotation, output_file, mode="w")
            else:
                mode = "w" if idx == 1 else "a"
                save_rttm_to_file(annotation, output_path, mode=mode)
                output_file = output_path

            num_speakers_detected = len(annotation.labels())
            logger.info(f"{uri}: {num_speakers_detected} speakers detected -> {output_file}")

        except Exception:
            logger.exception(f"Error processing {uri}")

    if is_output_dir:
        logger.info(f"Completed! RTTM files saved to {output_path}")
    else:
        logger.info(f"Completed! All results saved to {output_path}")


if __name__ == "__main__":
    main()
