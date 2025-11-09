"""Run ONNX speaker diarization on audio files and save RTTM outputs.

This script processes audio files using the ONNX implementation of the
speaker diarization pipeline and saves the results in RTTM format.

Usage:
    # Process multiple files to directory
    python scripts/run_diarization_onnx.py -f audio/*.wav --output output-dir/

    # Process multiple files to single RTTM
    python scripts/run_diarization_onnx.py -f audio/*.wav --output results.rttm

    # Process single file
    python scripts/run_diarization_onnx.py -f audio/file.wav --output result.rttm
"""

import argparse
import logging
from pathlib import Path

import numpy as np
from pyannote.core import Annotation
import soundfile as sf

from onnx_diarization.factory import create_pipeline

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


def load_audio(audio_file: Path, sample_rate: int = 16000) -> tuple[np.ndarray, int]:
    audio_data, original_sample_rate = sf.read(str(audio_file), dtype="float32", always_2d=True)
    audio_data = audio_data.T
    if audio_data.shape[0] > 1:
        audio_data = np.mean(audio_data, axis=0, keepdims=True)
    if original_sample_rate != sample_rate:
        raise ValueError(f"Sample rate mismatch: expected {sample_rate}, got {original_sample_rate}")
    audio_data = audio_data.squeeze()
    return audio_data, sample_rate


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
    parser = argparse.ArgumentParser(description="Run ONNX speaker diarization and save RTTM outputs")

    _ = parser.add_argument(
        "-f",
        "--file",
        type=Path,
        nargs="+",
        required=True,
        help="Audio files to process (*.wav)",
    )
    _ = parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Output path (directory for multiple files per-file output, or file path for combined output)",
    )
    _ = parser.add_argument(
        "--num-speakers",
        type=int,
        help="Exact number of speakers (overrides min/max)",
    )
    _ = parser.add_argument(
        "--min-speakers",
        type=int,
        help="Minimum number of speakers",
    )
    _ = parser.add_argument(
        "--max-speakers",
        type=int,
        help="Maximum number of speakers",
    )

    _ = parser.add_argument(
        "--segmentation-model",
        type=Path,
        default=Path("models/segmentation_community_1.onnx"),
        help="Path to ONNX segmentation model",
    )
    _ = parser.add_argument(
        "--embedding-model",
        type=Path,
        default=Path(
            "~/.cache/huggingface/hub/models--Wespeaker--wespeaker-voxceleb-resnet34-LM/"
            "snapshots/f0c48c298fd835726c27956a5d617bad7115627e/voxceleb_resnet34_LM.onnx"
        ).expanduser(),
        help="Path to ONNX embedding model",
    )
    _ = parser.add_argument(
        "--embedding-batch-size",
        type=int,
        default=32,
        help="Batch size for embedding extraction (default: 128)",
    )

    args = parser.parse_args()

    audio_files: list[Path] = args.file  # pyright: ignore[reportAny]
    output_path: Path = args.output  # pyright: ignore[reportAny]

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

    logger.info(f"Audio files: {len(audio_files)}")

    pipeline = create_pipeline(
        segmentation_model_path=args.segmentation_model,
        embedding_model_path=args.embedding_model,
        embedding_batch_size=args.embedding_batch_size,
    )
    logger.info(f"ONNX pipeline loaded (embedding_batch_size={args.embedding_batch_size})")

    for idx, audio_file in enumerate(audio_files, 1):
        uri = audio_file.stem

        try:
            logger.info(f"Processing file {idx}/{len(audio_files)}: {audio_file.name}")

            waveform, _sample_rate = load_audio(audio_file)

            annotation = pipeline(
                waveform,
                num_speakers=args.num_speakers,
                min_speakers=args.min_speakers,
                max_speakers=args.max_speakers,
            )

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
        # finally:
        #     if torch.cuda.is_available():
        #         torch.cuda.empty_cache()
        #     gc.collect()

    if is_output_dir:
        logger.info(f"Completed! RTTM files saved to {output_path}")
    else:
        logger.info(f"Completed! All results saved to {output_path}")


if __name__ == "__main__":
    main()
