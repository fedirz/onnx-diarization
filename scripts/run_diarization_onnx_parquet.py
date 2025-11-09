"""Run ONNX speaker diarization on dataset files and save RTTM outputs.

This script processes audio files from a HuggingFace dataset using the ONNX
implementation of the speaker diarization pipeline and saves results in RTTM format.

Usage:
    python scripts/run_diarization_onnx_parquet.py --output results.rttm
"""

import argparse
import io
import logging
from pathlib import Path

from datasets import Audio, Dataset, IterableDataset, load_dataset
import numpy as np
import soundfile as sf

from onnx_diarization.factory import create_pipeline

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

SEGMENTATION_MODEL_PATH = Path("models/segmentation_community_1.onnx")
EMBEDDING_MODEL_PATH = Path(
    "~/.cache/huggingface/hub/models--Wespeaker--wespeaker-voxceleb-resnet34-LM/"
    "snapshots/f0c48c298fd835726c27956a5d617bad7115627e/voxceleb_resnet34_LM.onnx"
).expanduser()

DATASET_ID = "diarizers-community/voxconverse"


def transform_audio_to_np_array[T: dict](entry: T) -> T:
    audio_bytes = entry["audio"]["bytes"]
    audio_data, sample_rate = sf.read(io.BytesIO(audio_bytes), dtype="float32")

    if audio_data.ndim > 1:
        audio_data = np.mean(audio_data, axis=0)

    if sample_rate != 16000:
        msg = f"Expected 16kHz audio, got {sample_rate}Hz"
        raise ValueError(msg)

    entry["audio"] = {"array": audio_data, "sampling_rate": sample_rate, "path": entry["audio"]["path"]}

    return entry


def main() -> None:
    parser = argparse.ArgumentParser(description="Run ONNX speaker diarization on dataset and save RTTM outputs")

    _ = parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Output RTTM file path",
    )

    args = parser.parse_args()

    output_path: Path = args.output
    output_path.parent.mkdir(parents=True, exist_ok=True)

    logger.info(f"Loading dataset: {DATASET_ID}")
    ds = load_dataset(DATASET_ID, split="test", streaming=True)
    ds = ds.cast_column("audio", Audio(decode=False))

    if isinstance(ds, Dataset):
        logger.info("Converting Dataset to IterableDataset")
        iterable_ds = ds.to_iterable_dataset()
    elif isinstance(ds, IterableDataset):
        iterable_ds = ds
    else:
        raise TypeError(f"Unsupported dataset type: {type(ds)}")

    iterable_ds = iterable_ds.map(transform_audio_to_np_array)

    pipeline = create_pipeline(
        segmentation_model_path=SEGMENTATION_MODEL_PATH,
        embedding_model_path=EMBEDDING_MODEL_PATH,
        embedding_batch_size=16,
    )

    for entry in iterable_ds.take(3):
        waveform = entry["audio"]["array"]
        annotation = pipeline(waveform)
        annotation.uri = Path(entry["audio"]["path"]).stem

        with output_path.open("a") as f:
            rttm_text = annotation.to_rttm()
            f.write(rttm_text)

    logger.info(f"Completed! All results saved to {output_path}")


if __name__ == "__main__":
    main()
