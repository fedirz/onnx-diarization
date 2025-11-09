from pathlib import Path
import time

import numpy as np
import soundfile as sf

from onnx_diarization.factory import create_pipeline

SEGMENTATION_MODEL_PATH = Path("models/segmentation_community_1.onnx")
EMBEDDING_MODEL_PATH = Path(
    "~/.cache/huggingface/hub/models--Wespeaker--wespeaker-voxceleb-resnet34-LM/"
    "snapshots/f0c48c298fd835726c27956a5d617bad7115627e/voxceleb_resnet34_LM.onnx"
).expanduser()


def load_audio(audio_file: Path, sample_rate: int = 16000) -> tuple[np.ndarray, int]:
    audio_data, original_sample_rate = sf.read(str(audio_file), dtype="float32", always_2d=True)
    audio_data = audio_data.T
    if audio_data.shape[0] > 1:
        audio_data = np.mean(audio_data, axis=0, keepdims=True)
    if original_sample_rate != sample_rate:
        raise ValueError(f"Sample rate mismatch: expected {sample_rate}, got {original_sample_rate}")
    audio_data = audio_data.squeeze()
    return audio_data, sample_rate


def test_onnx_pipeline_performance() -> None:
    audio_file = Path("voxconverse/dev/syiwe.wav")
    assert audio_file.exists(), f"Test audio file not found: {audio_file}"

    pipeline = create_pipeline(
        segmentation_model_path=SEGMENTATION_MODEL_PATH,
        embedding_model_path=EMBEDDING_MODEL_PATH,
    )

    waveform, _sample_rate = load_audio(audio_file)

    start_time = time.perf_counter()
    annotation = pipeline(waveform)
    annotation.uri = str(audio_file)
    elapsed_time = time.perf_counter() - start_time

    num_speakers = len(annotation.labels())
    print("\nPipeline performance:")
    print(f"  Audio file: {audio_file.name}")
    print(f"  Processing time: {elapsed_time:.2f}s")
    print(f"  Speakers detected: {num_speakers}")
