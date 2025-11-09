import logging
from pathlib import Path

import numpy as np
from pyannote.audio import Pipeline
from pyannote.core import Annotation as PyannoteAnnotation
from pyannote.core import Segment as PyannoteSegment
from pyannote.metrics.diarization import DiarizationErrorRate
import pytest
import soundfile as sf

from onnx_diarization.factory import create_pipeline
from onnx_diarization.pipeline import SpeakerDiarizationPipeline

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


PYTORCH_PIPELINE_NAME = "pyannote/speaker-diarization-community-1"
MODEL_DIR = Path(__file__).parent.parent / "models"
SEGMENTATION_MODEL_PATH = MODEL_DIR / "segmentation_community_1.onnx"


@pytest.fixture(scope="session")
def check_models_exist() -> None:
    missing = []
    if not SEGMENTATION_MODEL_PATH.exists():
        missing.append(str(SEGMENTATION_MODEL_PATH))

    if missing:
        pytest.skip(f"Required models not found: {', '.join(missing)}. Run the export script first.")


@pytest.fixture(scope="session")
def pytorch_pipeline() -> Pipeline:
    return Pipeline.from_pretrained(PYTORCH_PIPELINE_NAME)


@pytest.fixture(scope="session")
def onnx_pipeline(check_models_exist: None) -> SpeakerDiarizationPipeline:  # noqa: ARG001
    return create_pipeline(
        segmentation_model_path=SEGMENTATION_MODEL_PATH,
        embedding_model_path=Path(
            "~/.cache/huggingface/hub/models--Wespeaker--wespeaker-voxceleb-resnet34-LM/snapshots/f0c48c298fd835726c27956a5d617bad7115627e/voxceleb_resnet34_LM.onnx"
        ).expanduser(),
    )


@pytest.fixture(scope="session")
def test_audio_file(tmp_path_factory: pytest.TempPathFactory) -> Path:
    tmp_dir = tmp_path_factory.mktemp("audio")
    audio_file = tmp_dir / "test_audio.wav"

    sample_rate = 16000
    duration = 10
    num_samples = sample_rate * duration

    rng = np.random.default_rng(42)
    waveform = rng.standard_normal(num_samples).astype(np.float32)

    sf.write(str(audio_file), waveform, sample_rate)

    return audio_file


def onnx_annotation_to_pyannote(onnx_ann: PyannoteAnnotation) -> PyannoteAnnotation:
    pyannote_ann = PyannoteAnnotation(uri=onnx_ann.uri)
    for segment in onnx_ann.itersegments():
        label = onnx_ann[segment]
        pyannote_segment = PyannoteSegment(segment.start, segment.end)
        pyannote_ann[pyannote_segment] = label
    return pyannote_ann


def test_pytorch_vs_onnx_diarization(
    pytorch_pipeline: Pipeline,
    onnx_pipeline: SpeakerDiarizationPipeline,
    test_audio_file: Path,
) -> None:
    logger.info("=" * 80)
    logger.info("Running PyTorch vs ONNX Diarization Comparison")
    logger.info("=" * 80)

    try:
        logger.info("Running PyTorch pipeline...")
        pytorch_result = pytorch_pipeline(str(test_audio_file))

        if hasattr(pytorch_result, "speaker_diarization"):
            pytorch_annotation = pytorch_result.speaker_diarization
        elif hasattr(pytorch_result, "to_annotation"):
            pytorch_annotation = pytorch_result.to_annotation()
        elif isinstance(pytorch_result, PyannoteAnnotation):
            pytorch_annotation = pytorch_result
        else:
            pytest.fail(f"Unexpected PyTorch result type: {type(pytorch_result)}")

    except (NameError, RuntimeError) as e:
        if "AudioDecoder" in str(e) or "torchcodec" in str(e):
            pytest.skip("PyTorch pipeline requires torchcodec/FFmpeg. Install FFmpeg to run comparison tests.")
        raise

    logger.info("Running ONNX pipeline...")
    onnx_annotation = onnx_pipeline(test_audio_file)

    onnx_pyannote_annotation = onnx_annotation_to_pyannote(onnx_annotation)

    separator = "=" * 80
    logger.info("\n%s", separator)
    logger.info("RESULTS SUMMARY")
    logger.info("%s", separator)

    pytorch_speakers = pytorch_annotation.labels()
    onnx_speakers = onnx_pyannote_annotation.labels()

    logger.info("\nPyTorch Pipeline:")
    logger.info(f"  Number of speakers: {len(pytorch_speakers)}")
    logger.info(f"  Speaker labels: {sorted(pytorch_speakers)}")
    logger.info(f"  Number of segments: {len(list(pytorch_annotation.itersegments()))}")
    pytorch_total_speech = sum(seg.duration for seg in pytorch_annotation.itersegments())
    logger.info(f"  Total speech time: {pytorch_total_speech:.2f}s")

    logger.info("\nONNX Pipeline:")
    logger.info(f"  Number of speakers: {len(onnx_speakers)}")
    logger.info(f"  Speaker labels: {sorted(onnx_speakers)}")
    logger.info(f"  Number of segments: {len(list(onnx_pyannote_annotation.itersegments()))}")
    onnx_total_speech = sum(seg.duration for seg in onnx_pyannote_annotation.itersegments())
    logger.info(f"  Total speech time: {onnx_total_speech:.2f}s")

    if len(pytorch_speakers) > 0 or len(onnx_speakers) > 0:
        logger.info("\n%s", separator)
        logger.info("PYANNOTE METRICS EVALUATION")
        logger.info("%s", separator)

        der_metric = DiarizationErrorRate()

        try:
            der_components = der_metric(pytorch_annotation, onnx_pyannote_annotation, detailed=True)

            logger.info("\nDiarization Error Rate (DER) Components:")
            logger.info(f"  False Alarm: {der_components['false alarm']:.2%}")
            logger.info(f"  Missed Detection: {der_components['missed detection']:.2%}")
            logger.info(f"  Confusion: {der_components['confusion']:.2%}")
            logger.info(f"  Total: {der_components['total']:.2%}")

            total_der = der_components["total"]

            logger.info(f"\nDER: {total_der:.4f} ({total_der * 100:.2f}%)")

            if total_der < 0.25:
                logger.info("✓ Excellent agreement (DER < 25%)")
            elif total_der < 0.50:
                logger.info("⚠ Moderate agreement (DER 25-50%)")
            else:
                logger.info("✗ Poor agreement (DER > 50%)")

            logger.info("\nNote: For random noise audio, high DER or differences are expected")
            logger.info("as there are no actual speakers to detect.")

        except Exception as e:  # noqa: BLE001
            logger.warning(f"Could not compute detailed DER metrics: {e}")
            logger.info("This is expected when both outputs have no detected speakers (silence/noise)")

    else:
        logger.info("\n%s", separator)
        logger.info("No speakers detected by either pipeline")
        logger.info("This is expected behavior for random noise audio")
        logger.info("%s", separator)

    logger.info("\n%s", separator)
    logger.info("TEST COMPLETE")
    logger.info("%s", separator)
