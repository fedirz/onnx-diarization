"""Test module for understanding and verifying pyannote segmentation model behavior.

This module predominantly exists for the purposes of understanding and verifying
how the pyannote segmentation models work, particularly:

- How the powerset encoding represents speaker combinations (including no speech)
- How the model outputs are structured and converted from powerset to multilabel
- How the Inference API processes and returns segmentation data
- The equivalence between standalone and pipeline-embedded segmentation models

The tests validate the internal workings of pyannote's segmentation approach
rather than just testing the ONNX export functionality.
"""

import logging

from pyannote.audio import Inference, Model, Pipeline
from pyannote.audio.utils.powerset import Powerset
import pytest
import torch

logger = logging.getLogger(__name__)


@pytest.fixture
def standalone_model() -> Model:
    return Model.from_pretrained("pyannote/segmentation-3.0")


@pytest.fixture
def pipeline_model() -> Model:
    pipeline = Pipeline.from_pretrained("pyannote/speaker-diarization-community-1")
    return pipeline._segmentation.model  # noqa: SLF001


def test_standalone_model_powerset_structure(standalone_model: Model) -> None:
    specs = standalone_model.specifications

    logger.info(f"Model specifications: {specs}")

    assert specs.powerset is True
    assert specs.permutation_invariant is True
    assert len(specs.classes) == 3
    assert specs.classes == ["speaker#1", "speaker#2", "speaker#3"]
    assert specs.powerset_max_classes == 2
    assert specs.num_powerset_classes == 7

    powerset = Powerset(len(specs.classes), specs.powerset_max_classes)

    expected_powerset_classes = [
        set(),
        {0},
        {1},
        {2},
        {0, 1},
        {0, 2},
        {1, 2},
    ]

    assert powerset.powerset_classes == expected_powerset_classes
    assert powerset.num_powerset_classes == specs.num_powerset_classes


def test_standalone_model_output_shape(standalone_model: Model) -> None:
    model = standalone_model
    model.eval()

    duration = 10.0
    sample_rate = 16000
    num_samples = int(duration * sample_rate)

    waveform = torch.randn(1, 1, num_samples)

    with torch.no_grad():
        output = model(waveform)

    batch_size, num_frames, num_classes = output.shape

    assert batch_size == 1
    assert num_classes == model.specifications.num_powerset_classes
    assert num_frames > 0

    output_probs = torch.exp(output)
    assert torch.allclose(output_probs.sum(dim=-1), torch.ones(batch_size, num_frames), atol=1e-4)


def test_powerset_to_multilabel_conversion(standalone_model: Model) -> None:
    model = standalone_model
    model.eval()

    duration = 10.0
    sample_rate = 16000
    num_samples = int(duration * sample_rate)

    waveform = torch.randn(1, 1, num_samples)

    with torch.no_grad():
        powerset_output = model(waveform)

    num_speakers = len(model.specifications.classes)
    max_speakers_per_frame = model.specifications.powerset_max_classes

    powerset = Powerset(num_speakers, max_speakers_per_frame)

    multilabel_output = powerset.to_multilabel(powerset_output, soft=False)

    _batch_size, num_frames, num_speaker_classes = multilabel_output.shape

    logger.info(f"\nMultilabel output shape: {multilabel_output.shape}")
    logger.info(f"Speaker classes: {model.specifications.classes}")

    logger.info("\nPer-speaker statistics:")
    for i, speaker_class in enumerate(model.specifications.classes):
        speaker_probs = multilabel_output[0, :, i]
        logger.info(
            f"  {speaker_class}: min={speaker_probs.min().item():.3f}, "
            f"max={speaker_probs.max().item():.3f}, "
            f"mean={speaker_probs.mean().item():.3f}"
        )

    logger.info("\nSample frames:")
    sample_indices = [0, num_frames // 2, num_frames - 1]
    for frame_idx in sample_indices:
        frame_probs = multilabel_output[0, frame_idx]
        prob_str = ", ".join(
            [f"{speaker}={frame_probs[i].item():.3f}" for i, speaker in enumerate(model.specifications.classes)]
        )
        logger.info(f"  Frame {frame_idx}: {prob_str}")

    assert num_speaker_classes == num_speakers
    assert multilabel_output.min() >= 0.0
    assert multilabel_output.max() <= float(max_speakers_per_frame)


def test_inference_api_output(standalone_model: Model) -> None:
    inference = Inference(standalone_model)

    duration = 10.0
    sample_rate = 16000
    num_samples = int(duration * sample_rate)

    waveform = torch.randn(1, num_samples)

    file = {"waveform": waveform, "sample_rate": sample_rate}

    segmentation = inference(file)

    if len(segmentation.data.shape) == 3:
        _batch_size, num_frames, num_speakers = segmentation.data.shape
        segmentation_data = segmentation.data[0]
    else:
        num_frames, num_speakers = segmentation.data.shape
        segmentation_data = segmentation.data

    logger.info(f"\nSegmentation data shape: {segmentation_data.shape}")
    logger.info(f"Speaker classes: {standalone_model.specifications.classes}")

    logger.info("\nPer-speaker statistics:")
    for i, speaker_class in enumerate(standalone_model.specifications.classes):
        speaker_probs = segmentation_data[:, i]
        logger.info(
            f"  {speaker_class}: min={speaker_probs.min():.3f}, "
            f"max={speaker_probs.max():.3f}, "
            f"mean={speaker_probs.mean():.3f}"
        )

    logger.info("\nSample frames:")
    sample_indices = [0, num_frames // 2, num_frames - 1]
    for frame_idx in sample_indices:
        frame_probs = segmentation_data[frame_idx]
        prob_str = ", ".join(
            [f"{speaker}={frame_probs[i]:.3f}" for i, speaker in enumerate(standalone_model.specifications.classes)]
        )
        logger.info(f"  Frame {frame_idx}: {prob_str}")

    assert num_speakers == len(standalone_model.specifications.classes)
    assert num_frames > 0
    assert segmentation_data.min() >= 0.0
    assert segmentation_data.max() <= 1.0


def test_pipeline_model_structure(pipeline_model: Model) -> None:
    specs = pipeline_model.specifications

    logger.info(f"Model specifications: {specs}")

    assert specs.powerset is True
    assert specs.permutation_invariant is True
    assert len(specs.classes) == 3
    assert specs.classes == ["speaker#1", "speaker#2", "speaker#3"]
    assert specs.powerset_max_classes == 2
    assert specs.num_powerset_classes == 7


def test_pipeline_vs_standalone_model_equivalence(standalone_model: Model, pipeline_model: Model) -> None:
    specs1 = pipeline_model.specifications
    specs2 = standalone_model.specifications

    assert specs1.classes == specs2.classes
    assert specs1.num_powerset_classes == specs2.num_powerset_classes
    assert specs1.powerset_max_classes == specs2.powerset_max_classes
    assert specs1.powerset == specs2.powerset
    assert specs1.permutation_invariant == specs2.permutation_invariant
