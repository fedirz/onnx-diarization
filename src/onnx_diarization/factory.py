from pathlib import Path

import onnxruntime as ort

from onnx_diarization.clustering.plda import PLDATransform, load_xvex_and_plda_data
from onnx_diarization.embedding import WeSpeakerEmbeddingModel
from onnx_diarization.fbank import FbankExtractor
from onnx_diarization.pipeline import SpeakerDiarizationPipeline
from onnx_diarization.segmentation import PyannnoteSegmentation


def create_pipeline(
    segmentation_model_path: Path | str,
    embedding_model_path: Path | str,
    segmentation_duration: float = 10.0,
    segmentation_step: float = 0.1,
    clustering_threshold: float = 0.6,
    embedding_batch_size: int = 128,
    embedding_exclude_overlap: bool = False,
) -> SpeakerDiarizationPipeline:
    """
    Factory function to create a complete speaker diarization pipeline.

    This convenience function creates all necessary components (sessions, models,
    and pipeline) with sensible defaults.

    Args:
        segmentation_model_path: Path to segmentation ONNX model
        embedding_model_path: Path to embedding ONNX model
        segmentation_duration: Duration of segmentation chunks in seconds
        segmentation_step: Step size as fraction of duration
        clustering_threshold: Threshold for speaker clustering
        embedding_batch_size: Batch size for embedding extraction
        embedding_exclude_overlap: Whether to exclude overlapping speech

    Returns:
        Fully configured SpeakerDiarizationPipeline instance
    """
    segmentation_session = ort.InferenceSession(segmentation_model_path)
    segmentation_model = PyannnoteSegmentation(
        segmentation_session, duration=segmentation_duration, step=segmentation_duration * segmentation_step
    )
    embedding_model_session = ort.InferenceSession(embedding_model_path)
    fbank_extractor = FbankExtractor(sample_rate=16000)
    embedding_model = WeSpeakerEmbeddingModel(embedding_model_session, fbank_extractor)

    # Load PLDA and x-vector transform data
    xvec_data, plda_data = load_xvex_and_plda_data()
    plda = PLDATransform(xvec_data, plda_data)

    # Create pipeline
    return SpeakerDiarizationPipeline(
        segmentation=segmentation_model,
        embedding=embedding_model,
        plda=plda,
        clustering_threshold=clustering_threshold,
        embedding_batch_size=embedding_batch_size,
        embedding_exclude_overlap=embedding_exclude_overlap,
    )
