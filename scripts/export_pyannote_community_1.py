import logging
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from pyannote.audio import Model
import torch

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

SAMPLE_RATE = 16000
SPEAKER_DIARIZATION_COMMUNITY_1_MODEL = "pyannote/speaker-diarization-community-1"


def export_embedding_to_onnx(output_path: str = "embedding.onnx", duration_seconds: int = 2) -> None:
    logger.info(f"Loading embedding model from {SPEAKER_DIARIZATION_COMMUNITY_1_MODEL}...")

    model = Model.from_pretrained(SPEAKER_DIARIZATION_COMMUNITY_1_MODEL, subfolder="embedding")
    assert model is not None, "Failed to load the embedding model"
    _ = model.eval()

    logger.info(f"Model type: {type(model).__name__}")
    logger.info(f"Model output dimension: {model.dimension}")

    batch_size = 1
    num_channels = 1
    num_samples = SAMPLE_RATE * duration_seconds
    dummy_input_audio = torch.randn(batch_size, num_channels, num_samples)

    logger.info(f"Dummy audio input shape: {dummy_input_audio.shape}")

    with torch.no_grad():
        dummy_fbank = model.compute_fbank(dummy_input_audio)
        logger.info(f"Fbank features shape: {dummy_fbank.shape}")

    class ResNetWrapper(torch.nn.Module):
        def __init__(self, resnet: torch.nn.Module) -> None:
            super().__init__()
            self.resnet = resnet

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            output = self.resnet(x)
            if isinstance(output, tuple):
                return output[1]
            return output

    resnet_wrapper = ResNetWrapper(model.resnet)
    resnet_wrapper.eval()

    with torch.no_grad():
        dummy_output = resnet_wrapper(dummy_fbank)
        logger.info(f"Model output shape: {dummy_output.shape}")

    logger.info("Exporting ResNet embedding model to ONNX...")

    dummy_fbank_input = torch.randn(1, dummy_fbank.shape[1], dummy_fbank.shape[2])

    dynamic_axes = {
        "input": {0: "batch_size", 1: "num_frames"},
        "output": {0: "batch_size"},
    }

    _ = torch.onnx.export(
        resnet_wrapper,
        dummy_fbank_input,
        output_path,
        export_params=True,
        opset_version=17,
        do_constant_folding=True,
        input_names=["input"],
        output_names=["output"],
        dynamic_axes=dynamic_axes,
        verbose=False,
        dynamo=False,
    )

    logger.info(f"Model exported to: {output_path}")

    logger.info("Verifying ONNX model...")
    onnx_model = onnx.load(output_path)
    onnx.checker.check_model(onnx_model)
    logger.info("ONNX model verification successful!")

    logger.info(f"ONNX model inputs: {[inp.name for inp in onnx_model.graph.input]}")
    logger.info(f"ONNX model outputs: {[out.name for out in onnx_model.graph.output]}")

    logger.info("Testing ONNX model inference...")
    ort_session = ort.InferenceSession(output_path)

    ort_inputs = {ort_session.get_inputs()[0].name: dummy_fbank_input.numpy()}
    ort_outputs = ort_session.run(None, ort_inputs)
    embeddings = ort_outputs[0]
    assert isinstance(embeddings, np.ndarray)

    logger.info(f"ONNX Runtime output shape: {embeddings.shape}")

    with torch.no_grad():
        pytorch_output_for_comparison = resnet_wrapper(dummy_fbank_input)

    diff = torch.abs(pytorch_output_for_comparison - torch.from_numpy(embeddings)).max()
    logger.info(f"Max difference between PyTorch and ONNX outputs: {diff:.6f}")

    if diff < 1e-5:
        logger.info("ONNX export successful - outputs match!")
    else:
        logger.warning(f"Large difference between outputs: {diff}")


def export_segmentation_to_onnx(output_path: str = "segmentation.onnx", duration_seconds: int = 10) -> None:
    logger.info(f"Loading segmentation model from {SPEAKER_DIARIZATION_COMMUNITY_1_MODEL}...")

    model = Model.from_pretrained(SPEAKER_DIARIZATION_COMMUNITY_1_MODEL, subfolder="segmentation")
    assert model is not None, "Failed to load the segmentation model"
    _ = model.eval()

    logger.info(f"Model type: {type(model).__name__}")

    if hasattr(model, "specifications"):
        specs = model.specifications
        logger.info(f"Model specifications: {specs}")
        if specs.duration:
            duration_seconds = int(specs.duration)
            logger.info(f"Using model-specified duration: {duration_seconds}s")

    batch_size = 1
    num_channels = 1
    num_samples = SAMPLE_RATE * duration_seconds
    dummy_input = torch.randn(batch_size, num_channels, num_samples)

    logger.info(f"Dummy input shape: {dummy_input.shape}")

    class SegmentationWrapper(torch.nn.Module):
        def __init__(self, model: torch.nn.Module) -> None:
            super().__init__()
            self.model = model

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.model(x)

    wrapped_model = SegmentationWrapper(model)
    wrapped_model.eval()

    with torch.no_grad():
        dummy_output = wrapped_model(dummy_input)
        logger.info(f"Model output shape: {dummy_output.shape}")

    logger.info("Exporting model to ONNX...")

    dynamic_axes = {
        "input": {0: "batch_size"},
        "output": {0: "batch_size"},
    }

    _ = torch.onnx.export(
        wrapped_model,
        dummy_input,
        output_path,
        export_params=True,
        opset_version=17,
        do_constant_folding=True,
        input_names=["input"],
        output_names=["output"],
        dynamic_axes=dynamic_axes,
        verbose=False,
        dynamo=False,
    )

    logger.info(f"Model exported to: {output_path}")

    logger.info("Verifying ONNX model...")
    onnx_model = onnx.load(output_path)
    onnx.checker.check_model(onnx_model)
    logger.info("ONNX model verification successful!")

    logger.info(f"ONNX model inputs: {[inp.name for inp in onnx_model.graph.input]}")
    logger.info(f"ONNX model outputs: {[out.name for out in onnx_model.graph.output]}")

    logger.info("Testing ONNX model inference...")
    ort_session = ort.InferenceSession(output_path)

    ort_inputs = {ort_session.get_inputs()[0].name: dummy_input.numpy()}
    ort_outputs = ort_session.run(None, ort_inputs)
    segmentation = ort_outputs[0]
    assert isinstance(segmentation, np.ndarray)

    logger.info(f"ONNX Runtime output shape: {segmentation.shape}")

    diff = torch.abs(dummy_output - torch.from_numpy(segmentation)).max()
    logger.info(f"Max difference between PyTorch and ONNX outputs: {diff:.6f}")

    if diff < 1e-5:
        logger.info("ONNX export successful - outputs match!")
    else:
        logger.warning(f"Large difference between outputs: {diff}")


def export_plda_info(output_dir: str | Path = ".") -> None:
    import shutil

    from huggingface_hub import hf_hub_download

    logger.info(f"Loading PLDA model from {SPEAKER_DIARIZATION_COMMUNITY_1_MODEL}...")
    logger.info("Note: PLDA does not require ONNX export as it uses pure NumPy operations")
    logger.info("The PLDA model consists of linear algebra operations (centering, LDA, whitening)")
    logger.info("that can be directly implemented in any language without ONNX")

    plda_file = hf_hub_download(SPEAKER_DIARIZATION_COMMUNITY_1_MODEL, "plda/plda.npz")
    xvec_file = hf_hub_download(SPEAKER_DIARIZATION_COMMUNITY_1_MODEL, "plda/xvec_transform.npz")

    plda_data = np.load(plda_file)
    xvec_data = np.load(xvec_file)

    logger.info(f"PLDA keys: {list(plda_data.keys())}")
    logger.info(f"XVec transform keys: {list(xvec_data.keys())}")

    mu = plda_data["mu"]
    tr = plda_data["tr"]
    psi = plda_data["psi"]
    mean1 = xvec_data["mean1"]
    mean2 = xvec_data["mean2"]
    lda = xvec_data["lda"]

    logger.info(f"mu shape: {mu.shape}")
    logger.info(f"tr shape: {tr.shape}")
    logger.info(f"psi shape: {psi.shape}")
    logger.info(f"mean1 shape: {mean1.shape}")
    logger.info(f"mean2 shape: {mean2.shape}")
    logger.info(f"lda shape: {lda.shape}")

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    plda_dest = output_path / "plda.npz"
    xvec_dest = output_path / "xvec_transform.npz"

    shutil.copy(plda_file, plda_dest)
    shutil.copy(xvec_file, xvec_dest)

    logger.info(f"Copied PLDA files to: {output_path}")
    logger.info("  - plda.npz")
    logger.info("  - xvec_transform.npz")
    logger.info("")
    logger.info("PLDA Transform Pipeline (NumPy):")
    logger.info("  1. xvec_tf: L2 norm -> center(mean1) -> LDA -> L2 norm -> center(mean2)")
    logger.info("  2. plda_tf: center(mu) -> matmul(tr.T) -> truncate to lda_dim")
    logger.info("  3. For VBx clustering, use the transformed features with psi (eigenvalues)")
    logger.info("")
    logger.info("Reference: pyannote.audio.utils.vbx.vbx_setup() for implementation details")


if __name__ == "__main__":
    output_dir = Path(__file__).parent / "models"
    output_dir.mkdir(parents=True, exist_ok=True)

    logger.info("Exporting embedding model...")
    export_embedding_to_onnx(str(output_dir / "embedding_community_1.onnx"))

    logger.info("\nCopying PLDA model files...")
    export_plda_info(str(output_dir))

    logger.info("\nExporting segmentation model...")
    export_segmentation_to_onnx(str(output_dir / "segmentation_community_1.onnx"))

    logger.info("\nAll exports completed!")
