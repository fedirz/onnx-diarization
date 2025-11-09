"""Compare RTTM hypothesis files against reference files.

This script compares diarization outputs in RTTM format against ground truth
annotations and computes Diarization Error Rate (DER) metrics. Supports
comparing multiple hypothesis sets simultaneously.

Usage:
    # Single hypothesis comparison (JSON output)
    python scripts/compare_rttm.py \
        --reference reference/*.rttm \
        --hypothesis hypothesis/*.rttm

    # Compare multiple hypotheses
    python scripts/compare_rttm.py \
        --reference reference/a.rttm reference/b.rttm \
        --hypothesis hypothesis1/a.rttm hypothesis1/b.rttm \
        --hypothesis hypothesis2/a.rttm hypothesis2/b.rttm
"""

import argparse
import json
import logging
from pathlib import Path

from pyannote.database.util import load_rttm
from pyannote.metrics.diarization import DiarizationErrorRate

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


def load_rttm_file_list(rttm_files: list[Path]) -> dict[str, dict]:
    """Load all RTTM files from a list of file paths."""
    annotations = {}

    for rttm_file in rttm_files:
        if not rttm_file.exists():
            logger.warning(f"RTTM file not found: {rttm_file}")
            continue

        file_annotations = load_rttm(str(rttm_file))
        annotations.update(file_annotations)

    return annotations


def compute_metrics(
    references: dict,
    hypotheses: dict,
) -> dict[str, dict]:
    """Compute diarization metrics for all files."""
    results = {}
    metric = DiarizationErrorRate()

    for uri, reference in references.items():
        if uri not in hypotheses:
            logger.warning(f"No hypothesis found for {uri}, skipping")
            continue

        hypothesis = hypotheses[uri]

        try:
            components = metric(reference, hypothesis, detailed=True)

            results[uri] = {
                "der_total": components["diarization error rate"],
                "der_false_alarm": components["false alarm"],
                "der_missed_detection": components["missed detection"],
                "der_confusion": components["confusion"],
            }

            logger.info(f"{uri}: DER = {components['diarization error rate']:.4f}")

        except Exception as e:
            logger.exception(f"Error computing metrics for {uri}")
            results[uri] = {"error": str(e)}

    return results


def build_json_output(hypothesis_results_list: list[dict]) -> dict:
    """Build JSON output structure from hypothesis results."""
    all_files = sorted(set().union(*[set(h.keys()) for h in hypothesis_results_list]))

    per_file = []
    for file_id in all_files:
        file_data = {"file": file_id, "hypotheses": []}

        for hyp_idx, hyp_results in enumerate(hypothesis_results_list):
            if file_id not in hyp_results:
                continue

            result = hyp_results[file_id]
            if "error" in result:
                file_data["hypotheses"].append({"hypothesis_id": hyp_idx, "error": result["error"]})
            else:
                file_data["hypotheses"].append(
                    {
                        "hypothesis_id": hyp_idx,
                        "der": result["der_total"],
                        "false_alarm": result["der_false_alarm"],
                        "missed_detection": result["der_missed_detection"],
                        "confusion": result["der_confusion"],
                    }
                )

        per_file.append(file_data)

    aggregate = []
    for hyp_idx, hyp_results in enumerate(hypothesis_results_list):
        successful_results = [r for r in hyp_results.values() if "error" not in r]

        if successful_results:
            aggregate.append(
                {
                    "hypothesis_id": hyp_idx,
                    "mean_der": sum(r["der_total"] for r in successful_results) / len(successful_results),
                    "mean_false_alarm": sum(r["der_false_alarm"] for r in successful_results) / len(successful_results),
                    "mean_missed_detection": sum(r["der_missed_detection"] for r in successful_results)
                    / len(successful_results),
                    "mean_confusion": sum(r["der_confusion"] for r in successful_results) / len(successful_results),
                    "num_files": len(successful_results),
                }
            )

    comparison = None
    if len(aggregate) >= 2:
        mean_ders = [agg["mean_der"] for agg in aggregate]
        comparison = {
            "mean_difference": mean_ders[0] - mean_ders[1],
            "abs_mean_difference": abs(mean_ders[0] - mean_ders[1]),
        }

    return {
        "summary": {
            "num_files": len(all_files),
            "num_hypothesis_groups": len(hypothesis_results_list),
            "hypothesis_labels": [f"Hypothesis {i}" for i in range(len(hypothesis_results_list))],
        },
        "per_file": per_file,
        "aggregate": aggregate,
        "comparison": comparison,
    }


def write_json_output(data: dict, output_file: Path | None) -> None:
    """Write JSON output to file or stdout."""
    json_str = json.dumps(data, indent=2)

    if output_file:
        output_file.write_text(json_str)
        logger.info(f"JSON output written to {output_file}")
    else:
        print(json_str)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare RTTM outputs against reference files",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    parser.add_argument(
        "--reference",
        type=Path,
        nargs="+",
        required=True,
        help="Reference RTTM files",
    )

    parser.add_argument(
        "--hypothesis",
        type=Path,
        nargs="+",
        action="append",
        required=True,
        help="Hypothesis RTTM files (can be specified multiple times for comparison)",
    )

    parser.add_argument(
        "--output",
        type=Path,
        help="Output file (default: stdout)",
    )

    args = parser.parse_args()

    logger.info(f"Loading {len(args.reference)} reference files")
    references = load_rttm_file_list(args.reference)

    if not references:
        error_output = {"error": "No reference RTTM files found"}
        write_json_output(error_output, args.output)
        return

    hypothesis_results_list = []

    for hyp_idx, hyp_files in enumerate(args.hypothesis):
        logger.info(f"Loading hypothesis {hyp_idx} with {len(hyp_files)} files")
        hypotheses = load_rttm_file_list(hyp_files)

        if not hypotheses:
            logger.warning(f"No hypothesis files loaded for hypothesis {hyp_idx}")
            continue

        results = compute_metrics(references, hypotheses)
        hypothesis_results_list.append(results)

    if not hypothesis_results_list:
        error_output = {"error": "No hypothesis RTTM files found"}
        write_json_output(error_output, args.output)
        return

    json_output = build_json_output(hypothesis_results_list)
    write_json_output(json_output, args.output)


if __name__ == "__main__":
    main()
