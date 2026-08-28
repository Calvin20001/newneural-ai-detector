"""
CLI entrypoint for one-off text classification.
"""
import argparse
import os
import sys

from src.vendor_detect.infer import load_detector, classify


def main():
    parser = argparse.ArgumentParser(description="One-off text classification for the AI detector.")
    parser.add_argument("text", type=str, help="The text to classify.")
    parser.add_argument(
        "--model-path",
        type=str,
        default=os.environ.get("DETECTOR_MODEL_PATH"),
        help="Path to the detector artifact. Defaults to the DETECTOR_MODEL_PATH env var.",
    )
    parser.add_argument("--device", type=str, default=None, help="Device to use for LUAR (e.g., 'cpu', 'cuda').")

    args = parser.parse_args()

    if not args.model_path:
        print("Error: --model-path or DETECTOR_MODEL_PATH environment variable is required.", file=sys.stderr)
        sys.exit(1)

    try:
        artifact = load_detector(args.model_path, device=args.device)
    except Exception as e:
        print(f"Error loading detector: {e}", file=sys.stderr)
        sys.exit(1)

    result = classify(artifact, args.text)

    print(f"p_human: {result.p_human:.4f}")
    print(f"p_ai: {result.p_ai:.4f}")
    print(f"confidence_band: {result.confidence_band}")


if __name__ == "__main__":
    main()
