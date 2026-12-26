"""Validate a Task 3 prediction ZIP/JSONL without access to gold labels."""
import argparse
import json
from pathlib import Path
from metrics import read_jsonl, read_submission, validate_predictions


def main():
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("submission", help="Your ZIP or predictions.jsonl")
    parser.add_argument("--inputs", default=str(here / "data/dev_inputs.jsonl"))
    parser.add_argument("--labels", default=str(here / "labels.json"))
    args = parser.parse_args()
    expected = read_jsonl(args.inputs)
    labels = json.loads(Path(args.labels).read_text())["intervention"]
    predictions = read_submission(args.submission)
    validate_predictions(predictions, expected, labels)
    print("VALID: {} predictions, all expected IDs present exactly once".format(len(predictions)))


if __name__ == "__main__":
    main()
