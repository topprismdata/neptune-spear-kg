"""Score your own labeled validation data; gold is not included in this kit."""
import argparse
import json
from metrics import read_jsonl, read_submission, score_rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("submission")
    parser.add_argument("--gold", required=True, help="Your own labeled JSONL reference")
    args = parser.parse_args()
    primary, diagnostics = score_rows(read_jsonl(args.gold), read_submission(args.submission))
    print(json.dumps({"primary": primary, "diagnostics": diagnostics}, indent=2, allow_nan=False))
