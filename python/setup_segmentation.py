"""Download optional published segmentation weights with pinned SHA256 checks."""
import argparse
import json
import sys
from studio_segmentation import install_model


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model",choices=["pphumanseg","deeplabv3_mobilenet"],default="pphumanseg")
    args=parser.parse_args()
    try:
        print(json.dumps(install_model(model=args.model),indent=2))
    except Exception as error:
        print(f"error: {error}",file=sys.stderr)
        return 1
    return 0


if __name__=="__main__":
    raise SystemExit(main())
