"""Install only explicitly requested, checksum-pinned optional model weights."""
import argparse
import json
from studio_segmentation import MODEL_SPECS,install_model as install_segmentation
from studio_models import MODEL_REGISTRY,install_model


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model",required=True,choices=[*MODEL_SPECS,*MODEL_REGISTRY])
    args=parser.parse_args()
    try:
        result=install_segmentation(model=args.model) if args.model in MODEL_SPECS else install_model(args.model)
        print(json.dumps(result,indent=2,allow_nan=False))
    except (ValueError,OSError) as error:
        parser.exit(1,f"Model installation failed: {error}\n")


if __name__=="__main__":main()
