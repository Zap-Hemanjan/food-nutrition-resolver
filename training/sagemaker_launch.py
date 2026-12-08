"""Run training/finetune_lora.py as an Amazon SageMaker training job.

  pip install sagemaker
  aws s3 cp data/sft/ s3://<bucket>/food-nutrition/sft/ --recursive
  python training/sagemaker_launch.py --role arn:aws:iam::<acct>:role/<SageMakerExecutionRole> \
      --train-s3 s3://<bucket>/food-nutrition/sft/ --output-s3 s3://<bucket>/food-nutrition/models/

The job installs training/requirements.txt on top of the Hugging Face PyTorch training container.
The trained adapter lands in <output-s3>/<job>/output/model.tar.gz; untar it into
models/finetuned-decomposer and point FINETUNED_MODEL at it (or serve it with vLLM).

Container versions change; list current ones with
  python -c "from sagemaker import image_uris; print(image_uris.retrieve('huggingface', region='us-east-1', \
version='4.36.0', base_framework_version='pytorch2.1.0', image_scope='training', instance_type='ml.g5.2xlarge'))"
or pass --image-uri explicitly.
"""

from __future__ import annotations

import argparse
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--role", required=True, help="SageMaker execution role ARN")
    ap.add_argument("--train-s3", required=True, help="S3 prefix holding train.jsonl and val.jsonl")
    ap.add_argument("--output-s3", required=True)
    ap.add_argument("--base-model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--instance-type", default="ml.g5.2xlarge")
    ap.add_argument("--epochs", type=float, default=3)
    ap.add_argument("--image-uri", help="override the training container")
    ap.add_argument("--transformers-version", default="4.36.0")
    ap.add_argument("--pytorch-version", default="2.1.0")
    ap.add_argument("--py-version", default="py310")
    ap.add_argument("--spot", action="store_true", help="use managed spot instances (cheaper, can be interrupted)")
    ap.add_argument("--hf-token", help="only needed for gated base models")
    ap.add_argument("--wait", action="store_true")
    args = ap.parse_args()

    from sagemaker.huggingface import HuggingFace

    version_kwargs = (
        {"image_uri": args.image_uri}
        if args.image_uri
        else {
            "transformers_version": args.transformers_version,
            "pytorch_version": args.pytorch_version,
            "py_version": args.py_version,
        }
    )
    estimator = HuggingFace(
        entry_point="finetune_lora.py",
        source_dir=str(Path(__file__).resolve().parent),  # ships training/ incl. requirements.txt
        role=args.role,
        instance_type=args.instance_type,
        instance_count=1,
        output_path=args.output_s3,
        hyperparameters={"base-model": args.base_model, "epochs": args.epochs, "gradient-checkpointing": ""},
        environment={"HF_TOKEN": args.hf_token} if args.hf_token else {},
        use_spot_instances=args.spot,
        max_run=6 * 3600,
        max_wait=8 * 3600 if args.spot else None,
        **version_kwargs,
    )
    estimator.fit({"train": args.train_s3}, wait=args.wait)
    print(f"started training job: {estimator.latest_training_job.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
