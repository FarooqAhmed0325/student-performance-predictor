"""Command-line entry point: train the model and export model.pkl / scaler.pkl.

Examples (run from the ``model_training`` folder):

    python train.py                                  # synthetic data -> ../backend/artifacts
    python train.py --data my_students.csv           # your own CSV
    python train.py --save-dataset data/students_synthetic.csv
    python train.py --model random_forest            # force a model instead of 'auto'
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from dataset import DatasetError, generate_synthetic_dataset, load_dataset
from modeling import MODEL_CHOICES, TrainingError, train_and_export

DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parents[1] / "backend" / "artifacts"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--data", type=Path, help="CSV with study_hours, attendance_percentage, quiz_marks, performance_category. Omit to use synthetic data.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR, help="Where to write model.pkl, scaler.pkl, metadata.json (default: %(default)s)")
    parser.add_argument("--model", choices=MODEL_CHOICES, default="auto", help="Model to export (default: best by cross-validation)")
    parser.add_argument("--n-samples", type=int, default=3000, help="Rows of synthetic data to generate (default: %(default)s)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default: %(default)s)")
    parser.add_argument("--save-dataset", type=Path, help="Also write the (synthetic) dataset to this CSV path")
    parser.add_argument("--no-quality-gate", action="store_true", help="Export even if the model barely beats the baseline (not recommended)")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    log = logging.getLogger("train")

    try:
        if args.data:
            df = load_dataset(args.data)
            source = f"csv:{args.data.name}"
        else:
            df = generate_synthetic_dataset(args.n_samples, args.seed)
            source = "synthetic"
            log.warning("Using SYNTHETIC data: metrics describe the generator's rule, not real students.")
            if args.save_dataset:
                args.save_dataset.parent.mkdir(parents=True, exist_ok=True)
                df.to_csv(args.save_dataset, index=False)
                log.info("Dataset saved to %s", args.save_dataset)

        metadata = train_and_export(
            df,
            args.output_dir,
            model_choice=args.model,
            random_state=args.seed,
            data_source=source,
            enforce_quality_gate=not args.no_quality_gate,
        )
    except (DatasetError, TrainingError) as error:
        log.error("%s", error)
        return 1

    test = metadata["metrics"]["test"]
    print("\n=== Test-set results (held out, evaluated once) ===")
    print(f"Model      : {metadata['model_name']} {metadata['hyperparameters']}")
    print(f"Accuracy   : {test['accuracy']:.3f}")
    print(f"Macro P/R/F1: {test['precision_macro']:.3f} / {test['recall_macro']:.3f} / {test['f1_macro']:.3f}")
    for label, row in test["per_class"].items():
        print(f"  {label:<10} P={row['precision']:.3f} R={row['recall']:.3f} F1={row['f1']:.3f} (n={row['support']})")
    print(f"Baseline macro-F1 (most frequent class): {metadata['metrics']['baseline_test']['f1_macro']:.3f}")
    print(f"Artifacts  : {args.output_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
