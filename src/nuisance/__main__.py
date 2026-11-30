import argparse
from pathlib import Path

from .encoding import MODEL, REVISION, encode
from .experiment import BENCHMARK_ONLY, METHODS, fit


def main():
    cli = argparse.ArgumentParser(description="STAT 260 prompt embeddings and cross-fitted outcome models")
    commands = cli.add_subparsers(dest="command", required=True)
    enc = commands.add_parser("encode", help="cache frozen prompt-text embeddings")
    run = commands.add_parser("fit", help="export cross-fitted outcome predictions")
    for cmd in (enc, run):
        cmd.add_argument("--prompts", type=Path, required=True)
        cmd.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    enc.add_argument("--cache", type=Path, required=True)
    run.add_argument("--cache", type=Path, help="required for methods that use frozen text embeddings")
    enc.add_argument("--encoder", default=MODEL)
    enc.add_argument("--revision", default=REVISION)
    enc.add_argument("--max-tokens", type=int, default=256)
    enc.add_argument("--batch-size", type=int, default=64)
    enc.add_argument("--pooling", choices=("mean", "cls"),
                     help="defaults to CLS for BGE-M3 and attention-mask mean for other encoders")
    enc.add_argument("--embeddings-out", type=Path, help="also export the embedding handoff as Parquet")
    enc.set_defaults(action=encode)
    run.add_argument("--manifest", type=Path, required=True)
    run.add_argument("--folds", type=Path, help="authoritative fold map for Max's masked-table format")
    run.add_argument("--predict-test", action="store_true",
                     help="fit on all development rows and score test prompts in the fold map")
    run.add_argument("--out", type=Path, required=True)
    run.add_argument("--methods", nargs="+", choices=[BENCHMARK_ONLY, *METHODS], default=METHODS)
    run.add_argument("--config", type=Path, help="JSON overrides for fixed model settings")
    run.add_argument("--data-kind", choices=("real", "synthetic"), default="real")
    run.add_argument("--outcome", choices=("binary", "fractional"), default="binary")
    run.add_argument("--scheme", help="select one assignment_scheme")
    run.add_argument("--seed", help="select one supplied seed")
    run.add_argument("--first-config", action="store_true", help="run first scheme/seed in string sort order")
    run.add_argument("--dev-label", default="dev")
    run.add_argument("--heldout-label", default="test")
    run.set_defaults(action=fit)
    args = cli.parse_args()
    if getattr(args, "first_config", False) and (args.scheme is not None or args.seed is not None):
        cli.error("--first-config cannot be combined with --scheme or --seed")
    if getattr(args, "predict_test", False) and not args.folds:
        cli.error("--predict-test requires --folds")
    if args.command == "fit" and set(args.methods) & set(METHODS) and not args.cache:
        cli.error("--cache is required for embedding methods")
    try:
        args.action(args)
    except FileNotFoundError as error:
        cli.exit(1, f"Missing file: {error.filename or error}\n")
    except ModuleNotFoundError as error:
        if error.name != "transformers":
            raise
        cli.exit(1, "The real encoder requires Transformers. Install the project requirements in this Python environment.\n")


if __name__ == "__main__":
    main()
