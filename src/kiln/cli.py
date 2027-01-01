"""Command-line entry point for kiln."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from kiln.batch import generate_batch, load_prompts, write_jsonl
from kiln.checkpoints import list_adapters, resolve_adapter
from kiln.notes import load_note, save_note
from kiln.compare import compare_rows, load_batch_rows
from kiln.config import DEFAULT_CONFIG, TrainConfig, load_config
from kiln.data import prepare_dataset
from kiln.evaluate import DEFAULT_METRICS, DEFAULT_SUITE_REPORT, evaluate_config, evaluate_suite
from kiln.eval_cases import get_eval_case, list_eval_cases
from kiln.prompts import load_suite, reset_suite, save_suite
from kiln.export import load_metrics, write_export
from kiln.generate import (
    DEFAULT_REPETITION_PENALTY,
    DEFAULT_STOP,
    DEFAULT_TOP_P,
    GenerationRequest,
    Generator,
    StubGenerator,
)
from kiln.compare_generations import compare_generations
from kiln.decode_presets import delete_preset, get_preset, load_presets, save_preset
from kiln.firings import get_firing, load_firings, record_firing
from kiln.generation_export import write_generation_export
from kiln.history import load_run
from kiln.inspect import DEFAULT_QUALITY, inspect_dataset
from kiln.preview import DEFAULT_PREVIEW_LIMIT, preview_dataset
from kiln.recent import remember_prompt
from kiln.run_log import latest_run_log
from kiln.search import search_prompts
from kiln.paths import DEFAULT_INSTRUCTIONS, DEFAULT_STATS, DEFAULT_TRAIN, DEFAULT_VAL
from kiln.serve import create_app, load_generator
from kiln.summary import build_run_summary
from kiln.templates import list_templates, render_template
from kiln.variables import fill_prompt, load_variables, save_variables
from kiln.tokenize_preview import preview_tokens
from kiln.task_bench import DEFAULT_ABLATION, DEFAULT_BASELINE, DEFAULT_RECIPE, DEFAULT_RESULTS, run_benchmark
from kiln.task_data import TASK_DIR, describe_task, write_splits
from kiln.task_metrics import score_file
from kiln.train import train_lora


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="kiln",
        description="Prepare data, LoRA-train, evaluate, and serve a small CPU language model.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    prepare = sub.add_parser("prepare", help="Format the instruction JSONL, write splits, and report token stats.")
    prepare.add_argument("--input", type=Path, default=DEFAULT_INSTRUCTIONS)
    prepare.add_argument("--train-path", type=Path, default=DEFAULT_TRAIN)
    prepare.add_argument("--val-path", type=Path, default=DEFAULT_VAL)
    prepare.add_argument("--stats-path", type=Path, default=DEFAULT_STATS)
    prepare.add_argument("--model-name", default="sshleifer/tiny-gpt2")
    prepare.add_argument("--val-ratio", type=float, default=0.2)
    prepare.add_argument("--seed", type=int, default=17)
    prepare.add_argument("--max-length", type=int, default=256)

    inspect = sub.add_parser("inspect", help="Check the instruction JSONL for duplicates, length, and prompt mix.")
    inspect.add_argument("--input", type=Path, default=DEFAULT_INSTRUCTIONS)
    inspect.add_argument("--report-path", type=Path, default=DEFAULT_QUALITY)

    preview = sub.add_parser("preview", help="Preview training examples and the train/eval split before a run.")
    preview.add_argument("--input", type=Path, default=DEFAULT_INSTRUCTIONS)
    preview.add_argument("--train-path", type=Path, default=DEFAULT_TRAIN)
    preview.add_argument("--val-path", type=Path, default=DEFAULT_VAL)
    preview.add_argument("--val-ratio", type=float, default=0.2)
    preview.add_argument("--seed", type=int, default=17)
    preview.add_argument("--limit", type=int, default=DEFAULT_PREVIEW_LIMIT)

    task = sub.add_parser("task", help="Describe the focused command-parsing task or rebuild its splits.")
    task.add_argument("--build", action="store_true", help="Regenerate the train, dev, and test splits.")
    task.add_argument("--root", type=Path, default=TASK_DIR)

    score = sub.add_parser("task-score", help="Score a JSONL file of {id, output} predictions on the focused task.")
    score.add_argument("--predictions", type=Path, required=True)
    score.add_argument("--split", choices=("train", "dev", "test"), default="test")
    score.add_argument("--root", type=Path, default=TASK_DIR)
    score.add_argument("--rows", action="store_true", help="Include the score for every example.")

    bench = sub.add_parser("task-bench", help="Compare baselines and LoRA recipes on the focused task.")
    bench.add_argument("--baseline", type=Path, default=DEFAULT_BASELINE)
    bench.add_argument("--ablation", type=Path, default=DEFAULT_ABLATION)
    bench.add_argument("--recipe", type=Path, default=DEFAULT_RECIPE)
    bench.add_argument("--split", choices=("dev", "test"), default="test")
    bench.add_argument("--output", type=Path, default=DEFAULT_RESULTS)
    bench.add_argument("--train", action="store_true", help="Train every adapter before scoring.")
    bench.add_argument("--seed", type=int, default=None, help="Override the training seed.")
    bench.add_argument("--limit", type=int, default=None, help="Score only the first N examples.")

    train = sub.add_parser("train", help="LoRA fine-tune the configured causal LM on CPU.")
    train.add_argument("--config", type=Path, default=DEFAULT_CONFIG)

    runs = sub.add_parser("runs", help="Print the last train summary and loss history for a config.")
    runs.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    runs.add_argument("--adapter", default=None, help="Saved adapter id or checkpoints/ path.")

    log = sub.add_parser("log", help="Print the latest training log.")
    log.add_argument("--adapter", default=None, help="Saved adapter id or checkpoints/ path.")

    checkpoints = sub.add_parser("checkpoints", help="List saved LoRA adapters under checkpoints/.")
    checkpoints.add_argument("--root", type=Path, default=None, help="Directory to scan. Defaults to checkpoints/.")

    notes = sub.add_parser("notes", help="Read or write a short note on a saved adapter.")
    notes.add_argument("--adapter", required=True, help="Saved adapter id or checkpoints/ path.")
    notes.add_argument("--text", default=None, help="Replacement note. Omit to print the current note.")
    notes.add_argument("--root", type=Path, default=None, help="Directory that holds saved adapters.")

    summary = sub.add_parser("summary", help="Print data, train settings, last eval, and serve status for an adapter.")
    summary.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    summary.add_argument("--adapter", default=None, help="Saved adapter id or checkpoints/ path.")

    evaluate = sub.add_parser("evaluate", help="Compare base vs adapter loss and write a generation report.")
    evaluate.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    evaluate.add_argument("--adapter", default=None, help="Saved adapter id or checkpoints/ path.")
    evaluate.add_argument("--max-new-tokens", type=int, default=48)
    evaluate.add_argument("--temperature", type=float, default=0.0)
    evaluate.add_argument(
        "--val-generate",
        type=int,
        default=8,
        help="How many held-out validation instructions to generate and score against gold answers.",
    )
    evaluate.add_argument(
        "--stop",
        action="append",
        default=None,
        help="Stop sequence. Repeat the flag for more than one. Defaults to a second instruction header and a blank line.",
    )
    evaluate.add_argument("--no-stop", action="store_true", help="Disable default stop sequences.")

    serve = sub.add_parser("serve", help="Start the FastAPI generate server.")
    serve.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    serve.add_argument("--adapter", default=None, help="Saved adapter id or checkpoints/ path.")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)
    serve.add_argument("--stub", action="store_true", help="Serve a deterministic stub generator.")

    variables = sub.add_parser("variables", help="Save named prompt slots or fill them before generation.")
    variables.add_argument("--prompt", default=None, help="Prompt with {named} slots to fill.")
    variables.add_argument(
        "--set",
        dest="assignments",
        action="append",
        default=[],
        metavar="NAME=VALUE",
        help="Variable value. Repeat for each named slot.",
    )

    templates = sub.add_parser("templates", help="List prompt templates or render one into an instruction.")
    templates.add_argument("--id", dest="template_id", default=None, help="Template id to render.")
    templates.add_argument(
        "--field",
        action="append",
        default=[],
        metavar="NAME=VALUE",
        help="Template field. Repeat for each required field.",
    )

    search = sub.add_parser("search", help="Search saved templates and recent prompts.")
    search.add_argument("--query", default="", help="Case-insensitive substring. Empty lists the catalog.")
    search.add_argument("--load", action="store_true", help="Print only the first matching prompt.")

    history = sub.add_parser("history", help="List saved generations or reopen one by id.")
    history.add_argument("--id", dest="firing_id", default=None, help="Firing id to reopen.")
    history.add_argument("--left", default=None, help="Left firing id for a side-by-side compare.")
    history.add_argument("--right", default=None, help="Right firing id for a side-by-side compare.")
    history.add_argument("--export", action="store_true", help="Export one saved generation by --id.")
    history.add_argument("--format", choices=("json", "md", "csv"), default="md")
    history.add_argument("--output", type=Path, default=None, help="Export destination. Defaults to artifacts/generation_export.")

    cases = sub.add_parser("cases", help="List eval cases or open one prompt, expected text, and model output.")
    cases.add_argument("--id", dest="case_id", default=None, help="Eval case id to open.")

    suite = sub.add_parser("suite", help="View or edit the eval prompt suite, then optionally run it.")
    suite.add_argument("--prompt", action="append", default=[], help="Replacement prompt. Repeat for each suite row.")
    suite.add_argument("--reset", action="store_true", help="Restore the bundled default eval suite.")
    suite.add_argument("--run", action="store_true", help="Generate the current suite on base and adapter.")
    suite.add_argument("--stub", action="store_true", help="Use the deterministic stub generator for --run.")
    suite.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    suite.add_argument("--adapter", default=None, help="Saved adapter id or checkpoints/ path.")

    batch = sub.add_parser("batch", help="Generate completions for a prompt file and write JSONL.")
    batch.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    batch.add_argument("--adapter", default=None, help="Saved adapter id or checkpoints/ path.")
    batch.add_argument("--input", type=Path, required=True)
    batch.add_argument("--output", type=Path, default=Path("artifacts/batch.jsonl"))
    batch.add_argument("--variant", choices=("base", "adapter", "both"), default="both")
    batch.add_argument("--max-tokens", type=int, default=64)
    batch.add_argument("--temperature", type=float, default=0.0)
    batch.add_argument(
        "--stop",
        action="append",
        default=None,
        help="Stop sequence. Repeat the flag for more than one. Defaults to a second instruction header and a blank line.",
    )
    batch.add_argument("--no-stop", action="store_true", help="Disable default stop sequences.")
    batch.add_argument("--stub", action="store_true", help="Use the deterministic stub generator.")

    compare = sub.add_parser("compare", help="Compare base and adapter rows from a batch JSONL file.")
    compare.add_argument("--input", type=Path, default=Path("artifacts/batch.jsonl"))
    compare.add_argument("--output", type=Path, default=Path("artifacts/compare.json"))

    export = sub.add_parser("export", help="Export the last eval metrics as JSON, Markdown, or CSV.")
    export.add_argument("--format", choices=("json", "md", "csv"), default="md")
    export.add_argument("--input", type=Path, default=DEFAULT_METRICS)
    export.add_argument("--output", type=Path, default=None)

    generate = sub.add_parser("generate", help="Generate one completion from the CLI.")
    generate.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    generate.add_argument("--adapter", default=None, help="Saved adapter id or checkpoints/ path.")
    generate.add_argument("--prompt", required=True)
    generate.add_argument("--variant", choices=("base", "adapter"), default="adapter")
    generate.add_argument("--max-tokens", type=int, default=64)
    generate.add_argument("--temperature", type=float, default=0.8)
    generate.add_argument("--top-k", type=int, default=50)
    generate.add_argument("--top-p", type=float, default=DEFAULT_TOP_P)
    generate.add_argument("--repetition-penalty", type=float, default=DEFAULT_REPETITION_PENALTY)
    generate.add_argument("--seed", type=int, default=None, help="Optional RNG seed for sampled decoding.")
    generate.add_argument(
        "--no-repeat-ngram-size",
        type=int,
        default=0,
        help="Block repeated n-grams of this size. 0 disables the constraint.",
    )
    generate.add_argument("--min-tokens", type=int, default=0, help="Minimum new tokens before EOS is allowed.")
    generate.add_argument(
        "--stop",
        action="append",
        default=None,
        help="Stop sequence. Repeat the flag for more than one. Defaults to a second instruction header and a blank line.",
    )
    generate.add_argument(
        "--no-stop",
        action="store_true",
        help="Disable default stop sequences.",
    )

    tokenize = sub.add_parser("tokenize", help="Show how a prompt is tokenized before generation.")
    tokenize.add_argument("--prompt", required=True)
    tokenize.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    tokenize.add_argument("--stub", action="store_true", help="Use whitespace tokens and skip the model tokenizer.")

    presets = sub.add_parser("presets", help="List, save, or load named decode presets.")
    presets.add_argument("--save", dest="save_name", default=None, help="Save the current flags as this preset name.")
    presets.add_argument("--load", dest="load_name", default=None, help="Print one saved preset.")
    presets.add_argument("--delete", dest="delete_name", default=None, help="Delete one saved preset.")
    presets.add_argument("--temperature", type=float, default=0.7)
    presets.add_argument("--max-tokens", type=int, default=40)
    presets.add_argument("--top-p", type=float, default=DEFAULT_TOP_P)
    presets.add_argument("--repetition-penalty", type=float, default=DEFAULT_REPETITION_PENALTY)
    presets.add_argument("--min-tokens", type=int, default=0)
    presets.add_argument("--no-repeat-ngram-size", type=int, default=0)
    presets.add_argument("--seed", type=int, default=None)
    presets.add_argument("--stop", action="append", default=None)
    presets.add_argument("--no-stop", action="store_true")
    return parser


def _adapter_path(config: TrainConfig, adapter: str | None) -> str | None:
    if adapter:
        return str(resolve_adapter(adapter))
    if config.output_dir.exists():
        return str(config.output_dir)
    return None


def _stop_from_args(args: argparse.Namespace) -> tuple[str, ...]:
    if getattr(args, "no_stop", False):
        return ()
    if getattr(args, "stop", None):
        return tuple(args.stop)
    return DEFAULT_STOP


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "inspect":
        report = inspect_dataset(input_path=args.input, report_path=args.report_path)
        json.dump(report, sys.stdout, indent=2)
        sys.stdout.write("\n")
        return 0 if report["ok"] else 1
    if args.command == "preview":
        try:
            report = preview_dataset(
                input_path=args.input,
                train_path=args.train_path,
                val_path=args.val_path,
                val_ratio=args.val_ratio,
                seed=args.seed,
                limit=args.limit,
            )
        except ValueError as exc:
            print(str(exc), file=sys.stderr)
            return 1
        json.dump(report, sys.stdout, indent=2)
        sys.stdout.write("\n")
        return 0
    if args.command == "prepare":
        report = prepare_dataset(
            input_path=args.input,
            train_path=args.train_path,
            val_path=args.val_path,
            stats_path=args.stats_path,
            model_name=args.model_name,
            val_ratio=args.val_ratio,
            seed=args.seed,
            max_length=args.max_length,
        )
        json.dump(report, sys.stdout, indent=2)
        sys.stdout.write("\n")
        return 0
    if args.command == "task":
        try:
            report = write_splits(args.root) if args.build else describe_task(args.root)
        except (FileNotFoundError, ValueError) as exc:
            print(str(exc), file=sys.stderr)
            return 1
        json.dump(report, sys.stdout, indent=2)
        sys.stdout.write("\n")
        return 0 if report["leakage"]["ok"] else 1
    if args.command == "task-score":
        try:
            report = score_file(args.predictions, args.split, args.root, rows=args.rows)
        except (FileNotFoundError, ValueError) as exc:
            print(str(exc), file=sys.stderr)
            return 1
        json.dump(report, sys.stdout, indent=2)
        sys.stdout.write("\n")
        return 0
    if args.command == "task-bench":
        try:
            report = run_benchmark(
                baseline_path=args.baseline,
                recipe_path=args.recipe,
                ablation_path=args.ablation,
                split=args.split,
                output=args.output,
                train=args.train,
                seed=args.seed,
                limit=args.limit,
            )
        except (FileNotFoundError, ValueError) as exc:
            print(str(exc), file=sys.stderr)
            return 1
        report = {key: value for key, value in report.items() if key != "cases"}
        json.dump(report, sys.stdout, indent=2)
        sys.stdout.write("\n")
        return 0
    if args.command == "train":
        config = load_config(args.config)
        summary = train_lora(config)
        json.dump(summary, sys.stdout, indent=2, default=str)
        sys.stdout.write("\n")
        return 0
    if args.command == "checkpoints":
        adapters = list_adapters(args.root)
        json.dump({"count": len(adapters), "adapters": adapters}, sys.stdout, indent=2)
        sys.stdout.write("\n")
        return 0
    if args.command == "notes":
        try:
            path = resolve_adapter(args.adapter, args.root)
        except (ValueError, FileNotFoundError) as exc:
            print(str(exc), file=sys.stderr)
            return 1
        if args.text is None:
            json.dump({"id": args.adapter, "note": load_note(path)}, sys.stdout, indent=2)
            sys.stdout.write("\n")
            return 0
        try:
            note = save_note(path, args.text)
        except ValueError as exc:
            print(str(exc), file=sys.stderr)
            return 1
        json.dump({"id": args.adapter, "note": note}, sys.stdout, indent=2)
        sys.stdout.write("\n")
        return 0
    if args.command == "summary":
        config = load_config(args.config)
        adapter = _adapter_path(config, args.adapter)
        report = build_run_summary(
            adapter_dir=adapter,
            adapter_loaded=bool(adapter),
            model_name=config.model_name,
            serve={"ready": False, "status": "not serving", "generator_loaded": False},
        )
        json.dump(report, sys.stdout, indent=2, default=str)
        sys.stdout.write("\n")
        return 0
    if args.command == "log":
        try:
            report = latest_run_log(adapter_dir=args.adapter)
        except FileNotFoundError as exc:
            print(str(exc), file=sys.stderr)
            return 1
        json.dump(report, sys.stdout, indent=2, default=str)
        sys.stdout.write("\n")
        return 0
    if args.command == "runs":
        config = load_config(args.config)
        output_dir = resolve_adapter(args.adapter) if args.adapter else config.output_dir
        summary = load_run(output_dir)
        json.dump(summary, sys.stdout, indent=2, default=str)
        sys.stdout.write("\n")
        return 0
    if args.command == "evaluate":
        config = load_config(args.config)
        if args.adapter:
            config.output_dir = resolve_adapter(args.adapter)
        metrics = evaluate_config(
            config,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            val_generate=args.val_generate,
            stop=_stop_from_args(args),
        )
        json.dump(
            {key: value for key, value in metrics.items() if key not in {"generations", "heldout"}},
            sys.stdout,
            indent=2,
        )
        sys.stdout.write("\n")
        return 0
    if args.command == "serve":
        import uvicorn

        if args.stub:
            from kiln.serve import build_stub_app

            app = build_stub_app()
        else:
            config = load_config(args.config)
            adapter = _adapter_path(config, args.adapter)
            app = create_app(load_generator(config.model_name, adapter))
        uvicorn.run(app, host=args.host, port=args.port)
        return 0
    if args.command == "variables":
        values: dict[str, str] = {}
        for item in args.assignments:
            if "=" not in item:
                print(f"variable must look like NAME=VALUE, got {item}", file=sys.stderr)
                return 1
            name, value = item.split("=", 1)
            values[name] = value
        try:
            if values:
                save_variables({**load_variables(), **values})
            if args.prompt:
                report = fill_prompt(args.prompt, values or None)
            else:
                saved = load_variables()
                report = {"values": saved, "count": len(saved)}
        except ValueError as exc:
            print(str(exc), file=sys.stderr)
            return 1
        json.dump(report, sys.stdout, indent=2)
        sys.stdout.write("\n")
        return 0
    if args.command == "templates":
        if not args.template_id:
            json.dump({"templates": list_templates()}, sys.stdout, indent=2)
            sys.stdout.write("\n")
            return 0
        values: dict[str, str] = {}
        for item in args.field:
            if "=" not in item:
                parser.error(f"field must look like NAME=VALUE, got {item}")
            name, value = item.split("=", 1)
            values[name] = value
        try:
            prompt = render_template(args.template_id, values)
        except (KeyError, ValueError) as exc:
            parser.error(str(exc))
        json.dump({"id": args.template_id, "prompt": prompt}, sys.stdout, indent=2)
        sys.stdout.write("\n")
        return 0
    if args.command == "search":
        matches = search_prompts(args.query)
        if args.load:
            if not matches:
                print("no matching prompt", file=sys.stderr)
                return 1
            sys.stdout.write(str(matches[0]["prompt"]))
            if not str(matches[0]["prompt"]).endswith("\n"):
                sys.stdout.write("\n")
            return 0
        json.dump({"query": args.query, "count": len(matches), "matches": matches}, sys.stdout, indent=2)
        sys.stdout.write("\n")
        return 0
    if args.command == "cases":
        try:
            if args.case_id:
                case = get_eval_case(args.case_id)
                if case is None:
                    print(f"unknown eval case: {args.case_id}", file=sys.stderr)
                    return 1
                json.dump(case, sys.stdout, indent=2)
            else:
                rows = list_eval_cases()
                json.dump({"count": len(rows), "cases": rows}, sys.stdout, indent=2)
        except FileNotFoundError as exc:
            print(str(exc), file=sys.stderr)
            return 1
        sys.stdout.write("\n")
        return 0
    if args.command == "suite":
        if args.reset:
            prompts = reset_suite()
        elif args.prompt:
            try:
                prompts = save_suite(args.prompt)
            except ValueError as exc:
                print(str(exc), file=sys.stderr)
                return 1
        else:
            prompts = load_suite()
        payload: dict = {"count": len(prompts), "prompts": prompts}
        if args.run:
            if args.stub:
                generator = StubGenerator()
            else:
                config = load_config(args.config)
                adapter = _adapter_path(config, args.adapter)
                generator = Generator(model_name=config.model_name, adapter_dir=adapter)
            metrics = evaluate_suite(generator, prompts, report_path=DEFAULT_SUITE_REPORT, metrics_path=DEFAULT_METRICS)
            payload["eval"] = {
                "count": len(metrics.get("generations") or []),
                "base_text_metrics": metrics.get("base_text_metrics"),
                "adapter_text_metrics": metrics.get("adapter_text_metrics"),
            }
        json.dump(payload, sys.stdout, indent=2)
        sys.stdout.write("\n")
        return 0
    if args.command == "history":
        if args.export:
            if not args.firing_id:
                print("history export needs --id", file=sys.stderr)
                return 1
            suffix = {"json": ".json", "md": ".md", "csv": ".csv"}[args.format]
            output = args.output or Path("artifacts") / f"generation_export{suffix}"
            try:
                report = write_generation_export(args.firing_id, args.format, output)
            except ValueError as exc:
                print(str(exc), file=sys.stderr)
                return 1
            except KeyError as exc:
                print(f"unknown firing: {exc.args[0]}", file=sys.stderr)
                return 1
            json.dump(
                {"id": report["id"], "format": args.format, "output": report["output"]},
                sys.stdout,
                indent=2,
            )
            sys.stdout.write("\n")
            return 0
        if args.left or args.right:
            if not args.left or not args.right:
                print("history compare needs --left and --right", file=sys.stderr)
                return 1
            try:
                report = compare_generations(args.left, args.right)
            except ValueError as exc:
                print(str(exc), file=sys.stderr)
                return 1
            except KeyError as exc:
                print(f"unknown firing: {exc.args[0]}", file=sys.stderr)
                return 1
            json.dump(report, sys.stdout, indent=2)
            sys.stdout.write("\n")
            return 0
        if args.firing_id:
            row = get_firing(args.firing_id)
            if row is None:
                print(f"unknown firing: {args.firing_id}", file=sys.stderr)
                return 1
            json.dump(row, sys.stdout, indent=2)
            sys.stdout.write("\n")
            return 0
        rows = load_firings()
        json.dump({"count": len(rows), "firings": rows}, sys.stdout, indent=2)
        sys.stdout.write("\n")
        return 0
    if args.command == "batch":
        prompts = load_prompts(args.input)
        if args.stub:
            generator = StubGenerator()
        else:
            config = load_config(args.config)
            adapter = _adapter_path(config, args.adapter)
            generator = Generator(model_name=config.model_name, adapter_dir=adapter)
        rows = generate_batch(
            generator,
            prompts,
            variant=args.variant,
            max_tokens=args.max_tokens,
            temperature=args.temperature,
            stop=_stop_from_args(args),
        )
        write_jsonl(args.output, rows)
        json.dump({"count": len(rows), "output": str(args.output)}, sys.stdout, indent=2)
        sys.stdout.write("\n")
        return 0
    if args.command == "export":
        try:
            metrics = load_metrics(args.input)
        except FileNotFoundError as exc:
            print(str(exc), file=sys.stderr)
            return 1
        suffix = {"json": ".json", "md": ".md", "csv": ".csv"}[args.format]
        output = args.output or Path("artifacts") / f"eval_export{suffix}"
        write_export(metrics, args.format, output)
        json.dump({"format": args.format, "output": str(output)}, sys.stdout, indent=2)
        sys.stdout.write("\n")
        return 0
    if args.command == "compare":
        report = compare_rows(load_batch_rows(args.input))
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        json.dump({"count": report["count"], "wins": report["wins"], "output": str(args.output)}, sys.stdout, indent=2)
        sys.stdout.write("\n")
        return 0
    if args.command == "presets":
        try:
            if args.delete_name:
                report = delete_preset(args.delete_name)
            elif args.load_name:
                row = get_preset(args.load_name)
                if row is None:
                    print(f"unknown preset: {args.load_name}", file=sys.stderr)
                    return 1
                report = row
            elif args.save_name:
                report = save_preset(
                    args.save_name,
                    {
                        "temperature": args.temperature,
                        "max_tokens": args.max_tokens,
                        "top_p": args.top_p,
                        "repetition_penalty": args.repetition_penalty,
                        "min_tokens": args.min_tokens,
                        "no_repeat_ngram_size": args.no_repeat_ngram_size,
                        "seed": args.seed,
                        "stop": list(_stop_from_args(args)),
                    },
                )
            else:
                rows = load_presets()
                report = {"count": len(rows), "presets": rows}
        except ValueError as exc:
            print(str(exc), file=sys.stderr)
            return 1
        except KeyError as exc:
            print(f"unknown preset: {exc.args[0]}", file=sys.stderr)
            return 1
        json.dump(report, sys.stdout, indent=2)
        sys.stdout.write("\n")
        return 0
    if args.command == "tokenize":
        try:
            if args.stub:
                report = preview_tokens(args.prompt, tokenizer=None)
            else:
                config = load_config(args.config)
                from kiln.data import load_tokenizer

                report = preview_tokens(args.prompt, tokenizer=load_tokenizer(config.model_name))
        except ValueError as exc:
            print(str(exc), file=sys.stderr)
            return 1
        json.dump(report, sys.stdout, indent=2)
        sys.stdout.write("\n")
        return 0
    if args.command == "generate":
        config = load_config(args.config)
        adapter = _adapter_path(config, args.adapter)
        generator = Generator(model_name=config.model_name, adapter_dir=adapter)
        stop = _stop_from_args(args)
        result = generator.complete(
            GenerationRequest(
                prompt=args.prompt,
                max_tokens=args.max_tokens,
                temperature=args.temperature,
                variant=args.variant,
                top_k=args.top_k,
                top_p=args.top_p,
                repetition_penalty=args.repetition_penalty,
                stop=stop,
                seed=args.seed,
                no_repeat_ngram_size=args.no_repeat_ngram_size,
                min_tokens=args.min_tokens,
            )
        )
        remember_prompt(args.prompt)
        text = str(result["text"])
        record_firing(
            prompt=args.prompt,
            view=args.variant,
            base_text=text if args.variant == "base" else "",
            adapter_text=text if args.variant == "adapter" else "",
            settings={
                "temperature": args.temperature,
                "max_tokens": args.max_tokens,
                "top_p": args.top_p,
                "repetition_penalty": args.repetition_penalty,
                "min_tokens": args.min_tokens,
                "no_repeat_ngram_size": args.no_repeat_ngram_size,
                "seed": args.seed,
                "stop": list(stop),
            },
        )
        sys.stdout.write(text)
        if not text.endswith("\n"):
            sys.stdout.write("\n")
        if result["stopped"]:
            sys.stderr.write(f"stopped on {result['stop_hit']!r}\n")
        return 0
    parser.error(f"unknown command: {args.command}")
    return 2
