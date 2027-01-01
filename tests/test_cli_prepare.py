from __future__ import annotations

from kiln.cli import main


def test_prepare_cli_help_exits_cleanly() -> None:
    try:
        main(["prepare", "--help"])
    except SystemExit as exc:
        assert exc.code == 0
    else:
        raise AssertionError("expected argparse to exit after --help")


def test_runs_cli_help_exits_cleanly() -> None:
    try:
        main(["runs", "--help"])
    except SystemExit as exc:
        assert exc.code == 0
    else:
        raise AssertionError("expected argparse to exit after --help")


def test_inspect_cli_help_exits_cleanly() -> None:
    try:
        main(["inspect", "--help"])
    except SystemExit as exc:
        assert exc.code == 0
    else:
        raise AssertionError("expected argparse to exit after --help")


def test_evaluate_and_batch_cli_help_include_stop_flags(capsys) -> None:
    for command in ("evaluate", "batch", "generate"):
        try:
            main([command, "--help"])
        except SystemExit as exc:
            assert exc.code == 0
        help_text = capsys.readouterr().out
        assert "--stop" in help_text
        assert "--no-stop" in help_text
