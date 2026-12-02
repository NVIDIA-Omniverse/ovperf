# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Every option of the shipped commands explains itself in --help."""

import argparse

import pytest

from ovperf import hot_path, profile_symbols, profile_ui


def _actions(parser):
    for action in parser._actions:
        if isinstance(action, argparse._SubParsersAction):
            for subparser in action.choices.values():
                yield from _actions(subparser)
        elif not isinstance(action, argparse._HelpAction) and action.help != argparse.SUPPRESS:
            yield parser.prog, action


def _parser(main, argv, monkeypatch):
    captured = []
    original = argparse.ArgumentParser.parse_args

    def capture(self, *args, **kwargs):
        captured.append(self)
        raise SystemExit(0)

    monkeypatch.setattr(argparse.ArgumentParser, "parse_args", capture)
    with pytest.raises(SystemExit):
        main(argv)
    monkeypatch.setattr(argparse.ArgumentParser, "parse_args", original)
    return captured[0]


def _analyzer(*args, **kwargs):
    """Stands in for the analyzer package's entry point, which shares this command line."""


_GENERATOR_OPTIONS = {
    "--output", "--nsys", "--sqlite-export", "--sqlite-export-provenance", "--source-attribution", "--process",
    "--start-ns", "--end-ns", "--max-events", "--max-samples", "--max-windows", "--bundle-version",
    "--window-retention", "--boundary-domain", "--boundary-range", "--max-seconds", "--max-memory-bytes",
    "--max-output-bytes", "--max-temp-bytes", "--report-root", "--context-json", "--representation-policy",
}


def _options(parser):
    return {flag for action in parser._actions for flag in action.option_strings} - {"-h", "--help"}


@pytest.mark.parametrize("analyzer", [None, _analyzer], ids=["generator", "analyzer"])
def test_generator_options_have_help(analyzer):
    missing = [action.dest for _, action in _actions(hot_path._argument_parser(analyzer)) if not action.help]
    assert missing == []


def test_generator_and_analyzer_commands_keep_their_options():
    generator = hot_path._argument_parser()
    assert generator.prog == "ovperf-profile-generator" and _options(generator) == _GENERATOR_OPTIONS
    analyzer = hot_path._argument_parser(_analyzer)
    assert analyzer.prog == "ovperf analyze"
    # Only a caller that supplies an analyzer can pass a policy on the command line.
    assert _options(analyzer) == _GENERATOR_OPTIONS | {"--model", "--retry-ai", "--ai-policy-json"}
    assert generator.get_default("ai_policy_json") is None
    settings = {action.dest: action for action in analyzer._actions}
    assert settings["report"].nargs == "?" and settings["output"].required
    assert settings["max_seconds"].default == 5400 and generator.get_default("max_seconds") == 3600
    for limit in ("max_memory_bytes", "max_output_bytes", "max_temp_bytes"):
        assert settings[limit].default == generator.get_default(limit) > 0
    assert (settings["bundle_version"].default, settings["window_retention"].default) == (3, "legacy")
    assert settings["retry_ai"].default is False and settings["model"].default is None


def test_output_help_states_the_rule_of_each_command():
    def output_help(analyzer=None, **parser_options):
        (action,) = [action for action in hot_path._argument_parser(analyzer, **parser_options)._actions
                     if action.dest == "output"]
        return action.help

    assert "must be new, empty or an earlier bundle" in output_help()
    assert "default:" not in output_help(_analyzer)
    wrapped = output_help(output_rule=". A wrapping command states its own rule.")
    assert "must be new" not in wrapped and wrapped.endswith(". A wrapping command states its own rule.")


def test_wrapping_command_names_itself_and_may_leave_out_the_export_options():
    parser = hot_path._argument_parser(program="wrapper", sqlite_export=False)
    assert parser.prog == "wrapper"
    assert _options(parser) == _GENERATOR_OPTIONS - {"--sqlite-export", "--sqlite-export-provenance"}
    assert parser.get_default("sqlite_export") is None and parser.get_default("sqlite_export_provenance") is None


def test_symbol_and_viewer_command_options_have_help(monkeypatch):
    for main in (profile_symbols.main, profile_ui.run_cli):
        parser = _parser(main, [], monkeypatch)
        missing = [(prog, action.dest) for prog, action in _actions(parser) if not action.help]
        assert missing == []
