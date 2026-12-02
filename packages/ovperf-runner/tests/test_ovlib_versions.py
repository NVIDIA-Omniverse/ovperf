# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest

from ovperf.ovlib_versions import (
    OVLIB_VERSIONS_ENV,
    apply_ovlib_versions_environment,
    canonical_ovlib_versions_json,
    is_blocked_ovlib_version,
    redacted_ovlib_versions,
    requirement_string,
)


@pytest.mark.parametrize("origin", ["https://packages.example", "http://127.0.0.1:8000", "http://[::1]:8000"])
@pytest.mark.parametrize("path", ["simple", "ovrtx-1.0-py3-none-any.whl"])
def test_url_sources_keep_the_requested_transport(origin, path):
    source = f"{origin}/{path}"
    versions = {"ovrtx": {"version": "1.0", "source": source}}
    environment = {}

    assert apply_ovlib_versions_environment(
        versions, source_env={}, target_env=environment,
    ) == versions

    requirement = source if path.endswith(".whl") else "ovrtx==1.0"
    assert environment["OVPERF_OVRTX_REQUIREMENT"] == requirement
    assert environment["OVPERF_OVRTX_DISABLE_UPDATE_CHECK"] == "1"
    assert environment[OVLIB_VERSIONS_ENV] == canonical_ovlib_versions_json(versions)
    assert environment.get("OVPERF_OVRTX_INDEX_URL") == (
        None if path.endswith(".whl") else source
    )


@pytest.mark.parametrize("existing, message", [
    ("not JSON", "is invalid"),
    ('{"ovrtx":"2.0"}', "conflicts with --ovlib-versions"),
])
def test_existing_mapping_is_validated_before_export(existing, message):
    environment = {}
    with pytest.raises(ValueError, match=message):
        apply_ovlib_versions_environment(
            {"ovrtx": "1.0"}, source_env={OVLIB_VERSIONS_ENV: existing},
            target_env=environment,
        )
    assert environment == {}


@pytest.mark.parametrize("source", [
    "http://packages.example/simple", "HTTP://packages.example/simple",
    "http://localhost/simple", "http://127.0.0.1.example/simple",
    "http://127.0.0.2/simple", "http://2130706433/simple", "http://127.1/simple",
    "http://[::ffff:127.0.0.1]/simple", "http://[::1%25eth0]/simple",
    "http://secret@127.0.0.1/simple", "http://127.0.0.1@packages.example/simple",
    "https:///simple", "https://packages.example:invalid/simple",
    "https://packages.example:65536/simple", "https://packages.example:0/simple",
    " https://packages.example/simple", "https://pack\nages.example/simple",
    "https://packages.example\\@127.0.0.1/simple", "file:///tmp/wheel.whl",
])
def test_invalid_source_is_rejected_without_export_or_secret_echo(source):
    environment = {}
    with pytest.raises(ValueError, match="Retrieval requires") as error:
        apply_ovlib_versions_environment(
            {"ovrtx": {"version": "1.0", "source": source}},
            source_env={}, target_env=environment,
        )
    assert source not in str(error.value)
    assert environment == {}


def test_report_copy_of_versions_has_no_url_credentials():
    versions = {
        "ovrtx": {"version": "1.0", "source": "https://user:synthetic-secret@index.example.com/simple"},
        "ovstage": {"version": "2.0", "source": "https://cdn.example.com/ovstage-2.0-py3-none-any.whl?sig=synthetic-signature#sha256=ab"},
        "ovphysx": "~=0.7.0",
    }

    redacted = redacted_ovlib_versions(versions)

    text = repr(redacted)
    assert "synthetic-secret" not in text and "synthetic-signature" not in text
    assert redacted["ovrtx"]["source"] == "https://index.example.com/simple"
    assert redacted["ovstage"]["source"] == "https://cdn.example.com/ovstage-2.0-py3-none-any.whl?sig=<redacted>#sha256=ab"
    assert redacted["ovphysx"] == "~=0.7.0"


def test_conflict_errors_do_not_echo_url_credentials():
    environment = {}
    with pytest.raises(ValueError, match="conflicts") as error:
        apply_ovlib_versions_environment(
            {"ovrtx": {"version": "1.0", "source": "https://user:synthetic-secret@index.example.com/simple"}},
            source_env={"OVPERF_OVRTX_INDEX_URL": "https://other:synthetic-other@index.example.com/simple"},
            target_env=environment,
        )
    assert "synthetic-secret" not in str(error.value) and "synthetic-other" not in str(error.value)
    assert environment == {}


@pytest.mark.parametrize("existing", [
    "ovstage @ https://user:synthetic-token@host.example/ovstage-2.0-py3-none-any.whl",
    "ovstage@https://host.example/ovstage-2.0-py3-none-any.whl?sig=synthetic-token",
    "ovstage==2.0 --index-url https://user:synthetic-token@host.example/simple",
])
def test_conflict_errors_hide_credentials_inside_an_existing_requirement(existing):
    environment = {}
    with pytest.raises(ValueError, match="conflicts") as error:
        apply_ovlib_versions_environment(
            {"ovstage": "1.0"},
            source_env={"OVPERF_OVSTAGE_REQUIREMENT": existing},
            target_env=environment,
        )
    assert "synthetic-token" not in str(error.value)
    assert "host.example/" in str(error.value)
    assert environment == {}


@pytest.mark.parametrize("existing", [
    # An apostrophe can sit in a URL's path, password or query.
    "https://host.example/a'b/ovstage-2.0-py3-none-any.whl?sig=synthetic-token",
    "https://user:synthetic-token@host.example/a'b/simple",
    "ovstage @ https://user:synthetic-token@host.example/ovstage-2.0-py3-none-any.whl",
    "ovstage @ https://user:pa'ss-synthetic-token@host.example/ovstage-2.0-py3-none-any.whl",
    "ovstage @ https://host.example/ovstage-2.0-py3-none-any.whl?sig=ab'synthetic-token",
])
def test_conflict_errors_hide_credentials_in_urls_with_apostrophes(existing):
    with pytest.raises(ValueError, match="conflicts") as error:
        apply_ovlib_versions_environment(
            {"ovstage": "1.0"},
            source_env={"OVPERF_OVSTAGE_REQUIREMENT": existing},
            target_env={},
        )
    assert "synthetic-token" not in str(error.value)
    assert "host.example/" in str(error.value)


def test_url_redaction_keeps_closing_quotes_and_punctuation_and_is_idempotent():
    from ovperf._retrieval import redact_urls

    cases = {
        "'https://user:synthetic-token@h.example/x?sig=1'": "'https://h.example/x?sig=<redacted>'",
        "see (https://user:synthetic-token@h.example/x?sig=1).": "see (https://h.example/x?sig=<redacted>).",
        "https://h.example/a'b/x.whl?sig=synthetic-token": "https://h.example/a'b/x.whl?sig=<redacted>",
    }
    for text, expected in cases.items():
        assert redact_urls(text) == expected
        assert redact_urls(expected) == expected


def test_a_late_conflict_leaves_the_environment_unchanged():
    environment = {}
    with pytest.raises(ValueError, match="conflicts"):
        apply_ovlib_versions_environment(
            {"aaa": "1.0", "zzz": "2.0"},
            source_env={"OVPERF_ZZZ_REQUIREMENT": "zzz==3.0"},
            target_env=environment,
        )
    assert environment == {}


@pytest.mark.parametrize("spec", ["==0.2.0.32781400216", "===0.2.0.32781400216", "0.2.0.32781400216"])
def test_exact_pins_on_a_blocked_build_are_rejected(spec):
    with pytest.raises(ValueError, match="blocked"):
        requirement_string("ovstage", spec)


@pytest.mark.parametrize("spec", [
    "==0.2.0.32781400216.0", "0.2.0.32781400216.0", "==0.2.0.032781400216", "v0.2.0.32781400216",
])
def test_equivalent_spellings_of_a_blocked_build_are_rejected(spec):
    with pytest.raises(ValueError, match="blocked"):
        requirement_string("ovstage", spec)


def test_arbitrary_equality_and_invalid_versions_are_compared_as_text():
    # pip compares "===" literally, so another spelling cannot select the build.
    assert requirement_string("ovstage", "===0.2.0.32781400216.0") == "ovstage===0.2.0.32781400216.0"
    assert is_blocked_ovlib_version("ovstage", "0.2.0.32781400216.0")
    assert not is_blocked_ovlib_version("ovstage", "not a version")
    assert not is_blocked_ovlib_version("ovstage", "0.2.0.32781400217")


def test_wildcard_equality_excludes_blocked_builds():
    assert requirement_string("ovstage", "==0.2.*") == "ovstage==0.2.*,!=0.2.0.32781400216"
    assert requirement_string("ovstage", "==0.2.1.385922") == "ovstage==0.2.1.385922"


@pytest.mark.parametrize("spec", [">=", "~=", ">=1.0\n--index-url https://evil.example", "==1.0 junk"])
def test_malformed_specifiers_are_rejected_before_export(spec):
    environment = {}
    with pytest.raises(ValueError):
        apply_ovlib_versions_environment({"ovrtx": spec}, source_env={}, target_env=environment)
    assert environment == {}
