# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from .git_metadata import GitMetadata


def primary_git_metadata(
    run_git: GitMetadata,
    records: Sequence[Mapping[str, Any]],
) -> GitMetadata:
    test_metadata = [
        dict_to_git_metadata(record.get("measured_git"))
        for record in records
        if record.get("measured_git")
    ]
    explicit_test_metadata = [
        metadata
        for metadata in test_metadata
        if metadata is not None and not same_git_metadata(metadata, run_git)
    ]
    explicit_primary = single_git_metadata(explicit_test_metadata)
    if explicit_primary is not None:
        return explicit_primary

    commits = {
        metadata.commit_sha
        for metadata in test_metadata
        if metadata is not None and metadata.commit_sha
    }
    if len(commits) == 1:
        commit_sha = next(iter(commits))
        for metadata in test_metadata:
            if metadata is not None and metadata.commit_sha == commit_sha:
                return metadata
    return run_git


def same_git_metadata(left: GitMetadata, right: GitMetadata) -> bool:
    return left.as_dict() == right.as_dict()


def single_git_metadata(values: list[GitMetadata]) -> GitMetadata | None:
    unique: dict[
        tuple[str | None, str | None, str, str | None, str | None, str | None],
        GitMetadata,
    ] = {}
    for metadata in values:
        key = (
            metadata.repository,
            metadata.commit_sha,
            metadata.source,
            metadata.branch,
            metadata.path,
            metadata.error,
        )
        unique[key] = metadata
    if len(unique) == 1:
        return next(iter(unique.values()))
    return None


def dict_to_git_metadata(value: Any) -> GitMetadata | None:
    if not isinstance(value, dict):
        return None
    return GitMetadata(
        repository=value.get("repository"),
        commit_sha=value.get("commit_sha"),
        source=value.get("source") or "unknown",
        branch=value.get("branch"),
        path=value.get("path"),
        error=value.get("error"),
    )


def unique_git_metadata(values: list[GitMetadata | None]) -> list[dict[str, Any]]:
    unique: dict[tuple[str | None, str | None, str], dict[str, Any]] = {}
    for metadata in values:
        if metadata is None:
            continue
        key = (metadata.repository, metadata.commit_sha, metadata.source)
        unique[key] = metadata.as_dict()
    return list(unique.values())
