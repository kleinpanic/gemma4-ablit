"""GitHub CLI release helpers for the V1 public snapshot.

The release runbook still executes on the Spark host, but the exact ``gh``
argv is owned here so CI can pin the repo/tag/title/asset contract and the
subprocess boundary can be registered in ``kleinpanic.boundaries``.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from shlex import join as shlex_join
from shlex import quote as shlex_quote
from typing import Iterable


DEFAULT_GITHUB_REPO = "kleinpanic/Gemma4-31B-IT-NVFP4-Abliterated"
DEFAULT_RELEASE_TAG = "v1.0.0"
DEFAULT_RELEASE_TITLE = "v1.0.0 - Gemma-4-31B-IT Abliterated (BF16 + NVFP4)"
DEFAULT_RELEASE_NOTES = Path(".github/release-notes/v1.0.0.md")
DEFAULT_RELEASE_ASSET = Path("paper/gemma4-abliteration-journal.pdf")
DEFAULT_HF_BF16_REPO = "kleinpanic93/Gemma-4-31B-IT-Abliterated"
DEFAULT_HF_NVFP4_REPO = "kleinpanic93/Gemma-4-31B-IT-Abliterated-NVFP4"
DEFAULT_HF_REV_BF16_ENV = "HF_REV_BF16"
DEFAULT_HF_REV_NVFP4_ENV = "HF_REV_NVFP4"
DEFAULT_GH_TIMEOUT_SECONDS = 120.0
DEFAULT_BRANCH = "main"
DEFAULT_RELEASE_BRANCH = "release/v1.0.0-public"
DEFAULT_RELEASE_FILE_LIST = Path("/tmp/release-files.txt")
DEFAULT_RELEASE_SNAPSHOT_COMMIT_MESSAGE = (
    "release: v1.0.0 public snapshot (Gemma-4-31B-IT abliterated)"
)
DEFAULT_BRANCH_PROTECTION_INPUT = Path("/tmp/branch-protection.json")
DEFAULT_REQUIRED_STATUS_CHECKS = ("test",)
DEFAULT_ACTIONS_WORKFLOWS = ("ci.yml", "secret-scan.yml")
DEFAULT_ACTIONS_RUN_JSON_FIELDS = (
    "status",
    "conclusion",
    "headSha",
    "workflowName",
    "event",
)
DEFAULT_SOURCE_SCAN_GITLEAKS_CONFIG = Path(".gitleaks.toml")
DEFAULT_SOURCE_SCAN_ALLOWED_SENTINEL = "hf_abcdefghijklmnopqrstuvwxyz123456"
DEFAULT_SOURCE_SCAN_TOKEN_PATTERN = (
    "hf_[a-zA-Z0-9]{32,}|sk-[a-zA-Z0-9]{32,}|github_pat_[a-zA-Z0-9_]{20,}"
)
DEFAULT_SOURCE_SCAN_EXCLUDE_DIRS = (".git", ".planning", "node_modules")


def _non_empty(name: str, value: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")
    return value


def build_gh_repo_create_command(
    *,
    repo: str = DEFAULT_GITHUB_REPO,
    source: str | Path = ".",
    remote: str = "origin",
) -> list[str]:
    """Return the canonical public-repo creation argv."""
    return [
        "gh",
        "repo",
        "create",
        _non_empty("repo", repo),
        "--public",
        "--source",
        str(Path(source)),
        "--remote",
        _non_empty("remote", remote),
    ]


def build_gh_release_create_command(
    *,
    repo: str = DEFAULT_GITHUB_REPO,
    tag: str = DEFAULT_RELEASE_TAG,
    title: str = DEFAULT_RELEASE_TITLE,
    notes_file: str | Path = DEFAULT_RELEASE_NOTES,
) -> list[str]:
    """Return the canonical signed-tag GitHub Release creation argv."""
    return [
        "gh",
        "release",
        "create",
        _non_empty("tag", tag),
        "--repo",
        _non_empty("repo", repo),
        "--title",
        _non_empty("title", title),
        "--notes-file",
        str(Path(notes_file)),
        "--verify-tag",
    ]


def build_gh_release_upload_command(
    *,
    repo: str = DEFAULT_GITHUB_REPO,
    tag: str = DEFAULT_RELEASE_TAG,
    asset: str | Path = DEFAULT_RELEASE_ASSET,
) -> list[str]:
    """Return the canonical GitHub Release asset upload argv."""
    return [
        "gh",
        "release",
        "upload",
        _non_empty("tag", tag),
        str(Path(asset)),
        "--repo",
        _non_empty("repo", repo),
    ]


def build_branch_protection_payload(
    *,
    required_status_checks: Iterable[str] = DEFAULT_REQUIRED_STATUS_CHECKS,
) -> dict[str, object]:
    """Return the canonical branch-protection payload for the public repo."""
    contexts = [
        _non_empty("required status check context", context)
        for context in required_status_checks
    ]
    return {
        "required_status_checks": {"strict": True, "contexts": contexts},
        "enforce_admins": False,
        "required_pull_request_reviews": {
            "required_approving_review_count": 1,
            "dismiss_stale_reviews": True,
        },
        "restrictions": None,
        "required_linear_history": True,
        "allow_force_pushes": False,
        "allow_deletions": False,
        "required_signatures": True,
    }


def format_branch_protection_payload(
    *,
    required_status_checks: Iterable[str] = DEFAULT_REQUIRED_STATUS_CHECKS,
) -> str:
    """Return stable JSON for the branch-protection payload."""
    return json.dumps(
        build_branch_protection_payload(required_status_checks=required_status_checks),
        indent=2,
        sort_keys=False,
    )


def build_gh_branch_protection_apply_command(
    *,
    repo: str = DEFAULT_GITHUB_REPO,
    branch: str = DEFAULT_BRANCH,
    input_path: str | Path = DEFAULT_BRANCH_PROTECTION_INPUT,
) -> list[str]:
    """Return the canonical argv that applies branch protection via ``gh api``."""
    endpoint = (
        f"repos/{_non_empty('repo', repo)}/branches/"
        f"{_non_empty('branch', branch)}/protection"
    )
    return [
        "gh",
        "api",
        "-X",
        "PUT",
        endpoint,
        "--input",
        str(Path(input_path)),
    ]


def build_gh_branch_protection_verify_command(
    *,
    repo: str = DEFAULT_GITHUB_REPO,
    branch: str = DEFAULT_BRANCH,
) -> list[str]:
    """Return the canonical argv that reads branch protection via ``gh api``."""
    endpoint = (
        f"repos/{_non_empty('repo', repo)}/branches/"
        f"{_non_empty('branch', branch)}/protection"
    )
    return ["gh", "api", endpoint]


def build_gh_workflow_view_command(
    workflow: str,
    *,
    repo: str = DEFAULT_GITHUB_REPO,
) -> list[str]:
    """Return the canonical argv that verifies a workflow is visible on GitHub."""
    return [
        "gh",
        "workflow",
        "view",
        _non_empty("workflow", workflow),
        "--repo",
        _non_empty("repo", repo),
    ]


def build_gh_workflow_run_list_command(
    workflow: str,
    *,
    repo: str = DEFAULT_GITHUB_REPO,
    branch: str = DEFAULT_BRANCH,
    limit: int = 1,
    json_fields: Iterable[str] = DEFAULT_ACTIONS_RUN_JSON_FIELDS,
) -> list[str]:
    """Return the canonical argv that reads the latest workflow run result."""
    if limit <= 0:
        raise ValueError("workflow run list limit must be positive")
    fields = [_non_empty("workflow run JSON field", field) for field in json_fields]
    return [
        "gh",
        "run",
        "list",
        "--repo",
        _non_empty("repo", repo),
        "--workflow",
        _non_empty("workflow", workflow),
        "--branch",
        _non_empty("branch", branch),
        "--limit",
        str(int(limit)),
        "--json",
        ",".join(fields),
    ]


def build_public_snapshot_command_lines(
    *,
    branch: str = DEFAULT_RELEASE_BRANCH,
    file_list: str | Path = DEFAULT_RELEASE_FILE_LIST,
    commit_message: str = DEFAULT_RELEASE_SNAPSHOT_COMMIT_MESSAGE,
) -> list[str]:
    """Return the canonical clean public snapshot runbook commands.

    These are shell command lines, not subprocess argv, because the runbook
    intentionally uses shell pipelines, redirection, and command substitution.
    Callers print them for operator review; they must not execute them.
    """
    branch_name = _non_empty("release branch", branch)
    file_list_path = str(Path(_non_empty("release file list", str(file_list))))
    message = _non_empty("snapshot commit message", commit_message)
    return [
        "git checkout main",
        "git pull --ff-only",
        f"BR={shlex_quote(branch_name)}",
        'git checkout --orphan "$BR"',
        "git rm -r --cached . >/dev/null",
        f"git ls-files | grep -v '^\\.planning/' > {shlex_quote(file_list_path)}",
        f"git checkout main -- $(cat {shlex_quote(file_list_path)})",
        f"git add $(cat {shlex_quote(file_list_path)})",
        f"git commit -S -m {shlex_quote(message)}",
    ]


def build_public_snapshot_verify_command_lines() -> list[str]:
    """Return the canonical checks for the clean public snapshot branch."""
    return [
        'git ls-files | grep -q \'^\\.planning/\' && echo "ABORT: .planning leaked" || echo "clean"',
        "git log --show-signature -1",
    ]


def build_public_snapshot_push_command(
    *,
    branch: str = DEFAULT_RELEASE_BRANCH,
    remote: str = "origin",
    target_branch: str = DEFAULT_BRANCH,
) -> list[str]:
    """Return the canonical source push argv for the clean public snapshot."""
    return [
        "git",
        "push",
        "-u",
        _non_empty("remote", remote),
        f"{_non_empty('release branch', branch)}:{_non_empty('target branch', target_branch)}",
    ]


def build_gitleaks_scan_command(
    *,
    config: str | Path = DEFAULT_SOURCE_SCAN_GITLEAKS_CONFIG,
) -> list[str]:
    """Return the canonical local gitleaks scan argv for release runbook Step 1."""
    config_path = str(Path(_non_empty("gitleaks config", str(config))))
    return ["gitleaks", "detect", "--config", config_path, "--no-banner"]


def build_shape_grep_scan_command_line(
    *,
    pattern: str = DEFAULT_SOURCE_SCAN_TOKEN_PATTERN,
    exclude_dirs: Iterable[str] = DEFAULT_SOURCE_SCAN_EXCLUDE_DIRS,
    sentinel: str = DEFAULT_SOURCE_SCAN_ALLOWED_SENTINEL,
) -> str:
    """Return the canonical local token/PII shape-grep scan command line.

    This is a shell command line, not subprocess argv, because the runbook
    intentionally uses a grep pipeline. Callers print it for operator review;
    they must not execute it.
    """
    pattern_value = _non_empty("source scan token pattern", pattern)
    sentinel_value = _non_empty("source scan allowed sentinel", sentinel)
    exclude_values = [
        _non_empty("source scan exclude dir", exclude_dir)
        for exclude_dir in exclude_dirs
    ]
    if not exclude_values:
        raise ValueError("source scan exclude dirs must contain at least one entry")
    exclude_flags = " ".join(
        f"--exclude-dir={shlex_quote(exclude_dir)}" for exclude_dir in exclude_values
    )
    return (
        f"grep -rInE {shlex_quote(pattern_value)} {exclude_flags} . "
        f"| grep -v {shlex_quote(sentinel_value)}"
    )


def build_source_scan_command_lines() -> list[str]:
    """Return the canonical local source scan commands for release runbook Step 1."""
    return [
        shlex_join(build_gitleaks_scan_command()),
        build_shape_grep_scan_command_line(),
    ]


def build_hf_revision_capture_command_lines(
    *,
    bf16_repo: str = DEFAULT_HF_BF16_REPO,
    nvfp4_repo: str = DEFAULT_HF_NVFP4_REPO,
    bf16_env: str = DEFAULT_HF_REV_BF16_ENV,
    nvfp4_env: str = DEFAULT_HF_REV_NVFP4_ENV,
) -> list[str]:
    """Return the HF immutable revision capture commands for release tagging."""
    bf16_repo_value = _non_empty("BF16 HF repo", bf16_repo)
    nvfp4_repo_value = _non_empty("NVFP4 HF repo", nvfp4_repo)
    bf16_env_value = _non_empty("BF16 HF revision env", bf16_env)
    nvfp4_env_value = _non_empty("NVFP4 HF revision env", nvfp4_env)
    bf16_expr = (
        "from huggingface_hub import HfApi; "
        f"print(HfApi().repo_info({bf16_repo_value!r}).sha)"
    )
    nvfp4_expr = (
        "from huggingface_hub import HfApi; "
        f"print(HfApi().repo_info({nvfp4_repo_value!r}).sha)"
    )
    return [
        f'export {bf16_env_value}=$(python3 -c "{bf16_expr}")',
        f'export {nvfp4_env_value}=$(python3 -c "{nvfp4_expr}")',
        f'echo "BF16=${bf16_env_value} NVFP4=${nvfp4_env_value}"',
    ]


def build_signed_release_tag_message(
    *,
    bf16_repo: str = DEFAULT_HF_BF16_REPO,
    nvfp4_repo: str = DEFAULT_HF_NVFP4_REPO,
    bf16_revision_ref: str = f"${{{DEFAULT_HF_REV_BF16_ENV}}}",
    nvfp4_revision_ref: str = f"${{{DEFAULT_HF_REV_NVFP4_ENV}}}",
) -> str:
    """Return the canonical signed release tag message body."""
    return (
        "V1 release - Gemma-4-31B-IT abliterated (BF16 + NVFP4).\n\n"
        "HF artifacts (immutable revisions):\n"
        f"- BF16:  {_non_empty('BF16 HF repo', bf16_repo)}"
        f"@{_non_empty('BF16 HF revision ref', bf16_revision_ref)}\n"
        f"- NVFP4: {_non_empty('NVFP4 HF repo', nvfp4_repo)}"
        f"@{_non_empty('NVFP4 HF revision ref', nvfp4_revision_ref)}"
    )


def build_signed_release_tag_command_lines(
    *,
    tag: str = DEFAULT_RELEASE_TAG,
    remote: str = "origin",
    bf16_repo: str = DEFAULT_HF_BF16_REPO,
    nvfp4_repo: str = DEFAULT_HF_NVFP4_REPO,
    bf16_env: str = DEFAULT_HF_REV_BF16_ENV,
    nvfp4_env: str = DEFAULT_HF_REV_NVFP4_ENV,
) -> list[str]:
    """Return the signed-tag runbook commands without executing them."""
    tag_value = _non_empty("tag", tag)
    remote_value = _non_empty("remote", remote)
    bf16_env_value = _non_empty("BF16 HF revision env", bf16_env)
    nvfp4_env_value = _non_empty("NVFP4 HF revision env", nvfp4_env)
    message = build_signed_release_tag_message(
        bf16_repo=bf16_repo,
        nvfp4_repo=nvfp4_repo,
        bf16_revision_ref=f"${{{bf16_env_value}}}",
        nvfp4_revision_ref=f"${{{nvfp4_env_value}}}",
    )
    return [
        *build_hf_revision_capture_command_lines(
            bf16_repo=bf16_repo,
            nvfp4_repo=nvfp4_repo,
            bf16_env=bf16_env_value,
            nvfp4_env=nvfp4_env_value,
        ),
        f'test "${{#{bf16_env_value}}}" -eq 40',
        f'test "${{#{nvfp4_env_value}}}" -eq 40',
        shlex_join(["git", "tag", "-s", tag_value, "-m", message]),
        shlex_join(["git", "tag", "-v", tag_value]),
        shlex_join(["git", "push", remote_value, tag_value]),
    ]


def run_gh_command(
    argv: Iterable[str],
    *,
    cwd: str | Path | None = None,
    timeout_seconds: float = DEFAULT_GH_TIMEOUT_SECONDS,
) -> subprocess.CompletedProcess[str]:
    """Run a prebuilt ``gh`` argv through the hardened subprocess seam."""
    command = list(argv)
    if not command:
        raise ValueError("gh command argv must be non-empty")
    if command[0] != "gh":
        raise ValueError("gh command argv must start with 'gh'")
    if timeout_seconds <= 0:
        raise ValueError("gh command timeout_seconds must be positive")
    return subprocess.run(
        command,
        cwd=Path(cwd) if cwd is not None else None,
        check=True,
        text=True,
        capture_output=True,
        timeout=float(timeout_seconds),
    )


def create_github_repo(
    *, cwd: str | Path | None = None
) -> subprocess.CompletedProcess[str]:
    """Create the canonical public GitHub repository via ``gh repo create``."""
    return run_gh_command(build_gh_repo_create_command(), cwd=cwd)


def create_github_release(
    *, cwd: str | Path | None = None
) -> subprocess.CompletedProcess[str]:
    """Create the canonical GitHub Release for ``v1.0.0``."""
    return run_gh_command(build_gh_release_create_command(), cwd=cwd)


def upload_github_release_asset(
    *, cwd: str | Path | None = None
) -> subprocess.CompletedProcess[str]:
    """Upload the canonical paper PDF to the ``v1.0.0`` GitHub Release."""
    return run_gh_command(build_gh_release_upload_command(), cwd=cwd)
