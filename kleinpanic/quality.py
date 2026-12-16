"""Shared first-party quality-gate targets."""

from __future__ import annotations

import os
import shlex
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
EXCLUDED_FIRST_PARTY_ROOTS = frozenset(
    {
        ".git",
        ".mypy_cache",
        ".planning",
        ".pytest_cache",
        ".ruff_cache",
        ".venv",
        "build",
        "cache",
        "dist",
        # docker/ holds the container build context (sitecustomize.py torch shim) —
        # infra, not first-party application code, so it is NOT a coverage/static
        # target (like build/ and dist/). The shim is exercised only inside the
        # container; its wiring is guarded by test_dockerfile_installs_megacache_shim.
        "docker",
        "output",
        "tests",
        "venv",
    }
)
EXCLUDED_FIRST_PARTY_DIR_NAMES = frozenset(
    {
        "__pycache__",
        ".ipynb_checkpoints",
    }
)


def _is_base_excluded_dir(relative_dir: Path) -> bool:
    parts = relative_dir.parts
    if not parts:
        return False
    if parts[0].startswith(".") or parts[0] in EXCLUDED_FIRST_PARTY_ROOTS:
        return True
    return any(part in EXCLUDED_FIRST_PARTY_DIR_NAMES for part in parts)


def _ignored_roots_from_gitignore(root: Path) -> tuple[Path, ...]:
    ignored: set[Path] = set()
    for dirpath, dirnames, filenames in os.walk(root):
        rel_dir = Path(dirpath).relative_to(root)
        if ".gitignore" in filenames:
            gitignore = Path(dirpath) / ".gitignore"
            for raw_line in gitignore.read_text(encoding="utf-8").splitlines():
                line = raw_line.strip()
                if not line or line.startswith("#") or line.startswith("!"):
                    continue
                normalized = line.removeprefix("/").removesuffix("/")
                if not normalized or any(char in normalized for char in "*?["):
                    continue
                ignored.add(rel_dir / normalized)
        dirnames[:] = [
            dirname
            for dirname in dirnames
            if not _is_base_excluded_dir(rel_dir / dirname)
            and not any(
                (rel_dir / dirname) == ignored_root
                or (rel_dir / dirname).is_relative_to(ignored_root)
                for ignored_root in ignored
            )
        ]
    return tuple(sorted(ignored, key=lambda path: path.as_posix()))


IGNORED_FIRST_PARTY_ROOTS = _ignored_roots_from_gitignore(REPO_ROOT)


def _is_excluded_dir(relative_dir: Path, ignored_roots: tuple[Path, ...]) -> bool:
    if _is_base_excluded_dir(relative_dir):
        return True
    if any(
        relative_dir == ignored_root or relative_dir.is_relative_to(ignored_root)
        for ignored_root in ignored_roots
    ):
        return True
    return False


def _iter_first_party_python_files(root: Path) -> tuple[Path, ...]:
    files: list[Path] = []
    ignored_roots = (
        IGNORED_FIRST_PARTY_ROOTS
        if root == REPO_ROOT
        else _ignored_roots_from_gitignore(root)
    )
    for dirpath, dirnames, filenames in os.walk(root):
        rel_dir = Path(dirpath).relative_to(root)
        dirnames[:] = [
            dirname
            for dirname in dirnames
            if not _is_excluded_dir(rel_dir / dirname, ignored_roots)
        ]
        for filename in filenames:
            if not filename.endswith(".py"):
                continue
            rel_path = rel_dir / filename
            files.append(rel_path)
    return tuple(sorted(files, key=lambda path: path.as_posix()))


def _source_root_sort_key(path: Path) -> tuple[int, str]:
    display = _display_path(path)
    if display == "main.py":
        return (0, display)
    if display == "kleinpanic/":
        return (1, display)
    if display == "scripts/":
        return (2, display)
    return (3, display)


def _display_path(path: Path) -> str:
    display = path.as_posix()
    if path.suffix == ".py":
        return display
    return f"{display}/"


def _prune_nested_roots(paths: set[Path]) -> tuple[Path, ...]:
    pruned: list[Path] = []
    for path in sorted(paths, key=lambda item: item.as_posix()):
        if any(path != other and path.is_relative_to(other) for other in paths):
            continue
        pruned.append(path)
    return tuple(sorted(pruned, key=_source_root_sort_key))


def discover_first_party_python_files(root: Path | None = None) -> tuple[str, ...]:
    """Return every repo-owned Python file that must be covered or analyzed."""
    root = root or REPO_ROOT
    return tuple(path.as_posix() for path in _iter_first_party_python_files(root))


def _discover_source_roots(root: Path | None = None) -> tuple[Path, ...]:
    root = root or REPO_ROOT
    modules: set[Path] = set()
    package_or_directory_roots: set[Path] = set()
    for rel_path in _iter_first_party_python_files(root):
        if len(rel_path.parts) == 1:
            modules.add(rel_path)
            continue
        top_level = Path(rel_path.parts[0])
        if (root / top_level / "__init__.py").is_file():
            package_or_directory_roots.add(top_level)
        else:
            package_or_directory_roots.add(rel_path.parent)
    return (
        *sorted(modules, key=_source_root_sort_key),
        *_prune_nested_roots(package_or_directory_roots),
    )


def discover_first_party_coverage_targets(root: Path | None = None) -> tuple[str, ...]:
    """Return pytest-cov targets for the full first-party Python surface."""
    targets: list[str] = []
    for source_root in _discover_source_roots(root):
        if source_root.suffix == ".py":
            targets.append(source_root.with_suffix("").as_posix())
        else:
            targets.append(source_root.as_posix())
    return tuple(targets)


def discover_first_party_coverage_modules(root: Path | None = None) -> tuple[str, ...]:
    return tuple(_display_path(path) for path in _discover_source_roots(root))


def discover_first_party_static_analysis_targets(
    root: Path | None = None,
) -> tuple[str, ...]:
    return tuple(
        path.as_posix() if path.suffix == ".py" else path.as_posix()
        for path in _discover_source_roots(root)
    )


FIRST_PARTY_PYTHON_FILES = discover_first_party_python_files()
FIRST_PARTY_COVERAGE_TARGETS = discover_first_party_coverage_targets()
FIRST_PARTY_COVERAGE_MODULES = discover_first_party_coverage_modules()
FIRST_PARTY_STATIC_ANALYSIS_TARGETS = discover_first_party_static_analysis_targets()
RELEASE_COVERAGE_EVIDENCE_FRAGMENTS = (
    "pytest",
    *(f"--cov={target}" for target in FIRST_PARTY_COVERAGE_TARGETS),
    "--cov-branch",
    "--cov-fail-under=100",
)
VULTURE_MIN_CONFIDENCE = 60
PYRIGHT_BASELINE_TEST = "tests/test_type_debt_baseline.py"


def vulture_dead_code_command(
    python_executable: str = "python",
    *,
    min_confidence: int = VULTURE_MIN_CONFIDENCE,
) -> list[str]:
    """Return the canonical first-party Vulture gate command.

    Vulture scores unused functions/classes at 60%, so 60 is the strict floor.
    Raising this value would make the gate looser and miss dead callables.
    """
    return [
        python_executable,
        "-m",
        "vulture",
        *FIRST_PARTY_STATIC_ANALYSIS_TARGETS,
        "--min-confidence",
        str(min_confidence),
    ]


def compileall_command(python_executable: str = "python") -> list[str]:
    """Return the canonical first-party bytecode compile gate command."""
    return [
        python_executable,
        "-m",
        "compileall",
        "-q",
        *FIRST_PARTY_STATIC_ANALYSIS_TARGETS,
    ]


def ruff_check_command(python_executable: str = "python") -> list[str]:
    return [python_executable, "-m", "ruff", "check", "."]


def ruff_format_check_command(python_executable: str = "python") -> list[str]:
    return [python_executable, "-m", "ruff", "format", "--check", "."]


def pyright_baseline_command(python_executable: str = "python") -> list[str]:
    return [python_executable, "-m", "pytest", "-q", PYRIGHT_BASELINE_TEST]


def coverage_target_args() -> list[str]:
    return [f"--cov={target}" for target in FIRST_PARTY_COVERAGE_TARGETS]


def coverage_target_shell_args() -> str:
    return " ".join(shlex.quote(arg) for arg in coverage_target_args())


def coverage_target_display() -> str:
    return ", ".join(FIRST_PARTY_COVERAGE_MODULES)
