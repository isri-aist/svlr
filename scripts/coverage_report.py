#!/usr/bin/env python
"""Turn recorded coverage data into a refactoring worklist.

Workflow this supports (see COVERAGE.md):

1. Run the real benchmark with ``SVLR_COVERAGE=1`` so every SVLR process writes
   a data file into ``.coverage_data/``.
2. Run this script. It combines those files and reports, beyond the usual
   percentages, the two things a "delete what is unused" refactor needs:

   * modules that were never imported at all;
   * functions/methods inside imported modules whose body never ran.

Symbols whose name appears anywhere under ``tests/`` are flagged so a deletion
candidate that the suite still exercises is not mistaken for dead weight.

The console summary, ``coverage_reports/dead_code.md`` and
``coverage_reports/dead_code.json`` are all derived from the same JSON report,
so they can never disagree.
"""

from __future__ import annotations

import argparse
import ast
import json
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_RCFILE = REPO_ROOT / ".coveragerc"
REPORT_DIR = REPO_ROOT / "coverage_reports"

# Directories holding first-party code. Coverage only auto-discovers unexecuted
# modules inside importable packages, so the ones without an __init__.py
# (scripts/, webserver/) are enumerated here instead.
FIRST_PARTY_DIRS = ("src", "actions", "controller", "tools", "scripts", "webserver")
SKIPPED_DIR_NAMES = {
    "__pycache__",
    ".git",
    ".pixi",
    "third_party",
    "benchmark",
    "vendor",
    "tests",
}
SKIPPED_FILE_NAMES = {"conftest.py"}


@dataclass
class DeadSymbol:
    """A def whose body has no executed statement."""

    qualname: str
    lineno: int
    end_lineno: int
    statements: int
    kind: str
    used_in_tests: bool = False


@dataclass
class FileReport:
    path: str
    statements: int
    executed: int
    percent: float
    dead_symbols: list[DeadSymbol] = field(default_factory=list)

    @property
    def never_imported(self) -> bool:
        # A module that was imported executes at least its own def/import lines.
        return self.statements > 0 and self.executed == 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--rcfile",
        default=str(DEFAULT_RCFILE),
        help="Coverage config file (default: repo .coveragerc).",
    )
    parser.add_argument(
        "--no-combine",
        action="store_true",
        help="Report the already-combined data instead of merging .coverage_data/.coverage.* first.",
    )
    parser.add_argument(
        "--erase-parallel",
        action="store_true",
        help="Delete the per-process data files after combining (default: keep them so later runs accumulate).",
    )
    parser.add_argument(
        "--no-html",
        action="store_true",
        help="Skip the HTML report.",
    )
    parser.add_argument(
        "--min-statements",
        type=int,
        default=1,
        help="Ignore dead defs with fewer executable statements than this (default: 1).",
    )
    parser.add_argument(
        "--top",
        type=int,
        default=25,
        help="How many least-covered files to print (default: 25, 0 for all).",
    )
    return parser.parse_args()


def build_json_report(
    rcfile: str, combine: bool, keep_parallel: bool, html: bool
) -> dict:
    """Combine data files if asked, then emit HTML/JSON reports and return the JSON."""
    import coverage

    if combine:
        combiner = coverage.Coverage(config_file=rcfile)
        try:
            combiner.combine(keep=keep_parallel)
            combiner.save()
        except coverage.misc.CoverageException as exc:  # nothing to combine is fine
            print(f"[coverage-report] combine skipped: {exc}", file=sys.stderr)

    cov = coverage.Coverage(config_file=rcfile)
    cov.load()

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    json_path = Path(cov.config.json_output)
    if not json_path.is_absolute():
        json_path = REPO_ROOT / json_path
    try:
        if html:
            cov.html_report()
        cov.json_report(outfile=str(json_path))
    except coverage.exceptions.NoDataError:
        return {}
    return json.loads(json_path.read_text())


def collect_dead_symbols(
    source_path: Path, executed: set[int], executable: set[int], min_statements: int
) -> list[DeadSymbol]:
    """Find defs in ``source_path`` with no executed statement in their body."""
    try:
        tree = ast.parse(
            source_path.read_text(encoding="utf-8", errors="replace"),
            filename=str(source_path),
        )
    except SyntaxError as exc:
        print(
            f"[coverage-report] skipping unparsable {source_path}: {exc}",
            file=sys.stderr,
        )
        return []

    dead: list[DeadSymbol] = []

    def visit(node: ast.AST, prefix: str) -> None:
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                qualname = f"{prefix}{child.name}"
                is_class = isinstance(child, ast.ClassDef)
                body_start = child.body[0].lineno
                body_range = set(
                    range(body_start, (child.end_lineno or body_start) + 1)
                )
                body_statements = body_range & executable
                if (
                    not is_class
                    and body_statements
                    and not (body_statements & executed)
                ):
                    if len(body_statements) >= min_statements:
                        dead.append(
                            DeadSymbol(
                                qualname=qualname,
                                lineno=child.lineno,
                                end_lineno=child.end_lineno or child.lineno,
                                statements=len(body_statements),
                                kind="async def"
                                if isinstance(child, ast.AsyncFunctionDef)
                                else "def",
                            )
                        )
                        # The whole subtree is dead; nested defs add no information.
                        continue
                visit(child, f"{qualname}.")
            else:
                visit(child, prefix)

    visit(tree, "")
    return dead


def discover_first_party_modules() -> list[Path]:
    """Every first-party .py file, whether or not coverage knows about it."""
    found = [
        path for path in REPO_ROOT.glob("*.py") if path.name not in SKIPPED_FILE_NAMES
    ]
    for dir_name in FIRST_PARTY_DIRS:
        root = REPO_ROOT / dir_name
        if not root.is_dir():
            continue
        for path in root.rglob("*.py"):
            parts = path.relative_to(REPO_ROOT).parts
            if set(parts) & SKIPPED_DIR_NAMES or path.name in SKIPPED_FILE_NAMES:
                continue
            found.append(path)
    return sorted(set(found))


def count_statements(path: Path, cov) -> int:
    """Executable statement count, using coverage's own parser and exclusions."""
    from coverage.python import PythonFileReporter

    try:
        return len(PythonFileReporter(str(path), coverage=cov).lines())
    except Exception as exc:  # unparsable or unreadable: report it, don't crash
        print(f"[coverage-report] could not parse {path}: {exc}", file=sys.stderr)
        return 0


def add_unmeasured_modules(files: list[FileReport], rcfile: str) -> list[FileReport]:
    """Append first-party modules that coverage never touched, as 0% entries."""
    import coverage

    cov = coverage.Coverage(config_file=rcfile)
    known = {file_report.path for file_report in files}
    for path in discover_first_party_modules():
        rel_path = str(path.relative_to(REPO_ROOT))
        if rel_path in known:
            continue
        statements = count_statements(path, cov)
        if not statements:
            continue
        files.append(
            FileReport(path=rel_path, statements=statements, executed=0, percent=0.0)
        )
    return files


def build_test_name_index(tests_dir: Path) -> set[str]:
    """Every identifier-ish token appearing under tests/, for cheap 'still used' hints."""
    names: set[str] = set()
    if not tests_dir.is_dir():
        return names
    token = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
    for path in tests_dir.rglob("*.py"):
        names.update(token.findall(path.read_text(encoding="utf-8", errors="replace")))
    return names


def build_file_reports(
    report: dict, min_statements: int, test_names: set[str]
) -> list[FileReport]:
    files: list[FileReport] = []
    for rel_path, entry in sorted(report.get("files", {}).items()):
        summary = entry["summary"]
        source_path = REPO_ROOT / rel_path
        file_report = FileReport(
            path=rel_path,
            statements=summary["num_statements"],
            executed=summary["covered_lines"],
            percent=summary["percent_covered"],
        )
        if (
            source_path.is_file()
            and summary["num_statements"]
            and summary["missing_lines"]
        ):
            executed = set(entry.get("executed_lines", []))
            executable = executed | set(entry.get("missing_lines", []))
            for symbol in collect_dead_symbols(
                source_path, executed, executable, min_statements
            ):
                name = symbol.qualname.split(".")[-1]
                # Dunders appear in every test file; flagging them would be noise.
                is_dunder = name.startswith("__") and name.endswith("__")
                symbol.used_in_tests = not is_dunder and name in test_names
                file_report.dead_symbols.append(symbol)
        files.append(file_report)
    return files


def compute_totals(files: list[FileReport]) -> dict:
    """Totals over the full first-party scope, including never-imported modules.

    coverage's own totals only cover the files it discovered, so they would
    quietly leave out exactly the modules this report exists to surface.
    """
    statements = sum(f.statements for f in files)
    executed = sum(f.executed for f in files)
    return {
        "num_statements": statements,
        "covered_lines": executed,
        "percent_covered": (100.0 * executed / statements) if statements else 100.0,
    }


def write_markdown(
    files: list[FileReport], report: dict, totals: dict, path: Path
) -> None:
    never_imported = [f for f in files if f.never_imported]
    with_dead = [f for f in files if f.dead_symbols and not f.never_imported]
    dead_symbol_count = sum(len(f.dead_symbols) for f in with_dead)
    dead_symbol_statements = sum(
        s.statements for f in with_dead for s in f.dead_symbols
    )

    lines: list[str] = []
    lines.append("# Coverage-driven dead code report")
    lines.append("")
    lines.append(f"Generated from `{report['meta']['timestamp']}` coverage data.")
    lines.append("")
    lines.append(
        f"- Overall: **{totals['percent_covered']:.1f}%** "
        f"({totals['covered_lines']}/{totals['num_statements']} statements)"
    )
    lines.append(
        f"- Modules never imported: **{len(never_imported)}** "
        f"({sum(f.statements for f in never_imported)} statements)"
    )
    lines.append(
        f"- Never-executed functions in imported modules: **{dead_symbol_count}** "
        f"({dead_symbol_statements} statements)"
    )
    lines.append("")
    lines.append(
        "`[tests]` marks a symbol whose name appears under `tests/`: removing it will "
        "likely break the suite even though the benchmark never ran it."
    )
    lines.append("")

    lines.append("## Modules never imported")
    lines.append("")
    if never_imported:
        lines.append("| Module | Statements |")
        lines.append("| --- | ---: |")
        for file_report in sorted(never_imported, key=lambda f: -f.statements):
            lines.append(f"| `{file_report.path}` | {file_report.statements} |")
    else:
        lines.append("_None._")
    lines.append("")

    lines.append("## Never-executed functions")
    lines.append("")
    if with_dead:
        for file_report in sorted(
            with_dead, key=lambda f: -sum(s.statements for s in f.dead_symbols)
        ):
            dead_statements = sum(s.statements for s in file_report.dead_symbols)
            lines.append(
                f"### `{file_report.path}` — {file_report.percent:.1f}% covered, "
                f"{dead_statements} statements in {len(file_report.dead_symbols)} unused defs"
            )
            lines.append("")
            for symbol in sorted(file_report.dead_symbols, key=lambda s: s.lineno):
                marker = " `[tests]`" if symbol.used_in_tests else ""
                lines.append(
                    f"- `{file_report.path}:{symbol.lineno}` — `{symbol.qualname}` "
                    f"({symbol.statements} statements){marker}"
                )
            lines.append("")
    else:
        lines.append("_None._")
        lines.append("")

    path.write_text("\n".join(lines) + "\n")


def write_json(files: list[FileReport], totals: dict, path: Path) -> None:
    payload = {
        "totals": totals,
        "never_imported": [
            {"path": f.path, "statements": f.statements}
            for f in files
            if f.never_imported
        ],
        "dead_symbols": [
            {
                "path": f.path,
                "qualname": s.qualname,
                "lineno": s.lineno,
                "end_lineno": s.end_lineno,
                "statements": s.statements,
                "kind": s.kind,
                "used_in_tests": s.used_in_tests,
            }
            for f in files
            for s in f.dead_symbols
            if not f.never_imported
        ],
    }
    path.write_text(json.dumps(payload, indent=2) + "\n")


def print_summary(files: list[FileReport], totals: dict, top: int) -> None:
    measured = [f for f in files if f.statements]
    ranked = sorted(measured, key=lambda f: (f.percent, -f.statements))
    if top:
        ranked = ranked[:top]

    print()
    print(
        f"Overall coverage: {totals['percent_covered']:.1f}% "
        f"({totals['covered_lines']}/{totals['num_statements']} statements)"
    )
    print()
    print(f"{'Coverage':>9}  {'Stmts':>6}  {'Dead defs':>9}  File")
    for file_report in ranked:
        print(
            f"{file_report.percent:8.1f}%  {file_report.statements:6d}  "
            f"{len(file_report.dead_symbols):9d}  {file_report.path}"
        )
    print()


def main() -> int:
    args = parse_args()
    report = build_json_report(
        rcfile=args.rcfile,
        combine=not args.no_combine,
        keep_parallel=not args.erase_parallel,
        html=not args.no_html,
    )
    if not report.get("files"):
        print(
            "[coverage-report] no coverage data found; run the benchmark with SVLR_COVERAGE=1 first.",
            file=sys.stderr,
        )
        return 1

    test_names = build_test_name_index(REPO_ROOT / "tests")
    files = add_unmeasured_modules(
        build_file_reports(report, args.min_statements, test_names), args.rcfile
    )
    totals = compute_totals(files)

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    markdown_path = REPORT_DIR / "dead_code.md"
    json_path = REPORT_DIR / "dead_code.json"
    write_markdown(files, report, totals, markdown_path)
    write_json(files, totals, json_path)

    print_summary(files, totals, args.top)
    print(f"Dead-code report: {markdown_path.relative_to(REPO_ROOT)}")
    print(f"Machine-readable: {json_path.relative_to(REPO_ROOT)}")
    if not args.no_html:
        print(f"HTML report:      coverage_reports/html/index.html")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
