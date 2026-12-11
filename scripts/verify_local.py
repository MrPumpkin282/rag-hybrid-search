import ast
import py_compile
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CODE_DIRS = ("src", "scripts", "frontend")
SLOP_WORDS = re.compile(
    r"\b(comprehensive|seamless|seamlessly|robust|enterprise-grade|cutting-edge|delve|leverage|game-changer)\b",
    re.IGNORECASE,
)


def check_syntax() -> list[str]:
    errors = []
    for folder in CODE_DIRS:
        base = ROOT / folder
        if not base.exists():
            continue
        for py_file in base.rglob("*.py"):
            try:
                py_compile.compile(str(py_file), doraise=True)
            except py_compile.PyCompileError as exc:
                errors.append(f"Syntax error in {py_file.relative_to(ROOT)}: {exc.msg}")
    return errors


def check_slop_signals() -> list[str]:
    warnings = []

    for init_file in ROOT.rglob("__init__.py"):
        text = init_file.read_text(encoding="utf-8").strip()
        if not text:
            continue
        try:
            tree = ast.parse(text)
            if (
                len(tree.body) == 1
                and isinstance(tree.body[0], ast.Expr)
                and isinstance(tree.body[0].value, ast.Constant)
                and isinstance(tree.body[0].value.value, str)
            ):
                warnings.append(f"Boilerplate __init__.py: {init_file.relative_to(ROOT)}")
        except SyntaxError:
            pass

    for folder in CODE_DIRS:
        base = ROOT / folder
        if not base.exists():
            continue
        for py_file in base.rglob("*.py"):
            lines = [ln.strip() for ln in py_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
            if len(lines) < 20:
                continue
            comment_lines = sum(1 for ln in lines if ln.startswith("#"))
            ratio = comment_lines / len(lines)
            if ratio > 0.25:
                warnings.append(
                    f"High comment ratio ({ratio:.0%}): {py_file.relative_to(ROOT)}"
                )

    md_bytes = 0
    for md in ROOT.glob("*.md"):
        text = md.read_text(encoding="utf-8")
        md_bytes += len(text.encode("utf-8"))
        hits = sorted({m.group(0).lower() for m in SLOP_WORDS.finditer(text)})
        if hits:
            warnings.append(f"AI buzzwords in {md.name}: {', '.join(hits)}")
    if md_bytes > 22_000:
        warnings.append(f"Root Markdown still bloated: {md_bytes / 1024:.1f} KB (target < 22 KB)")

    req = ROOT / "requirements.txt"
    if req.exists():
        unpinned = [
            ln.strip()
            for ln in req.read_text(encoding="utf-8").splitlines()
            if ln.strip() and not ln.strip().startswith("#") and "==" not in ln
        ]
        if unpinned:
            warnings.append(f"Unpinned deps in requirements.txt: {len(unpinned)}")

    return warnings


def run_mocked_tests() -> int:
    tests_dir = ROOT / "tests"
    if not tests_dir.exists():
        print("[SKIP] No tests/ directory yet.")
        return 0
    res = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-x", "--tb=short"],
        cwd=ROOT,
    )
    return res.returncode


def main() -> int:
    errors = check_syntax()
    warnings = check_slop_signals()

    if errors:
        print("ERRORS:")
        for e in errors:
            print(f"  - {e}")
        return 1

    print("[OK] Syntax clean across all Python modules.")

    if warnings:
        print("SLOP WARNINGS:")
        for w in warnings:
            print(f"  - {w}")
    else:
        print("[OK] Zero static slop warnings.")

    test_rc = run_mocked_tests()
    if test_rc != 0:
        print("[FAIL] pytest failed.")
        return test_rc

    print("[OK] All local checks passed (0 LLM tokens used).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
