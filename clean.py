import ast
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

GITIGNORE_ENTRIES = [
    "__pycache__/",
    "*.py[cod]",
    ".venv/",
    ".env",
    "data/raw/",
    "data/processed/",
    "data/indexes/",
    "data/eval/checkpoints/",
]


def remove_pycache(root: Path) -> int:
    removed = 0
    for cache_dir in root.rglob("__pycache__"):
        if cache_dir.is_dir():
            shutil.rmtree(cache_dir)
            removed += 1
    for pyc in root.rglob("*.pyc"):
        pyc.unlink(missing_ok=True)
        removed += 1
    return removed


def clean_boilerplate_inits(root: Path) -> list[str]:
    cleaned = []
    for init_file in root.rglob("__init__.py"):
        text = init_file.read_text(encoding="utf-8").strip()
        if not text:
            continue
        try:
            tree = ast.parse(text)
        except SyntaxError:
            continue

        # Empty the file only if it consists purely of a single module docstring
        is_docstring_only = (
            len(tree.body) == 1
            and isinstance(tree.body[0], ast.Expr)
            and isinstance(tree.body[0].value, ast.Constant)
            and isinstance(tree.body[0].value.value, str)
        )
        if is_docstring_only:
            init_file.write_text("", encoding="utf-8")
            cleaned.append(str(init_file.relative_to(root)))
    return cleaned


def update_gitignore(root: Path) -> list[str]:
    gitignore = root / ".gitignore"
    existing = (
        gitignore.read_text(encoding="utf-8").splitlines()
        if gitignore.exists()
        else []
    )
    existing_set = {line.strip() for line in existing}
    added = [entry for entry in GITIGNORE_ENTRIES if entry not in existing_set]
    if added:
        with gitignore.open("a", encoding="utf-8") as f:
            if existing and existing[-1].strip() != "":
                f.write("\n")
            f.write("\n".join(added) + "\n")
    return added


if __name__ == "__main__":
    cache_count = remove_pycache(ROOT)
    inits = clean_boilerplate_inits(ROOT)
    ignored = update_gitignore(ROOT)

    print(f"Removed {cache_count} cache dirs/files.")
    print(f"Emptied {len(inits)} docstring-only __init__.py files: {inits}")
    print(f"Added {len(ignored)} .gitignore rules: {ignored}")