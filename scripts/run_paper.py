from import_guard import ensure_repo_path

ensure_repo_path()

from lelmin.tools.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
