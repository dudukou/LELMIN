"""Source-tree wrapper for the installed generic MINLP evolution command."""
from import_guard import ensure_repo_path

ensure_repo_path()

from lelmin.minlp_cli import main

if __name__ == "__main__":
    main()
