"""Stable syntax fingerprints across supported Python AST versions."""

import ast
import hashlib
import json


def strategy_ast_sha256(code: str) -> str:
    def normalize(node):
        if isinstance(node, ast.AST):
            return {"node": type(node).__name__, "fields": {
                name: normalize(value) for name, value in ast.iter_fields(node)
                if value is not None and value != []
            }}
        if isinstance(node, list):
            return [normalize(item) for item in node]
        return node

    canonical = json.dumps(normalize(ast.parse(code)), sort_keys=True,
                           separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()
