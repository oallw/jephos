"""Loading a search tree from a nested JSON file for `jephos search`."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

Node = tuple[str, ...]
"""A node is the tuple of names on the way down to it; the root is the empty tuple."""


class JsonTree:
    """A tree read from `{"name": ..., "description": ..., "children": [...]}` objects. The root's own name is not part of
    any path, and a node with no children (or an empty list) is a leaf. Sibling names must be distinct, since
    a path identifies a node."""

    def __init__(self, spec: Any) -> None:
        self._children: dict[Node, list[Node]] = {}
        self._text: dict[Node, str] = {(): ""}
        self._add_children((), spec, "the root")
        if not self._children[()]:
            raise ValueError('the tree has no children: the root needs a non-empty "children" list')

    def _add_children(self, node: Node, spec: Any, where: str) -> None:
        if not isinstance(spec, dict):
            raise ValueError(f"{where} must be a JSON object, not {type(spec).__name__}")
        children = spec.get("children", [])
        if not isinstance(children, list):
            raise ValueError(f'{where}: "children" must be a list')
        self._children[node] = []
        for position, child in enumerate(children):
            label = f"child {position} of {where}"
            if not isinstance(child, dict):
                raise ValueError(f"{label} must be a JSON object, not {type(child).__name__}")
            name = child.get("name")
            if not isinstance(name, str) or not name:
                raise ValueError(f'{label} needs a non-empty string "name"')
            description = child.get("description")
            if description is not None and not isinstance(description, str):
                raise ValueError(f'{label} ({name!r}): "description" must be a string')
            path = (*node, name)
            if path in self._text:
                raise ValueError(f"{label}: duplicate sibling name {name!r}")
            self._text[path] = f"{name}: {description}" if description else name
            self._children[node].append(path)
            self._add_children(path, child, f"{name!r}")

    def root(self) -> Node:
        return ()

    def children(self, node: Node) -> Sequence[Node]:
        return self._children[node]

    def describe(self, node: Node) -> str:
        return self._text[node]

    def is_leaf(self, node: Node) -> bool:
        return not self._children[node]


def load_tree(path: str | Path) -> JsonTree:
    """Reads and validates a tree file; raises ValueError with a one-line reason when it is not valid."""
    try:
        spec = json.loads(Path(path).read_text())
    except json.JSONDecodeError as error:
        raise ValueError(f"{path}: invalid JSON: {error}") from error
    try:
        return JsonTree(spec)
    except ValueError as error:
        raise ValueError(f"{path}: {error}") from error
