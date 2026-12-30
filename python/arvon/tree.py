"""Tuple, list and dictionary trees shared by Python transforms."""

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class TreeSpec:
    kind: type | None
    children: tuple = ()
    keys: tuple = ()

    def axes(self, spec):
        """Expand a scalar axis or matching container prefix to one axis per leaf."""
        if not isinstance(spec, (list, tuple, dict)):
            if self.kind is None:
                yield spec
            else:
                for child in self.children:
                    yield from child.axes(spec)
            return
        if (
            self.kind is dict
            and isinstance(spec, dict)
            and spec.keys() == set(self.keys)
        ):
            values = (spec[key] for key in self.keys)
        elif (
            self.kind in (list, tuple)
            and isinstance(spec, (list, tuple))
            and len(spec) == len(self.children)
        ):
            values = spec
        else:
            raise ValueError("axis specification does not match the value tree")
        for child, value in zip(self.children, values, strict=True):
            yield from child.axes(value)


_LEAF = TreeSpec(None)


def _flatten(value, leaves):
    if isinstance(value, dict):
        return TreeSpec(
            dict, tuple(_flatten(x, leaves) for x in value.values()), tuple(value)
        )
    if isinstance(value, (tuple, list)):
        kind = tuple if isinstance(value, tuple) else list
        return TreeSpec(kind, tuple(_flatten(x, leaves) for x in value))
    leaves.append(value)
    return _LEAF


def tree_flatten(tree):
    """Return leaves in traversal order and a descriptor preserving container types."""
    # Keep recursion outside the local scope. Self-referencing closures would
    # retain every Tensor chunk until cyclic garbage collection runs.
    leaves = []
    spec = _flatten(tree, leaves)
    return leaves, spec


def _build(node, values):
    if node.kind is None:
        try:
            return next(values)
        except StopIteration as exc:
            raise ValueError("too few leaves for tree") from exc
    children = (_build(child, values) for child in node.children)
    if node.kind is dict:
        return dict(zip(node.keys, children, strict=True))
    return node.kind(children)


def tree_unflatten(spec, leaves):
    values = iter(leaves)
    result = _build(spec, values)
    if any(True for _ in values):
        raise ValueError("too many leaves for tree")
    return result


def tree_map(func, tree):
    leaves, spec = tree_flatten(tree)
    return tree_unflatten(spec, map(func, leaves))
