import fnmatch


def match_scope(pattern: str, target: str) -> bool:
    """Return ``True`` if *target* matches the glob *pattern*.

    A hook registered with ``scope="tool:*"`` matches targets like
    ``"tool:bash"`` or ``"tool:calculator"``.  ``"*"`` matches everything.

    >>> match_scope("tool:*", "tool:bash")
    True
    >>> match_scope("tool:bash", "tool:calculator")
    False
    >>> match_scope("*", "anything")
    True
    """
    return fnmatch.fnmatch(target, pattern)
