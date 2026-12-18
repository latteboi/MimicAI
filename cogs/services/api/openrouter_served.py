"""Which hosts have answered which model under `data_collection: deny`.

OpenRouter only routes a request sent under `deny` to a host its data policy accepts, so a reply
from one is proof the host does not train on prompts -- learned from the bot's own traffic, which
costs nothing, where asking would spend credit. Kept as (model id, host name) pairs, oldest first
and bounded; the catalogue saves and reloads them (`OpenRouterCatalogue.flush_usage`), and
`served_version` says when they have changed. Its own module so the catalogue and the endpoint
helpers, which import each other's names, can both reach it.
"""
from collections import OrderedDict
from typing import Optional, Tuple

_SERVED_UNDER_DENY: "OrderedDict[Tuple[str, str], None]" = OrderedDict()
_SERVED_KEPT = 512
_served_version = 0


def _key(model_id: str, host: str) -> Tuple[str, str]:
    """The pair as stored: no routing prefix, no `:floor` suffix."""
    return model_id.removeprefix("OPENROUTER/").split(":", 1)[0], host


def served_version() -> int:
    return _served_version


def served_pairs() -> list:
    """Every (model id, host) kept, oldest first, as lists a JSON file holds."""
    return [list(key) for key in _SERVED_UNDER_DENY]


def note_served(model_id: str, host: Optional[str]) -> None:
    """Records that `host` answered `model_id` under `deny`."""
    global _served_version
    if not host:
        return
    key = _key(model_id, host)
    if key not in _SERVED_UNDER_DENY:
        _served_version += 1  # an answer already known is not a change worth writing
    _SERVED_UNDER_DENY[key] = None
    _SERVED_UNDER_DENY.move_to_end(key)
    while len(_SERVED_UNDER_DENY) > _SERVED_KEPT:
        _SERVED_UNDER_DENY.popitem(last=False)


def has_served(model_id: str, host: str) -> bool:
    return _key(model_id, host) in _SERVED_UNDER_DENY


def load_served(pairs) -> None:
    """Takes back what `served_pairs` saved, under whatever has been noted since boot."""
    for pair in pairs if isinstance(pairs, list) else ():
        if isinstance(pair, list) and len(pair) == 2 and all(isinstance(x, str) for x in pair):
            note_served(pair[0], pair[1][:100])
