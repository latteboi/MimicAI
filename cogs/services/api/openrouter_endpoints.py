"""One OpenRouter text model's endpoints, for pinning a model to one of them.

Read from `/api/v1/models/{id}/endpoints`, the documented listing the image and speech
syncs already call -- but on demand, when someone opens the Hosts screen, and never in
the daily sync: there are several hundred text models and a pin is set on a handful.

An endpoint is a host *at a tier*. Gemini 3.8 Flash lists six: Google AI Studio and
Google Vertex, each at flex, standard and priority. Its `tag` names exactly one
(`google-ai-studio/flex`, `google-vertex/global/priority`), and `provider.order`
accepts that same tag -- so the tag is the whole of what a pin stores, and a pin names
its tier as well as its host.
"""
from typing import Dict, NamedTuple, Optional, Sequence, Tuple

import orjson

from ...utils.helpers import OPENROUTER_ENDPOINT_TAG
from .openrouter_catalogue import Provider, format_context, format_price
from .openrouter_served import has_served, note_served  # noqa: F401  (note_served is re-exported)

#: The documented listing, with the model id filled in.
ENDPOINTS_URL = "https://openrouter.ai/api/v1/models/{}/endpoints"


class Endpoint(NamedTuple):
    tag: str
    host: str
    #: Per million tokens, discount already applied. None when OpenRouter sent no price.
    prompt_1m: Optional[float]
    completion_1m: Optional[float]
    #: Percentage over the last 30 minutes, as OpenRouter reports it; None when absent.
    uptime: Optional[float]
    #: "flex", "priority", or "" for the standard tier.
    tier: str
    #: False when the endpoint lists its parameters and `temperature` is not among them.
    #: OpenRouter drops an unsupported parameter rather than refusing the request, so a
    #: profile pinned here would lose its temperature without a word said.
    takes_temperature: bool
    #: Per million cached input tokens; None when the endpoint lists no cache price.
    cache_read_1m: Optional[float] = None
    #: OpenRouter's `status` is 0 when the endpoint is working; anything else is degraded.
    healthy: bool = True
    #: Median time to first token and output tokens per second over 30 minutes. OpenRouter
    #: sends both only to a request that carries a key, and null for a quiet endpoint, so
    #: None is common. The latency's unit is documented two ways, so it is only compared
    #: against its siblings, never added to anything.
    latency: Optional[float] = None
    tps: Optional[float] = None
    #: The most this endpoint takes in; a host can serve a model with less than its other hosts.
    context: Optional[int] = None
    #: "fp8", "bf16" and so on; None where OpenRouter says "unknown".
    quantization: Optional[str] = None
    max_output: Optional[int] = None


def _per_million(value) -> Optional[float]:
    try:
        return float(value) * 1_000_000
    except (TypeError, ValueError):
        return None


def _median(stats) -> Optional[float]:
    p50 = stats.get("p50") if isinstance(stats, dict) else None
    return float(p50) if isinstance(p50, (int, float)) and not isinstance(p50, bool) and p50 > 0 else None


def parse_endpoints(body: Optional[bytes]) -> Optional[Tuple[Endpoint, ...]]:
    """Every endpoint in one listing body, cheapest first; None if the body is unreadable.

    An endpoint whose tag would be refused at the wire is left out rather than offered,
    so nothing can be pinned that `resolve_openrouter_endpoint` would then ignore.
    """
    if not body:
        return None
    try:
        parsed = orjson.loads(body)
    except orjson.JSONDecodeError:
        return None
    if not isinstance(parsed, dict):
        return None
    record = parsed["data"] if isinstance(parsed.get("data"), dict) else parsed
    raw = record.get("endpoints")
    if not isinstance(raw, list):
        return None
    out = []
    for item in raw:
        if not isinstance(item, dict):
            continue
        tag = item.get("tag")
        if not (isinstance(tag, str) and OPENROUTER_ENDPOINT_TAG.fullmatch(tag)):
            continue
        pricing = item.get("pricing") if isinstance(item.get("pricing"), dict) else {}
        suffix = tag.rsplit("/", 1)[-1] if "/" in tag else ""
        params = item.get("supported_parameters")
        uptime = item.get("uptime_last_30m")
        out.append(Endpoint(
            tag=tag,
            host=str(item.get("provider_name") or tag.split("/", 1)[0]),
            prompt_1m=_per_million(pricing.get("prompt")),
            completion_1m=_per_million(pricing.get("completion")),
            uptime=float(uptime) if isinstance(uptime, (int, float)) and not isinstance(uptime, bool) else None,
            tier=suffix if suffix in ("flex", "priority") else "",
            takes_temperature=not isinstance(params, list) or "temperature" in params,
            cache_read_1m=_per_million(pricing.get("input_cache_read")),
            healthy=item.get("status", 0) == 0,
            latency=_median(item.get("latency_last_30m")),
            tps=_median(item.get("throughput_last_30m")),
            context=item["context_length"] if isinstance(item.get("context_length"), int) else None,
            quantization=(q if isinstance(q := item.get("quantization"), str) and q != "unknown" else None),
            max_output=(m if isinstance(m := item.get("max_completion_tokens"), int) else None),
        ))

    def cost(e: Endpoint):
        if e.prompt_1m is None or e.completion_1m is None:
            return (1, 0.0, e.tag)
        return (0, e.prompt_1m + e.completion_1m, e.tag)

    # One per tag, the cheapest. OpenRouter can list a host twice under one tag
    # (DeepSeek V4.1 Flash has two `baseten/fp8`, differing only in uptime), and a pin
    # stores nothing but the tag, so the two are one choice -- and a dropdown offering
    # both is refused outright by Discord for the repeated option value.
    seen = set()
    return tuple(e for e in sorted(out, key=cost) if not (e.tag in seen or seen.add(e.tag)))


def option_label(endpoint: Endpoint) -> str:
    """The host, then whatever its tag says beyond the host slug: "Google (Global, Priority)"."""
    extra = [part.upper() if part.startswith(("fp", "int", "bf")) else part.title()
             for part in endpoint.tag.split("/")[1:]]
    return (f"{endpoint.host} ({', '.join(extra)})" if extra else endpoint.host)[:100]


def host_prices(endpoint: Endpoint, *, cache: bool = False) -> str:
    """"$0.26 in, $0.38 out" (a cache price between them when asked), or "price not listed"."""
    if endpoint.prompt_1m is None or endpoint.completion_1m is None:
        return "price not listed"
    parts = [f"{format_price(endpoint.prompt_1m)} in"]
    if cache and endpoint.cache_read_1m is not None:
        parts.append(f"{format_price(endpoint.cache_read_1m)} cache")
    return ", ".join([*parts, f"{format_price(endpoint.completion_1m)} out"])


def option_description(endpoint: Endpoint, *, zdr: bool = False) -> str:
    """Price, uptime and anything that would quietly change a reply, in 100 characters."""
    parts = [host_prices(endpoint)]
    if endpoint.uptime is not None:
        parts.append(f"{endpoint.uptime:.1f}% up")
    if endpoint.tps:
        parts.append(f"{endpoint.tps:.0f} tok/s")
    if not endpoint.takes_temperature:
        parts.append("ignores temperature")
    return (("Zero-retention. " if zdr else "") + ", ".join(parts))[:100]


def served_under_deny(model_id: str, listing) -> frozenset:
    """The tags in `listing` whose host has answered `model_id` under `deny`. A host's other
    tiers and quantisations share its name, and are taken with it: OpenRouter keeps a policy per
    endpoint, so one of them can still be refused, which only makes its pin do nothing."""
    return frozenset(e.tag for e in listing or () if has_served(model_id, e.host))


def base_model_id(model_id: str) -> str:
    """The id the listing is keyed by: `google/gemini-3.8-flash:floor` lists as the model."""
    return model_id.split(":", 1)[0]


#: One reply as the scan prices it: input tokens, the share of them read from cache where the
#: endpoint lists a cache price, and output tokens. A character's turn is mostly a long
#: transcript prefix and a short reply, so the input and cache prices decide more than the output.
SCAN_INPUT_TOKENS = 8000
SCAN_CACHED_SHARE = 0.6
SCAN_OUTPUT_TOKENS = 400
#: What the scan weighs: price of that turn, speed (first token and tokens per second, where
#: OpenRouter reports them), and uptime. A model with no speed figures on any endpoint is
#: judged on the other two.
SCAN_WEIGHTS = {"cost": 0.5, "speed": 0.3, "uptime": 0.2}
#: An endpoint this far down is not offered a pin while a better one exists.
SCAN_MIN_UPTIME = 90.0


def turn_cost(endpoint: Endpoint) -> Optional[float]:
    """Dollars for one `SCAN_*` turn on `endpoint`, or None where it lists no price."""
    if endpoint.prompt_1m is None or endpoint.completion_1m is None:
        return None
    cache = endpoint.cache_read_1m if endpoint.cache_read_1m is not None else endpoint.prompt_1m
    cached = SCAN_INPUT_TOKENS * SCAN_CACHED_SHARE
    return (cached * cache + (SCAN_INPUT_TOKENS - cached) * endpoint.prompt_1m
            + SCAN_OUTPUT_TOKENS * endpoint.completion_1m) / 1_000_000


def best_endpoint(listing, *, only=None) -> Optional[Endpoint]:
    """The endpoint in `listing` that is best overall for a character's replies, or None if empty.

    `only` is a set of tags the data policy accepts: nothing outside it is considered, so the
    pick can be None with a full listing. A server that has not opted in sends
    `data_collection: deny`, which OpenRouter answers by dropping a pinned host that may train
    on prompts, so a pin there would do nothing.

    Left out while some endpoint passes all of these: one OpenRouter reports as unhealthy, under `SCAN_MIN_UPTIME`
    or with no uptime yet (no traffic is no proof), one that drops `temperature` or takes less
    context than the model's other hosts (a pin would change the profile's replies, or cut a
    long chat short, without a word). The rest are scored 0..1 on cost, speed and uptime, each
    against the best of its own listing, so nothing depends on a unit or on how many hosts a
    model has. Flex is scored like any other: a pinned Flex host that reports no capacity routes
    on at standard rates (`allow_fallbacks`), so it is cheap when it runs and costs nothing when not.
    """
    ranked = rank_endpoints(listing, only=only)
    return ranked[0] if ranked else None


def rank_endpoints(listing, *, only=None) -> list:
    """The endpoints `best_endpoint` would consider, best first; a tie keeps the listing's
    order, which is cheapest first. The button walks this until a host passes the data policy."""
    if only is not None:
        listing = [e for e in listing or () if e.tag in only]
    pool = _pool(listing or ())
    scores = _scores(pool)
    return sorted(pool, key=lambda e: -scores[e.tag])


#: A stored pin that names no host: the one ranked first is found at each request.
BEST_ENDPOINT = "best"
#: What OpenRouter is asked to keep to under Best: 8-bit or finer, and hosts that do not say.
FINE_QUANTIZATIONS = ("int8", "fp8", "fp16", "bf16", "fp32", "unknown")
#: How far ahead another host's score must be before Best leaves the one it is on: a change
#: of host loses the prompt cache, and can change how replies read.
BEST_SWITCH_MARGIN = 0.15


def fine_precision(endpoint: Endpoint) -> bool:
    """Whether the host runs at 8-bit or finer, or does not say (first-party hosts often do not)."""
    return endpoint.quantization is None or endpoint.quantization.lower() in FINE_QUANTIZATIONS


def sticky_best(listing, previous: Optional[str], *, only=None) -> Optional[Endpoint]:
    """`best_endpoint`, staying on `previous` while it still passes and is not clearly beaten."""
    ranked = rank_endpoints(listing, only=only)
    if not ranked:
        return None
    held = next((e for e in ranked if e.tag == previous), None)
    if held is not None:
        scores = _scores(ranked)
        if scores[ranked[0].tag] <= scores[held.tag] * (1 + BEST_SWITCH_MARGIN):
            return held
    return ranked[0]


def _pool(listing) -> list:
    """The endpoints `best_endpoint` scores: those passing every rule, else the best it can do.
    4-bit hosts are scored only when no finer one passes the rest."""
    widest = max((e.context or 0 for e in listing), default=0)
    def sound(e):
        return (e.healthy and e.uptime is not None and e.uptime >= SCAN_MIN_UPTIME
                and e.takes_temperature and (e.context or 0) >= widest)

    # A 4-bit host that passes comes after every finer one, and before an unsound one.
    for keep in (lambda e: sound(e) and fine_precision(e), sound, lambda e: True):
        pool = [e for e in listing if keep(e)]
        if pool:
            return pool
    return []


def _scores(pool) -> Dict[str, float]:
    """Each endpoint's 0..1 score against the others in `pool`, by tag."""
    costs = {e.tag: turn_cost(e) for e in pool}
    priced = [c for c in costs.values() if c is not None]
    cheapest = min(priced) if priced else None
    lat = [e.latency for e in pool if e.latency]
    tps = [e.tps for e in pool if e.tps]

    def score(e: Endpoint) -> float:
        cost = costs[e.tag]
        parts = {"cost": 0.0 if cost is None else (1.0 if cost == cheapest else cheapest / cost),
                 "uptime": 0.5 if e.uptime is None else e.uptime / 100.0}
        if lat or tps:
            seen = [min(lat) / e.latency if e.latency else 0.5] if lat else []
            seen += [e.tps / max(tps) if e.tps else 0.5] if tps else []
            parts["speed"] = sum(seen) / len(seen)
        weights = {k: SCAN_WEIGHTS[k] for k in parts}
        return sum(parts[k] * w for k, w in weights.items()) / sum(weights.values())

    return {e.tag: score(e) for e in pool}


#: (value, label, description) of each order the Hosts screen can list a model's endpoints in.
ENDPOINT_SORTS = (
    ("best", "Best Overall", "What Find Best Hosts picks first: price, speed and uptime."),
    ("cheap", "Cheapest Turn", "Lowest price for a typical turn, cached input included."),
    ("fast", "Fastest", "Most tokens per second. OpenRouter reports speed for some hosts only."),
)

#: (value, label, description, test) of each filter. A filter hides what fails it, and
#: applies to the dropdown; Find Best Hosts keeps its own rules. `test(endpoint, zdr_tags)`.
ENDPOINT_FILTERS = (
    ("zdr", "Zero-retention only", "Hosts that keep nothing, which any data policy accepts.",
     lambda e, zdr: e.tag in zdr),
    ("noflex", "Hide Flex", "Hide Flex endpoints: cheaper, but they can report no capacity.",
     lambda e, zdr: e.tier != "flex"),
    ("fine", "8-bit or better", "Hide 4-bit and 6-bit hosts. Hosts that do not say stay.",
     lambda e, zdr: fine_precision(e)),
    ("stated", "Stated precision only", "Hide hosts that do not say how they quantise.",
     lambda e, zdr: e.quantization is not None),
)


def filter_endpoints(listing: Sequence[Endpoint], filters, zdr=frozenset()) -> list:
    """`listing` without what fails any of `filters` (values of `ENDPOINT_FILTERS`)."""
    tests = [test for value, _l, _d, test in ENDPOINT_FILTERS if value in filters]
    return [e for e in listing if all(test(e, zdr) for test in tests)]


def sort_endpoints(listing: Sequence[Endpoint], key: str, *, only=None) -> list:
    """`listing` in the order of `key` (a value of `ENDPOINT_SORTS`); what it lacks goes last.

    Best puts what Find Best Hosts would choose among first, by its score, then the rest by
    the same score: the top of the list is the host the button pins. `only` is the button's:
    the tags a data policy accepts.
    """
    last = float("inf")
    if key == "cheap":
        return sorted(listing, key=lambda e: last if (c := turn_cost(e)) is None else c)
    if key == "fast":
        return sorted(listing, key=lambda e: -e.tps if e.tps else last)
    pool = _pool([e for e in listing if only is None or e.tag in only])
    rest = [e for e in listing if e not in pool]
    scored, others = _scores(pool), _scores(rest)
    return (sorted(pool, key=lambda e: -scored[e.tag]) + sorted(rest, key=lambda e: -others[e.tag]))


def host_line(endpoint: Endpoint, *, zdr: bool = False) -> str:
    """One host on one line, with what it costs and does."""
    label = option_label(endpoint)
    bits = [host_prices(endpoint, cache=True)]
    if endpoint.uptime is not None:
        bits.append(f"{endpoint.uptime:.1f}% up")
    if endpoint.tps:
        bits.append(f"{endpoint.tps:.0f} tok/s")
    if endpoint.context:
        bits.append(format_context(endpoint.context))
    if endpoint.quantization and endpoint.quantization.upper() not in label.upper():
        bits.append(endpoint.quantization.upper())
    if zdr:
        bits.append("zero-retention")
    if not endpoint.takes_temperature:
        bits.append("ignores temperature")
    if not endpoint.healthy:
        bits.append("degraded")
    return f"**{label}**: " + ", ".join(bits)


def host_details(endpoint: Endpoint, provider: Optional[Provider]) -> str:
    """What is known about a host beyond `host_line`, as up to three lines; "" when nothing is."""
    lines = []
    if provider:
        where = " ".join(filter(None, (
            f"Based in {provider.headquarters}." if provider.headquarters else "",
            f"Datacenters: {', '.join(provider.datacenters)}." if provider.datacenters else "")))
        links = ", ".join(f"[{name}](<{url}>)" for name, url in (
            ("Privacy policy", provider.privacy_url), ("Terms", provider.terms_url),
            ("Status", provider.status_url)) if url)
        lines += [text for text in (where, links) if text]
    facts = [f"{endpoint.max_output:,} max output" if endpoint.max_output else "",
             "caches input" if endpoint.cache_read_1m is not None else ""]
    if any(facts):
        lines.append(", ".join(filter(None, facts)).capitalize() + ".")
    return "\n".join(lines)


def _and(words) -> str:
    return words[0] if len(words) == 1 else ", ".join(words[:-1]) + " and " + words[-1]


def why_best(pick: Endpoint, ranked) -> str:
    """Why `pick` heads `ranked` (what `rank_endpoints` returned), read off the figures:
    what it leads on, never what the score might have favoured."""
    if len(ranked) == 1:
        return "The only host considered."
    costs = [c for e in ranked if (c := turn_cost(e)) is not None]
    speeds = [e.tps for e in ranked if e.tps]
    ups = [e.uptime for e in ranked if e.uptime is not None]

    def leads(value, values, best) -> bool:
        """Ahead of the others, not level with them: a tie leads nothing."""
        return value is not None and len(set(values)) > 1 and value == best(values)

    led = [word for word, wins in (("price", leads(turn_cost(pick), costs, min)),
                                   ("speed", leads(pick.tps or None, speeds, max)),
                                   ("uptime", leads(pick.uptime, ups, max))) if wins]
    return (f"Best of {len(ranked)}: leads on {_and(led)}." if led
            else f"Best of {len(ranked)} on price, speed and uptime together.")
