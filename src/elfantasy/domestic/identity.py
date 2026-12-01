"""Domestic player -> EuroLeague player crosswalk.

A domestic player is identified by provider and the provider's own id
(``acb:licence``, ``ibba:registration`` -- a per-season registration, not a
person -- or ``lkl:slug``). He is matched only against EuroLeague players
registered with the club of one of his games on that game's date.

The crosswalk says who a domestic player is, not which of his games count:
each observation is checked on its own against the EuroLeague registration in
force on its date (``on_roster``) when the evidence is built, so a later
appearance never makes an earlier one (before he was registered, or at a
former club) his current club's evidence.

Methods, in order:
  reviewed  an entry in ``seasons/<season>/domestic_crosswalk.yaml`` (a code,
            or null to reject a proposal)
  exact     the same name tokens as exactly one candidate
  strong    a candidate's surname among his tokens and the first name (or
            its initial) matching, exactly one such candidate
Everything else is left unresolved, with the candidates that were considered:
an ambiguous surname is never accepted automatically.
"""

from __future__ import annotations

import json
import re
import unicodedata
from pathlib import Path

import yaml

SUFFIXES = {"jr", "sr", "ii", "iii", "iv"}


def _tokens(name: str) -> list[str]:
    """Name tokens in order, first name first: 'T.J Leaf' -> [tj, leaf],
    'NKAMHOUA, OLIVIER' -> [olivier, nkamhoua], accents and Jr/II dropped.
    (The project's ``normalise_name`` sorts its tokens, which loses which one
    is the surname.)"""
    s = "".join(
        c for c in unicodedata.normalize("NFKD", name or "") if not unicodedata.combining(c)
    )
    if "," in s:
        last, first = s.split(",", 1)
        s = f"{first} {last}"
    s = re.sub(r"[\"']", " ", s).replace(".", "")
    s = re.sub(r"[^A-Za-z0-9\s]", " ", s)
    return [t for t in s.lower().split() if t not in SUFFIXES]


def _names(c: dict) -> list[list[str]]:
    """A EuroLeague player's name as priced and as registered ('NKAMHOUA, OLIVIER'
    when the price list wrote Nkamboua)."""
    out = []
    for n in (c.get("name"), c.get("api_name")):
        t = _tokens(n or "")
        if t and t not in out:
            out.append(t)
    return out


def _same_first(first: str, tokens: list[str]) -> bool:
    """Same first name, its initial, or one a 3+ letter prefix of the other (Will / William)."""
    for x in tokens:
        if x == first or (len(x) == 1 and x == first[0]):
            return True
        if min(len(x), len(first)) >= 3 and (x.startswith(first) or first.startswith(x)):
            return True
    return False


def on_roster(p: dict, club: str, day: str | None) -> bool:
    """Registered with ``club`` on ``day`` (any of his stints there)."""
    stints = p.get("registrations") or [
        {
            "club": p.get("club"),
            "from": p.get("registered_from"),
            "until": p.get("registered_until"),
        }
    ]
    return any(
        s.get("club") == club
        and (not day or not s.get("from") or s["from"] <= day)
        and (not day or not s.get("until") or day <= s["until"])
        for s in stints
    )


def _variants(line: dict) -> list[list[str]]:
    names = [line.get("name") or ""]
    extra = line.get("extra") or {}
    if extra.get("first_name") or extra.get("last_name"):
        names.append(f"{extra.get('first_name') or ''} {extra.get('last_name') or ''}")
    if extra.get("display_name"):
        names.append(extra["display_name"])
    out = []
    for n in names:
        t = _tokens(n)
        if t and t not in out:
            out.append(t)
    return out


def match_player(variants: list[list[str]], candidates: list[dict]) -> tuple[str, list[dict]]:
    """(method, matches): 'exact' or 'strong' with one match, else 'ambiguous' / 'none'."""
    exact = [c for c in candidates if any(set(n) == set(v) for n in _names(c) for v in variants)]
    if len(exact) == 1:
        return "exact", exact
    strong = []
    for c in candidates:
        if any(
            len(ct) >= 2 and ct[-1] in v and _same_first(ct[0], [x for x in v if x != ct[-1]])
            for ct in _names(c)
            for v in variants
        ):
            strong.append(c)
    if len(strong) == 1:
        return "strong", strong
    return ("ambiguous", strong or exact) if (strong or exact) else ("none", [])


def load_overrides(path: Path) -> dict[str, dict]:
    if not path.is_file():
        return {}
    doc = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    out = {}
    for provider, rows in (doc.get("players") or {}).items():
        for pid, entry in (rows or {}).items():
            out[f"{provider}:{pid}"] = entry if isinstance(entry, dict) else {"el_code": entry}
    return out


def build_crosswalk(lines: list[dict], pool: list[dict], overrides: dict[str, dict]) -> dict:
    """Match every domestic player of a EuroLeague club's team; returns
    {'players': {provider:id: entry}, 'unresolved': [...]}"""
    players = [p for p in pool if p.get("code") and p.get("pos") != "HC"]
    by_code = {p["code"]: p for p in players}
    seen: dict[str, dict] = {}
    for ln in lines:
        if not ln.get("club"):
            continue
        k = f"{ln['provider']}:{ln['player_id']}"
        s = seen.setdefault(k, {"provider": ln["provider"], "player_ns": ln["player_ns"],
                                "player_id": ln["player_id"], "names": [], "contexts": [],
                                "lines": []})  # fmt: skip
        if ln.get("name") and ln["name"] not in s["names"]:
            s["names"].append(ln["name"])
        s["contexts"].append((ln.get("local_date") or "", ln["club"]))
        s["lines"].append(ln)
    out, unresolved = {}, []
    for k, s in sorted(seen.items()):
        contexts = sorted(set(s["contexts"]))  # (date, club), oldest first
        dates = [d for d, _ in contexts if d]
        entry = {"provider": s["provider"], "player_ns": s["player_ns"], "player_id": s["player_id"],
                 "club": contexts[-1][1], "clubs": sorted({c for _, c in contexts}), "names": s["names"],
                 "first_seen": min(dates, default=None), "last_seen": max(dates, default=None),
                 "games": len(s["lines"])}  # fmt: skip
        if k in overrides:
            code = overrides[k].get("el_code")
            entry.update(method="reviewed", el_code=code, el_name=by_code.get(code, {}).get("name"),
                         note=overrides[k].get("note"))  # fmt: skip
            out[k] = entry
            continue
        # Anyone registered with the club of one of his games on its date: a match
        # does not by itself make every game of his evidence (see the docstring).
        cands = [p for p in players if any(on_roster(p, c, d or None) for d, c in contexts)]
        variants = []
        for ln in s["lines"]:
            for v in _variants(ln):
                if v not in variants:
                    variants.append(v)
        method, hits = match_player(variants, cands)
        if method in ("exact", "strong"):
            entry.update(method=method, el_code=hits[0]["code"], el_name=hits[0]["name"])
            out[k] = entry
        else:
            entry.update(method=method, el_code=None, candidates=[h["name"] for h in hits],
                         candidate_codes=[h["code"] for h in hits])  # fmt: skip
            unresolved.append(entry)
            out[k] = entry
    return {"players": out, "unresolved": unresolved}


def write_crosswalk(root: Path, crosswalk: dict) -> Path:
    path = Path(root) / "identity" / "crosswalk.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(crosswalk, indent=1, ensure_ascii=False, sort_keys=True), encoding="utf-8"
    )
    return path


def read_crosswalk(root: Path) -> dict:
    path = Path(root) / "identity" / "crosswalk.json"
    return (
        json.loads(path.read_text(encoding="utf-8"))
        if path.is_file()
        else {"players": {}, "unresolved": []}
    )
