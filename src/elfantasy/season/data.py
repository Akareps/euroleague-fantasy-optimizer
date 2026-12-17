"""Downloaded and third-party data for a season (kept out of git).

Layout under ``<data dir>/cache/seasons/<name>/``::

    prior/joined.json            opening prices joined to rosters and last season
    prior/people_<code>.json     rosters (EuroLeague API)
    prior/stats_<prev>_acc.json  last season's totals (EuroLeague API)
    prior/prices_round_01.csv    the opening price list (rank,player,club,pos,price)
    prior/http/                  cached last-season box scores (league-level fits)
    games.json                   this season's schedule and results
    boxes/round_NN.json          box scores, one file per round
    prices/round_NN.csv          a published price list valid for round NN
    out/                         projections and plans written by the commands
"""

from __future__ import annotations

import csv
import json
from dataclasses import asdict
from pathlib import Path

from elfantasy.data.http import HttpClient
from elfantasy.data.injuries import normalise_name
from elfantasy.season.inputs import Key, SeasonInputs, key

API = "https://api-live.euroleague.net"


class SeasonDataError(RuntimeError):
    pass


class SeasonData:
    def __init__(self, root: Path) -> None:
        self.root = Path(root)

    @classmethod
    def for_season(cls, data_dir: Path, season: SeasonInputs) -> SeasonData:
        return cls(Path(data_dir) / "cache" / "seasons" / season.name)

    # ------------------------------------------------------------ paths
    @property
    def prior_dir(self) -> Path:
        return self.root / "prior"

    @property
    def games_file(self) -> Path:
        return self.root / "games.json"

    def box_file(self, round_no: int) -> Path:
        return self.root / "boxes" / f"round_{round_no:02d}.json"

    def price_list_file(self, round_no: int) -> Path:
        return self.root / "prices" / f"round_{round_no:02d}.csv"

    @property
    def out_dir(self) -> Path:
        d = self.root / "out"
        d.mkdir(parents=True, exist_ok=True)
        return d

    def projections_file(self, round_no: int) -> Path:
        return self.out_dir / f"projections_round_{round_no:02d}.json"

    # ------------------------------------------------------------ reading
    def games(self) -> dict[str, dict]:
        """game identifier -> raw API record."""
        if not self.games_file.is_file():
            raise SeasonDataError(f"no schedule at {self.games_file}: run `elfantasy season fetch`")
        rows = json.loads(self.games_file.read_text(encoding="utf-8"))["data"]
        return {g["identifier"]: g for g in rows}

    def boxes(self, rounds) -> dict[int, dict[str, dict]]:
        """round -> player code -> box-score line."""
        out = {}
        for r in rounds:
            f = self.box_file(r)
            if not f.is_file():
                raise SeasonDataError(
                    f"no box scores for round {r} at {f}: run `elfantasy season fetch`"
                )
            out[r] = {ln["player_id"]: ln for ln in json.loads(f.read_text(encoding="utf-8"))}
        return out

    def price_lists(self, season: SeasonInputs) -> dict[int, dict[Key, float]]:
        """Price lists by the round they are valid for (not round 1: opening
        prices come with the prior): the published lists in ``prices/`` and,
        for every other round, the last public list archived for it (captured
        before the round's last game day: ``round_of_capture``), its names
        matched to the pool's. Without these, a buy on the opening list was
        priced by replaying estimated changes from the last list on disk.

        The public list is updated some days after a round's prices change:
        a capture that still shows an earlier round's prices (STALE_SHARE or
        more of them unchanged; an updated list changed 75-80% of them in
        Rounds 13-16) is not that round's list, and the estimate stands."""
        out: dict[int, dict[Key, float]] = {}
        for f in sorted((self.root / "prices").glob("round_[0-9][0-9].csv")):
            rnd = int(f.stem.split("_")[1])
            with f.open(encoding="utf-8") as fh:
                out[rnd] = {
                    key(season.clubs.get(r["club"], r["club"]), r["player"]): float(r["price"])
                    for r in csv.DictReader(fh)
                }
        by_round: dict[int, list[dict]] = {}
        for r in self._public_prices():
            by_round.setdefault(r["round"], []).append(r)
        pool_file = self.prior_dir / "joined.json"
        pool = json.loads(pool_file.read_text(encoding="utf-8")) if pool_file.is_file() else []
        for rnd in sorted(by_round):
            if rnd < 2 or rnd in out:  # a list on disk for the round wins
                continue
            rows = by_round[rnd]
            last = max(r["captured_at"] for r in rows)
            prices = match_public_prices(
                [r for r in rows if r["captured_at"] == last], pool, season
            )
            earlier = [r for r in out if r < rnd]
            if earlier and unchanged_share(out[max(earlier)], prices) >= STALE_SHARE:
                continue  # not updated since that round's list: not this round's prices
            out[rnd] = prices
        return out

    def played_rounds(self) -> list[int]:
        """Rounds whose every game is final and whose box scores are on disk."""
        by_round: dict[int, list[bool]] = {}
        for g in self.games().values():
            by_round.setdefault(int(g["round"]), []).append(bool(g["played"]))
        return [
            r for r, done in sorted(by_round.items()) if all(done) and self.box_file(r).is_file()
        ]

    # ------------------------------------------------------------ fetching
    def _http(self) -> HttpClient:
        return HttpClient(cache_dir=self.root / "http", ttl_seconds=3600, min_interval=1.5)

    def fetch_games(self, season: SeasonInputs) -> int:
        body = self._http().get(f"{API}/v2/competitions/E/seasons/{season.code}/games", None)
        if body is None:
            raise SeasonDataError("could not download the schedule")
        self.games_file.parent.mkdir(parents=True, exist_ok=True)
        self.games_file.write_text(body, encoding="utf-8")
        return len(json.loads(body)["data"])

    def fetch_boxes(self, season: SeasonInputs, round_no: int) -> int:
        from elfantasy.data.euroleague import EuroleagueClient

        client = EuroleagueClient(self._http(), season=season.code)
        games = [g for g in client.fetch_games() if g.round == round_no]
        if not games or not all(g.played for g in games):
            raise SeasonDataError(f"round {round_no} is not finished yet")
        lines = []
        for g in games:
            lines += [asdict(b) for b in client.fetch_game_boxscore(g)]
        self.box_file(round_no).parent.mkdir(parents=True, exist_ok=True)
        self.box_file(round_no).write_text(json.dumps(lines), encoding="utf-8")
        return len(lines)

    def fetch_prior(self, season: SeasonInputs) -> list[str]:
        """Rosters and last season's totals (three throttled, cached requests)."""
        http = HttpClient(cache_dir=self.prior_dir / "http", ttl_seconds=6 * 3600, min_interval=2.0)
        targets = {
            f"people_{season.code}.json": (
                f"{API}/v2/competitions/E/seasons/{season.code}/people",
                {"personType": "J"},
            ),
            f"stats_{season.previous_code}_acc.json": (
                f"{API}/v3/competitions/E/statistics/players/traditional",
                {"seasonMode": "Single", "seasonCode": season.previous_code,
                 "statisticMode": "Accumulated", "limit": 1000},
            ),
        }  # fmt: skip
        saved = []
        self.prior_dir.mkdir(parents=True, exist_ok=True)
        for name, (url, params) in targets.items():
            body = http.get(url, params)
            if body is None:
                raise SeasonDataError(f"could not download {url}")
            (self.prior_dir / name).write_text(body, encoding="utf-8")
            saved.append(name)
        return saved

    def refresh_rosters(self, season: SeasonInputs) -> int:
        """Today's registrations from the league's roster feed (not cached), with
        a dated copy in the archive. Clubs sign and release players all season."""
        http = HttpClient(cache_dir=self.prior_dir / "http", ttl_seconds=0, min_interval=2.0)
        body = http.get(
            f"{API}/v2/competitions/E/seasons/{season.code}/people", {"personType": "J"}
        )
        if body is None:
            raise SeasonDataError("could not download the rosters")
        self.prior_dir.mkdir(parents=True, exist_ok=True)
        (self.prior_dir / f"people_{season.code}.json").write_text(body, encoding="utf-8")
        from elfantasy.season.archive import Archive

        Archive(self.root / "archive").raw("rosters", f"people_{season.code}", body)
        return len(json.loads(body)["data"])

    def _public_prices(self) -> list[dict]:
        """Every archived public price list (they can lag the app and its
        clubs), each row with ``round``: the round it was captured for."""
        path = self.root / "archive" / "tables" / "prices_public.jsonl"
        if not path.is_file():
            return []
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
        games = self.games() if self.games_file.is_file() else {}
        rounds = {c: round_of_capture(c, games) for c in {r["captured_at"] for r in rows}}
        return [{**r, "round": rounds[r["captured_at"]]} for r in rows if rounds[r["captured_at"]]]

    def join_prior(self, season: SeasonInputs) -> tuple[int, list[str], dict[str, list[str]]]:
        """Opening prices + rosters + last season's per-game stats -> joined.json.

        Matching is by normalised name within the club, then by unique token
        overlap ("TJ" vs "T.J.", middle names). Every matched player takes his
        current club and registration dates from the roster feed. Registered
        players missing from the opening list are added, priced from the
        latest public list where it names them (else ``price_unknown``).
        Returns (rows, unmatched opening-list players, report of added,
        moved, released and unpriced players).
        """
        prices_csv = self.prior_dir / "prices_round_01.csv"
        if not prices_csv.is_file():
            raise SeasonDataError(f"put the opening price list at {prices_csv}")
        with prices_csv.open(encoding="utf-8") as fh:
            prices = list(csv.DictReader(fh))
        people = json.loads(
            (self.prior_dir / f"people_{season.code}.json").read_text(encoding="utf-8")
        )["data"]
        stats = json.loads(
            (self.prior_dir / f"stats_{season.previous_code}_acc.json").read_text(encoding="utf-8")
        )["players"]
        # One row per registration: a player who moved keeps his old club's row too.
        roster = [
            {"code": p["person"]["code"], "name": p["person"]["name"], "club": p["club"]["code"],
             "last_team": p.get("lastTeam")}
            for p in people
        ]  # fmt: skip
        current = current_registrations(people)
        history = registration_history(people)
        by_code = {s["player"]["code"]: s for s in stats}

        def tokens(name: str) -> set[str]:
            return {t for t in normalise_name(name).split() if len(t) > 1}

        def with_stats(rec: dict, code: str) -> dict:
            s = by_code.get(code)
            if s and s["gamesPlayed"]:
                gp = s["gamesPlayed"]
                rec["el25"] = {"team": s["player"]["team"]["code"], "gp": gp,
                               "min": s["minutesPlayed"] / gp, "pts": s["pointsScored"] / gp,
                               "pir": s["pir"] / gp}  # fmt: skip
            reg = current.get(code)
            if reg:
                rec.update(club=reg["club"], registered_from=reg["start"],
                           registered_until=reg["until"], registrations=history[code])  # fmt: skip
            return rec

        # A partial-name match may not take an ID another player matched exactly
        # (Vitto Brown is not on the preseason roster; "Brown" must not make him
        # Anthony Brown), nor one an earlier partial match already took.
        claimed = {
            r["code"]
            for row in prices
            for r in roster
            if r["club"] == season.clubs.get(row["club"], row["club"])
            and normalise_name(r["name"]) == normalise_name(row["player"])
        }
        out, unmatched = [], []
        report: dict[str, list[str]] = {"added": [], "moved": [], "released": [], "unpriced": []}
        for row in prices:
            club = season.clubs.get(row["club"], row["club"])
            rec = {
                "name": row["player"],
                "club": club,
                "pos": row["pos"],
                "price": float(row["price"]),
            }
            if row["pos"] == "HC":
                out.append(rec)
                continue
            want = normalise_name(row["player"])
            cands = [r for r in roster if r["club"] == club and normalise_name(r["name"]) == want]
            if not cands:
                scored = sorted(
                    (
                        (len(tokens(row["player"]) & tokens(r["name"])), r)
                        for r in roster
                        if r["club"] == club and r["code"] not in claimed
                    ),
                    key=lambda t: -t[0],
                )
                scored = [s for s in scored if s[0]]
                if scored and (len(scored) == 1 or scored[0][0] > scored[1][0]):
                    cands = [scored[0][1]]
                    claimed.add(scored[0][1]["code"])
            if not cands:
                # The feed can drop a mover's earlier registration (Kamenjas's at
                # Dubai, December): the same exact name registered at one other
                # club is him. Otherwise he would stay as a second, code-less
                # player of the same name at his old club.
                elsewhere = {r["code"]: r for r in roster if normalise_name(r["name"]) == want}
                if len(elsewhere) == 1 and next(iter(elsewhere)) not in claimed:
                    cands = list(elsewhere.values())
                    claimed.add(cands[0]["code"])
            if not cands:
                unmatched.append(f"{row['player']} ({club})")
                rec["code"] = None
                out.append(rec)
                continue
            r = cands[0]
            rec.update(code=r["code"], api_name=r["name"], last_team=r["last_team"])
            with_stats(rec, r["code"])
            if rec["club"] != club:
                report["moved"].append(f"{rec['name']} ({club} -> {rec['club']})")
            if rec.get("registered_until"):
                report["released"].append(
                    f"{rec['name']} ({rec['club']}, {rec['registered_until']})"
                )
            out.append(rec)

        # Registered now but not on the opening list: signings, and players the
        # list missed. Priced from the archived public lists, matched by name:
        # ``price_obs`` [[round, price]] holds each round a list was captured
        # for, so a replay of an earlier round never sees a later price.
        public = self._public_prices()
        names = {q["player"] for q in public}
        seen = {r.get("code") for r in out}
        for code, reg in sorted(current.items()):
            if code in seen or reg["until"]:
                continue
            name = feed_name(reg["name"])
            want = normalise_name(name)
            match = [n for n in names if normalise_name(n) == want]
            if not match:
                scored = [(len(tokens(name) & tokens(n)), n) for n in names]
                best = max((s for s, _ in scored), default=0)
                top = [n for s, n in scored if s == best and s >= 2]
                match = top if len(top) == 1 else []
            hit = sorted(
                (q for q in public if q["player"] in match), key=lambda q: q["captured_at"]
            )
            rec = {"name": name, "club": reg["club"], "code": code, "api_name": reg["name"],
                   "last_team": reg["last_team"], "added": True,
                   "pos": hit[-1]["pos"] if hit else POSITIONS.get(reg["position"], "F")}  # fmt: skip
            latest = {q["round"]: float(q["price"]) for q in hit}  # last capture per round
            price_obs = sorted([r, p] for r, p in latest.items())
            if hit:
                rec.update(price=float(hit[-1]["price"]), price_obs=price_obs)
            else:
                rec.update(price=UNKNOWN_PRICE, price_unknown=True)
                report["unpriced"].append(f"{name} ({reg['club']})")
            out.append(with_stats(rec, code))
            report["added"].append(
                f"{name} ({reg['club']}, from {reg['start']}"
                + (
                    f", {float(hit[-1]['price']):.1f} from R{price_obs[0][0]}"
                    if hit
                    else ", price unknown"
                )
                + ")"
            )
        (self.prior_dir / "joined.json").write_text(
            json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8"
        )
        return len(out), unmatched, report

    def pool_gaps(self, rounds: int = 2) -> list[str]:
        """Players with minutes in the last ``rounds`` finished rounds who are
        not in the player pool, or are there under another club."""
        pool = {
            r.get("code"): r
            for r in json.loads((self.prior_dir / "joined.json").read_text(encoding="utf-8"))
            if r.get("code")
        }
        played = self.played_rounds()[-rounds:]
        gaps = {}
        for r, box in self.boxes(played).items():
            for ln in box.values():
                p = pool.get(ln["player_id"])
                clubs = (
                    {p["club"], *(s["club"] for s in p.get("registrations") or [])} if p else set()
                )
                if ln["minutes"] > 0 and ln["team_code"] not in clubs:
                    gaps[ln["player_id"]] = f"{ln['player_id']} ({ln['team_code']}, R{r})" + (
                        "" if p is None else f": pool has {p['name']} at {p['club']}"
                    )
        return sorted(gaps.values())


POSITIONS = {"Guard": "G", "Forward": "F", "Center": "C", "Centre": "C"}
UNKNOWN_PRICE = 4.0  # placeholder for a player with no price yet (never bought at it)


def feed_name(name: str) -> str:
    """'WALKER IV, LONNIE' -> 'Lonnie Walker IV'."""
    last, _, first = name.partition(",")
    fixed = {"Ii": "II", "Iii": "III", "Iv": "IV", "Jr": "Jr."}
    words = f"{first.strip()} {last.strip()}".title().split()
    return " ".join(fixed.get(w, w) for w in words)


def _registration(p: dict) -> dict:
    active = p.get("active", True)
    return {"name": p["person"]["name"], "club": p["club"]["code"],
            "start": (p.get("startDate") or "")[:10] or None,
            "until": None if active else (p.get("endDate") or "")[:10] or None,
            "active": active, "last_team": p.get("lastTeam"),
            "position": p.get("positionName", "")}  # fmt: skip


def current_registrations(people: list[dict]) -> dict[str, dict]:
    """player code -> his current registration: the latest active one, else
    (released) the last one, with its start and, if released, end date."""
    out: dict[str, dict] = {}
    for p in people:
        code = p["person"]["code"]
        reg = _registration(p)
        old = out.get(code)
        if old is None or (reg["active"], reg["start"] or "") > (old["active"], old["start"] or ""):
            out[code] = reg
    return out


def registration_history(people: list[dict]) -> dict[str, list[dict]]:
    """player code -> every registration this season, oldest first:
    [{"club", "from", "until"}] (``until`` None while active). A transfer
    keeps his earlier club for the rounds he played there."""
    out: dict[str, list[dict]] = {}
    for p in people:
        reg = _registration(p)
        out.setdefault(p["person"]["code"], []).append(
            {"club": reg["club"], "from": reg["start"], "until": reg["until"]}
        )
    for stints in out.values():
        stints.sort(key=lambda s: s["from"] or "")
    return out


NAME_SUFFIXES = {"jr", "sr", "ii", "iii", "iv"}
STALE_SHARE = 0.6  # a list with this share of an earlier list's prices unchanged is not updated


def unchanged_share(a: dict[Key, float], b: dict[Key, float]) -> float:
    """Share of the players on both lists whose price is the same (0 below
    five in common: too few to tell)."""
    common = a.keys() & b.keys()
    return sum(a[k] == b[k] for k in common) / len(common) if len(common) >= 5 else 0.0


def _surname(name: str) -> str | None:
    """The last word of the family name as written ("SURNAME, Name" or
    "Name Surname", suffixes such as IV dropped). normalise_name sorts the
    words, so it cannot say which one is the surname."""
    base = name.partition(",")[0] if "," in name else name
    words = [normalise_name(w) for w in base.replace("-", " ").split()]
    words = [w for w in words if w and w not in NAME_SUFFIXES]
    return words[-1] if words else None


def match_public_prices(
    rows: list[dict], pool: list[dict], season: SeasonInputs
) -> dict[Key, float]:
    """One public list's prices, keyed by the pool's names: the same name at
    that club, else the one pool player who has been at that club with the
    same surname ("Olek" / Aleksander Balcerowski, Lonnie Walker / Lonnie
    Walker IV). A row that fits no one, or more than one, keeps its own
    spelling, which names nobody: that player keeps his estimated price."""
    at_club: dict[str, set[str]] = {}
    for p in pool:
        for c in {p["club"], *(s["club"] for s in p.get("registrations") or [])}:
            at_club.setdefault(c, set()).add(p["name"])
    out: dict[Key, float] = {}
    pending = []
    for r in rows:
        if r.get("price") is None:
            continue
        club = season.clubs.get(r["club"], r["club"])
        names = at_club.get(club, set())
        if key(club, r["player"]) in {key(club, n) for n in names}:
            out[key(club, r["player"])] = float(r["price"])
        else:
            pending.append((club, r))
    for club, r in pending:
        same = [
            n for n in at_club.get(club, set())
            if _surname(n) == _surname(r["player"]) and key(club, n) not in out
        ]  # fmt: skip
        out.setdefault(key(club, same[0] if len(same) == 1 else r["player"]), float(r["price"]))
    return out


def round_of_capture(captured_at: str, games: dict[str, dict]) -> int | None:
    """The round a price list captured at ``captured_at`` is valid for: the
    first round not finished by that day (prices change between rounds)."""
    day = captured_at[:10]
    last: dict[int, str] = {}
    for g in games.values():
        d = str(g.get("localDate", ""))[:10]
        last[int(g["round"])] = max(last.get(int(g["round"]), d), d)
    open_rounds = [r for r, d in last.items() if d >= day]
    return min(open_rounds) if open_rounds else None
