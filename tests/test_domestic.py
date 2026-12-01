"""Domestic player data: parsers on small fixtures shaped like the real feeds
(values made up), checks, the response store, collection and identity."""

from __future__ import annotations

import json
from datetime import date

import pytest
import requests

from elfantasy.domestic import collect as C
from elfantasy.domestic import identity as I
from elfantasy.domestic import providers as P
from elfantasy.domestic.records import (
    DNP,
    FAILED,
    FINAL,
    IN_PROGRESS,
    INVALID,
    OK,
    PLAYED,
    SCHEDULED,
    UNFINISHED,
    UNKNOWN,
    DomesticGame,
    PlayerLine,
    finish,
    parse_minutes,
    validate,
)
from elfantasy.domestic.store import ResponseStore


def test_minutes_and_numbers():
    assert parse_minutes("12:30") == 12.5  # minutes:seconds, not 12.3
    assert parse_minutes("0:00") == 0.0 and parse_minutes("23") == 23.0 and parse_minutes(7) == 7.0
    assert (
        parse_minutes("") is None and parse_minutes(None) is None and parse_minutes("DNP") is None
    )


def _line(**kw):
    base = dict(provider="acb", competition="x", season=2027, game_id="1", team_id="9", team_name="T",
                club="MAD", player_ns="acb:licence", player_id="p1", name="A B", minutes=20.0,
                minutes_precision="seconds", starter=True, participation=PLAYED)  # fmt: skip
    base.update(kw)
    return PlayerLine(**base)


def test_pir_only_from_every_component():
    full = dict(pts=12, reb=5, ast=3, stl=1, blk=1, fd=4, fgm2=3, fga2=6, fgm3=2, fga3=4, ftm=0, fta=1,
                tov=2, blk_against=1, pf=3)  # fmt: skip
    ln = finish(_line(**full))
    # 12+5+3+1+1+4 - 3 - 2 - 1 - 2 - 1 - 3
    assert ln.pir_complete and ln.pir == 14
    partial = finish(_line(**{**full, "fd": None}))
    assert partial.pir is None and not partial.pir_complete  # never a guessed zero


# ---------------------------------------------------------------------------- ACB
def _acb_team(club, edition=91, name="Real Madrid"):
    return {"id": 4476, "competitionId": 1, "editionId": edition, "clubId": club, "fullName": name}


def _acb_matches(edition=91):
    return json.dumps({"matches": [
        {"id": 105383, "matchStatus": "FINALIZED", "homeScore": 89, "awayScore": 87,
         "startDateTime": "2026-10-04T22:30:00Z", "delayedStartDateTime": None,
         "homeTeam": _acb_team(9, edition), "awayTeam": _acb_team(14, edition, "Unicaja")},
        {"id": 105461, "matchStatus": "NOT_STARTED", "homeScore": None, "awayScore": None,
         "startDateTime": "2026-12-06T11:30:00Z", "homeTeam": _acb_team(9, edition),
         "awayTeam": _acb_team(22, edition, "MoraBanc Andorra")}]})  # fmt: skip


def test_acb_schedule():
    final, later = P.parse_acb_matches(_acb_matches(), 2027, "9")
    assert (final.status, later.status) == (FINAL, SCHEDULED)
    assert final.local_date == "2026-10-05"  # 22:30 UTC is past midnight in Madrid
    assert (final.home_club, final.away_club, final.clubs()) == ("MAD", None, ["MAD"])
    with pytest.raises(P.WrongSeason):  # a successful answer about another season
        P.parse_acb_matches(_acb_matches(edition=90), 2027, "9")


def _acb_player(pid, play, pts=6, started=True):
    return {"player": {"id": pid, "nickname": f"Player {pid}", "firstName": "First", "lastName": f"L{pid}",
                       "editionId": 91},
            "playTime": play, "isStarted": started, "points": pts, "twoPointersMade": pts // 2,
            "twoPointersAttempted": pts // 2 + 1, "threePointersMade": 0, "threePointersAttempted": 1,
            "freeThrowsMade": 0, "freeThrowsAttempted": 0, "offRebounds": 1, "defRebounds": 2,
            "totalRebounds": 3, "assists": 1, "steals": 0, "turnovers": 1, "blocks": 0,
            "receivedBlocks": 0, "personalFouls": 2, "foulsDrawn": 1, "rating": 5}  # fmt: skip


def _acb_box(finished=True, edition=91):
    whole = {
        "quarter": 0,
        "stats": {"players": [_acb_player(1, "25:30"), _acb_player(2, "00:00", 0, False)]},
    }
    q1 = {"quarter": 1, "stats": {"players": [_acb_player(1, "10:00", 4)]}}
    q5 = {"quarter": 5, "stats": {"players": []}}  # an overtime period
    return json.dumps({"matchFinished": finished, "teamBoxscores": [
        {"team": _acb_team(9, edition), "statsByPeriods": [whole, q1, q5]},
        {"team": _acb_team(14, edition, "Unicaja"), "statsByPeriods": [whole]}]})  # fmt: skip


def test_acb_box_whole_game_only():
    g = P.parse_acb_matches(_acb_matches(), 2027, "9")[0]
    lines = P.parse_acb_box(_acb_box(), g)
    mad = [ln for ln in lines if ln.club == "MAD"]
    assert len(lines) == 4 and len(mad) == 2  # quarter rows never added to the game rows
    played, dnp = mad
    assert (played.minutes, played.pts, played.participation) == (25.5, 6, PLAYED)
    assert dnp.participation == DNP and dnp.minutes == 0
    assert g.overtime == 1
    with pytest.raises(P.Unfinished):
        P.parse_acb_box(_acb_box(finished=False), g)
    with pytest.raises(P.WrongSeason):
        P.parse_acb_box(_acb_box(edition=90), g)


# ------------------------------------------------------------------------- Israel
def _ibba_teams(year="2027"):
    return json.dumps({"teams": [{"TeamUID": "10", "team_year_id": "2111", "year_id": year,
                                  "teamEng": "Maccabi Rapyd Tel Aviv"},
                                 {"TeamUID": "1", "team_year_id": "2121", "year_id": year,
                                  "teamEng": "Hapoel Galil Elion"}]})  # fmt: skip


def _ibba_games():
    def g(gid, day, s1, s2):
        return {"game_id": gid, "game_date_txt": day, "year_id": "2027", "team1": "2111", "team2": "2121",
                "team1_name_eng": "Maccabi", "team2_name_eng": "Galil", "score_team1": s1,
                "score_team2": s2, "TimeOfGame": "20:15", "total_ot": "0"}  # fmt: skip

    return json.dumps({"games": [g("1", "10/10/2026", "120", "93"), g("2", "05/12/2026", "0", "0"),
                                 g("3", "20/11/2026", "0", "0")]})  # fmt: skip


def _ibba_row(pid, minutes, team="2111", **kw):
    row = {"player_year_id": pid, "jersy": "5", "team_id": team, "game_id": "1", "year_id": "2027",
           "starter": "1", "minutes": minutes, "pts": "7", "p21": "2", "p22": "4", "p31": "1", "p32": "3",
           "p11": "0", "p12": "0", "offensive_reb": "1", "defensive_reb": "3", "total_reb": "4",
           "fouls_against": "2", "fouls_for": "3", "steals": "1", "tournovers": "2", "assists": "2",
           "blocks_for": "0", "block_against": "1", "VAL": "6"}  # fmt: skip
    row.update(kw)
    return row


def test_israel_schedule_and_box():
    teams = P.parse_ibba_teams(_ibba_teams(), 2027)
    games = P.parse_ibba_games(_ibba_games(), 2027, teams, today=date(2026, 12, 1))
    assert [g.status for g in games] == [FINAL, SCHEDULED, UNKNOWN]  # 0-0 in the past: not a result
    g = games[0]
    assert (g.home_club, g.home_score, g.overtime, g.local_date) == ("TEL", 120, 0, "2026-10-10")
    box = json.dumps({"boxscore": [_ibba_row("25996", "31"), _ibba_row("25997", "0"),
                                   _ibba_row("0", "0", jersy="_TEAM"), _ibba_row("0", "200", jersy="TOTAL")]})  # fmt: skip
    lines = P.parse_ibba_box(box, g, {"25996": "Gabriel &quot;Iffe&quot; Lundberg"}, teams)
    assert len(lines) == 2  # team and total rows are not players
    first = lines[0]
    assert (first.minutes, first.minutes_precision, first.club) == (31.0, "whole", "TEL")
    assert (first.pf, first.fd) == (3, 2)  # fouls_for = committed, fouls_against = drawn
    assert first.pir == first.source_eff == 6  # VAL is EuroLeague PIR on this feed
    assert lines[1].participation == DNP
    with pytest.raises(P.WrongSeason):
        P.parse_ibba_teams(_ibba_teams("2026"), 2027)


# ---------------------------------------------------------------------- Lithuania
def _lkl_page(day="2026 m. Lapkričio 15 d., 19:10", finished=True):
    info = ('<game-info-component game-status="Pasibaigė" game-id="11616" :teams-info="'
            '{&quot;home&quot;:{&quot;id&quot;:3,&quot;name&quot;:&quot;Žalgiris&quot;},'
            '&quot;away&quot;:{&quot;id&quot;:41,&quot;name&quot;:&quot;Hipocredit&quot;}}">')  # fmt: skip
    return f"<title>Žalgiris - Hipocredit - LKL.LT</title><div>{day} <span>·</span> Arena</div>" + (
        info if finished else ""
    )


def test_lkl_pages():
    g = P.parse_lkl_page(_lkl_page(), "11616", 2027, {})
    assert (g.local_date, g.status, g.home_club, g.away_id) == ("2026-11-15", FINAL, "ZAL", "41")
    later = P.parse_lkl_page(_lkl_page("2026 m. Gruodžio 12 d., 19:10", finished=False), "11640", 2027,
                             {"Žalgiris": "3", "Hipocredit": "41"})  # fmt: skip
    assert (later.status, later.home_club) == (SCHEDULED, "ZAL")  # teams from the title
    with pytest.raises(P.WrongSeason):  # last season's playoffs
        P.parse_lkl_page(_lkl_page("2026 m. Gegužės 28 d., 18:50"), "11560", 2027, {})


def test_lkl_box_nested_values():
    g = P.parse_lkl_page(_lkl_page(), "11616", 2027, {})
    player = {"name": {"value": "A. Gudaitis"}, "slug": "arturas-gudaitis", "time": {"value": "13:53"},
              "points": {"value": 8}, "fg2": {"value": "2/5"}, "fg3": {"value": "0/0"}, "ft": {"value": "4/8"},
              "total_rebounds": {"value": 2}, "offensive_rebounds": {"value": 1},
              "defensive_rebounds": {"value": 1}, "assists": {"value": 1}, "steals": {"value": 0},
              "turnovers": {"value": 2}, "blocks": {"value": 0}, "blocks_received": {"value": 0},
              "fouls": {"value": 3}, "fouls_on": {"value": 4}, "efficiency": {"value": 3},
              "is_starter": True}  # fmt: skip
    body = json.dumps({"gameStatistics": {"3": {"points": 96, "seconds_played": 13500},
                                          "41": {"points": 79, "seconds_played": 13500}},
                       "boxscore": {"home": {"players": [player]}, "away": {"players": []}}})  # fmt: skip
    (ln,) = P.parse_lkl_box(body, g)
    assert (ln.name, ln.player_id, ln.fgm2, ln.fga2, ln.ftm, ln.fta) == ("Arturas Gudaitis", "arturas-gudaitis",
                                                                       2, 5, 4, 8)  # fmt: skip
    assert ln.minutes == pytest.approx(13 + 53 / 60) and ln.pir == ln.source_eff == 3
    assert (g.home_score, g.away_score, g.overtime) == (96, 79, 1)
    with pytest.raises(P.Unfinished):
        P.parse_lkl_box(json.dumps({"gameStatistics": {}, "boxscore": {}}), g)


# ------------------------------------------------------------------------- checks
def test_validation_flags_bad_boxes():
    g = DomesticGame("acb", "x", 2027, "1", "2026-10-05", None, "Europe/Madrid", FINAL, "9", "14", "RM", "UNI",
                     home_score=10, away_score=4, overtime=0)  # fmt: skip

    def row(pid, team, mins, pts, fgm2=None):
        return _line(player_id=pid, team_id=team, minutes=mins, pts=pts,
                     fgm2=pts // 2 if fgm2 is None else fgm2, fgm3=0, ftm=pts % 2)  # fmt: skip

    good = [row(str(i), "9", 40.0, 2) for i in range(5)] + [
        row(f"u{i}", "14", 40.0, 0) for i in range(4)
    ]
    good.append(row("u4", "14", 40.0, 4))
    assert validate(g, good) == []
    bad = good + [good[0]]
    bad[1] = row("1", "9", 40.0, 2, fgm2=3)
    issues = " | ".join(validate(g, bad))
    assert "duplicate" in issues and "does not add up" in issues and "final score" in issues


# -------------------------------------------------------------------------- store
def test_store_keeps_revisions(tmp_path):
    store = ResponseStore(tmp_path)
    r1, changed1 = store.save("acb", "box", "1", "https://x", '{"a": 1}', season=2027, game_id="1")
    r2, changed2 = store.save("acb", "box", "1", "https://x", '{"a": 1}', season=2027, game_id="1")
    r3, changed3 = store.save("acb", "box", "1", "https://x", '{"a": 2}', season=2027, game_id="1")
    assert (changed1, changed2, changed3) == (True, False, True)
    assert r2["path"] == r1["path"] and r3["revision"] == 2 != r1["revision"]
    assert len(list((tmp_path / "raw" / "acb" / "box").rglob("*.gz"))) == 2  # both revisions kept
    assert store.latest("acb", "box", "1")[1] == '{"a": 2}'
    assert len(store.records()) == 3 and all(r["sha256"] for r in store.records())


# --------------------------------------------------------------------- collection
class _Fake:
    def __init__(self, name, net, games, fail=None):
        self.name, self.net, self.games, self.fail = name, net, games, fail

    def discover(self):
        if self.fail:
            raise self.fail
        self.net.get(self.name, "schedule", "all", "https://example/schedule")
        return self.games

    def box(self, g):
        body = self.net.get(
            self.name, "box", g.game_id, f"https://example/{g.game_id}", game_id=g.game_id
        )
        if body == "unfinished":
            raise P.Unfinished("not final")
        if body == "fail":
            raise requests.ConnectionError("dropped")
        if body == "bad":  # one player, one minute: an incomplete box score
            return [_line(provider=self.name, game_id=g.game_id, team_id=g.home_id, pts=None, minutes=1.0,
                          player_id=f"{g.game_id}-p")]  # fmt: skip
        return [_line(provider=self.name, game_id=g.game_id, team_id=team, pts=None, minutes=40.0,
                      player_id=f"{g.game_id}-{team}-{i}")
                for team in (g.home_id, g.away_id) for i in range(5)]  # fmt: skip


class _Fetch:
    def __init__(self, bodies):
        self.bodies, self.calls = bodies, []

    def get(self, url, **headers):
        self.calls.append(url)
        return self.bodies.get(url.rsplit("/", 1)[-1], "{}")


def _game(gid, status=FINAL, day="2026-11-20"):
    return DomesticGame("ibba", "Winner League", 2027, gid, day, None, "Asia/Jerusalem", status, "2111", "2121",
                        "Maccabi", "Galil", home_club="TEL")  # fmt: skip


def test_collection_outcomes_and_isolation(tmp_path, monkeypatch):
    store = ResponseStore(tmp_path)
    fetch = _Fetch({"2": "unfinished", "3": "fail", "5": "bad"})
    games = [_game("1"), _game("2"), _game("3"), _game("4", SCHEDULED, "2026-12-20"), _game("5")]

    def providers(net, store_, season, key, today):
        return [
            _Fake("acb", net, [], fail=requests.ConnectionError("down")),
            _Fake("ibba", net, games),
        ]

    monkeypatch.setattr(C, "_providers", providers)
    reports = C.collect(store, 2027, "k", fetch=fetch, today=date(2026, 12, 1), log=lambda m: None)
    by = {r.provider: r for r in reports}
    assert by["acb"].error and by["ibba"].games == 5  # one provider failing does not stop the next
    last = store.last_status()
    assert last[("ibba", "box", "1")]["outcome"] == OK
    assert last[("ibba", "box", "2")]["outcome"] == UNFINISHED  # not a DNP, not a failure
    assert last[("ibba", "box", "3")]["outcome"] == FAILED
    assert last[("ibba", "box", "5")]["outcome"] == INVALID  # fails the checks: quarantined
    assert ("ibba", "box", "4") not in last  # scheduled: nothing asked
    # A settled final is not downloaded again; the failed and the invalid ones are retried.
    fetch.calls.clear()
    C.collect(store, 2027, "k", fetch=fetch, today=date(2026, 12, 9), log=lambda m: None)
    asked = [u for u in fetch.calls if "/schedule" not in u]
    assert "https://example/1" not in asked
    assert "https://example/3" in asked and "https://example/5" in asked
    # The tables keep the quarantined box's game, marked, and none of its rows.
    # (the fake caches the dropped connection's body: leave game 3 out of the rebuild)
    kept = [g for g in games if g.game_id != "3"]
    monkeypatch.setattr(C, "_providers", lambda net, *a: [_Fake("ibba", net, kept)])
    C.build_tables(store, 2027, "k", today=date(2026, 12, 9))
    rows = {g["game_id"]: g for g in C.read_table(tmp_path, "games")}
    assert rows["1"]["box"] == "ok" and rows["5"]["box"] == "invalid" and rows["5"]["issues"]
    used = {ln["game_id"] for ln in C.read_table(tmp_path, "player_lines")}
    assert used == {"1"}  # game 5 is quarantined
    assert {ln["game_id"] for ln in C.read_table(tmp_path, "quarantined_lines")} == {"5"}


# ----------------------------------------------------------------------- identity
def _pool():
    return [
        {"name": "Mario Hezonja", "club": "MAD", "pos": "F", "code": "A1"},
        {"name": "Alberto Abalde", "club": "MAD", "pos": "F", "code": "A2"},
        {"name": "Guerschon Yabusele", "club": "MAD", "pos": "F", "code": "A3"},
        {"name": "Kenan Kamenjas", "club": "BAS", "pos": "C", "code": "K1",
         "registrations": [{"club": "DUB", "from": "2026-08-12", "until": "2026-09-17"},
                           {"club": "BAS", "from": "2026-11-13", "until": None}]},
        {"name": "Luka Jones", "club": "TEL", "pos": "G", "code": "J1"},
        {"name": "TJ Leaf", "club": "TEL", "pos": "F", "code": "L1"},
        {"name": "William Rayman", "club": "TEL", "pos": "F", "code": "R1"},
        {"name": "Olivier Nkamboua", "api_name": "NKAMHOUA, OLIVIER", "club": "BAR", "pos": "F", "code": "N1"},
        {"name": "Marcus Jones", "club": "TEL", "pos": "G", "code": "J2"},
    ]  # fmt: skip


def _dl(provider, pid, name, club, day, **extra):
    return {"provider": provider, "player_ns": f"{provider}:x", "player_id": pid, "name": name, "club": club,
            "local_date": day, "extra": extra}  # fmt: skip


def test_identity_matching():
    lines = [
        _dl("acb", "1", "Mario Hezonja", "MAD", "2026-11-01"),
        _dl(
            "acb",
            "2",
            "A. Abalde",
            "MAD",
            "2026-11-01",
            first_name="Alberto",
            last_name="Abalde Díaz",
        ),
        _dl("acb", "3", "Kenan Kamenjas", "BAS", "2026-10-01"),  # before he joined Baskonia
        _dl("acb", "4", "Kenan Kamenjas", "BAS", "2026-11-22"),
        _dl("ibba", "9", "Jones", "TEL", "2026-11-01"),  # a bare surname: two Joneses
        _dl("ibba", "10", 'Gabriel "Iffe" Lundberg', "TEL", "2026-11-01"),  # not in the pool
        _dl("acb", "5", "Guerschon Yabusele", "MAD", "2026-11-01"),
    ]
    cw = I.build_crosswalk(lines, _pool(), {"acb:5": {"el_code": None, "note": "reviewed: reject"}})
    p = cw["players"]
    assert (p["acb:1"]["method"], p["acb:1"]["el_code"]) == ("exact", "A1")
    assert (p["acb:2"]["method"], p["acb:2"]["el_code"]) == ("strong", "A2")
    assert p["acb:3"]["el_code"] is None  # minutes elsewhere are not his Baskonia role
    assert p["acb:4"]["el_code"] == "K1"
    assert p["ibba:9"]["el_code"] is None and p["ibba:9"]["method"] in ("ambiguous", "none")
    assert p["ibba:10"]["method"] == "none"
    assert (p["acb:5"]["method"], p["acb:5"]["el_code"]) == ("reviewed", None)


def test_identity_dots_nicknames_and_registered_names():
    lines = [
        _dl("ibba", "1", "T.J Leaf", "TEL", "2026-11-01"),
        _dl("ibba", "2", "Will Rayman", "TEL", "2026-11-01"),  # William on the EuroLeague roster
        _dl("acb", "3", "Olivier Nkamhoua", "BAR", "2026-11-01"),  # the price list wrote Nkamboua
    ]
    p = I.build_crosswalk(lines, _pool(), {})["players"]
    assert [p[k]["el_code"] for k in ("ibba:1", "ibba:2", "acb:3")] == ["L1", "R1", "N1"]


# --------------------------------------------------------------------- experiment
def _ev_inputs():
    from elfantasy.season.inputs import key

    def g(gid, day, club="MAD", box="ok", retrieved="2026-12-01T00:00:00+00:00"):
        return {
            "provider": "acb",
            "game_id": gid,
            "local_date": day,
            "tipoff_utc": f"{day}T18:00:00+00:00",
            "home_club": club,
            "away_club": None,
            "status": "final",
            "box": box,
            "box_retrieved_at": retrieved,
        }

    games = [
        g("g1", "2026-11-15"),
        g("g2", "2026-11-22"),
        g("g3", "2026-11-25"),
        g("g4", "2026-11-21", "BAR", "missing"),
    ]

    def ln(gid, pid, part, mins, club="MAD"):
        return {
            "provider": "acb",
            "game_id": gid,
            "club": club,
            "player_id": pid,
            "name": pid,
            "minutes": mins,
            "starter": True,
            "participation": part,
            "local_date": "x",
            "tipoff_utc": None,
            "box_retrieved_at": "2026-12-01T00:00:00+00:00",
        }

    lines = [
        ln("g1", "a", "played", 30.0),
        ln("g2", "a", "played", 28.0),
        ln("g2", "b", "dnp", 0.0),
        ln("g2", "d", "played", 12.0),
        ln("g2", "z", "played", 9.0),
        ln("g3", "c", "played", 35.0),
    ]
    for x in lines:  # each row carries its game's time, as the tables do
        gm = next(gm for gm in games if gm["game_id"] == x["game_id"])
        x.update(local_date=gm["local_date"], tipoff_utc=gm["tipoff_utc"])
    xw = {
        "players": {f"acb:{p}": {"el_code": p.upper(), "method": "exact"} for p in "abcd"}
    }  # z: unmatched
    proj = {
        "players": [
            {
                "code": c,
                "name": n,
                "club": club,
                "proj": {
                    "14": {
                        "play": 0.97,
                        "min": 20.0,
                        "ev": 10.0,
                        "if_plays": 10.3,
                        "date": "2026-11-25T17:00:00",
                    }
                },
            }
            for c, n, club in (
                ("A", "Al", "MAD"),
                ("B", "Bo", "MAD"),
                ("C", "Cy", "MAD"),
                ("D", "Dee Doubt", "MAD"),
                ("E", "Ed", "BAR"),
            )
        ]
    }
    avail = {key("MAD", "Dee Doubt"): (0.5, 0.8, 0.9)}
    return games, lines, xw, proj, avail


def _ev_pool(**late):
    """EuroLeague players of the evidence fixture; ``late``: code -> registered-from date."""
    clubs = {"A": "MAD", "B": "MAD", "C": "MAD", "D": "MAD", "E": "BAR"}
    return [{"code": c, "name": c, "club": club, "pos": "G",
             "registrations": [{"club": club, "from": late.get(c, "2026-08-01"), "until": None}]}
            for c, club in clubs.items()]  # fmt: skip


EL_TIPS = {"MAD": "2026-11-25T17:00:00+00:00", "BAR": "2026-11-25T19:00:00+00:00"}


def test_evidence_respects_the_cutoff_and_failed_feeds():
    from datetime import datetime, timezone

    from elfantasy.experiments import domestic as X

    games, lines, xw, proj, avail = _ev_inputs()
    cfg = X.DomesticSettings()
    ev = X.build_evidence(14, datetime(2026, 11, 24, 17, tzinfo=timezone.utc), games, lines, xw, cfg,
                          pool=_ev_pool(), el_tipoffs=EL_TIPS)  # fmt: skip
    assert [g["game_id"] for g in ev["games"]] == ["g1", "g2"]  # g3 is after the cutoff
    assert ev["set_aside"]["games_after_cutoff"] == 1
    assert [g["game_id"] for g in ev["set_aside"]["games_without_box"]] == ["g4"]
    assert [u["player_id"] for u in ev["set_aside"]["unmatched_rows"]] == ["z"]
    assert ev["label"] == "retrospective"  # downloaded after the cutoff
    sig = X.signals(ev, avail, proj, 14, cfg)
    assert {c: s["class"] for c, s in sig.items()} == {
        "A": "healthy_played",
        "B": "healthy_dnp",
        "C": "healthy_absent",
        "D": "doubt_played",
        "E": None,  # Barcelona's box score is missing: no evidence, never a zero-minute game
    }
    assert (
        sig["A"]["last_minutes"] == 28.0 and sig["A"]["workload_minutes"] == 28.0
    )  # within 72 hours
    assert sig["C"]["observations"] == []  # his 35 minutes came after the cutoff


def test_fit_shrinks_class_rates_and_needs_enough_players():
    from elfantasy.experiments import domestic as X

    cfg = X.DomesticSettings(prior_n=8.0, min_class_n=3)

    def row(cls, played):
        return {
            "class": cls,
            "base_play": 0.97,
            "played": played,
            "dressed": played,
            "base_min": 20.0,
            "actual_min": 25.0 if played else 0.0,
            "last_minutes": 30.0,
            "workload_minutes": 0.0,
            "locked": False,
        }

    f = X.fit(
        [row("healthy_absent", p) for p in (True, False, False, False)]
        + [row("healthy_dnp", True)] * 2,
        cfg,
    )
    assert f.classes["healthy_absent"]["shift"] == pytest.approx((4 * 0.25 + 8 * 0.97) / 12 - 0.97)
    assert f.classes["healthy_dnp"]["shift"] == 0.0  # two players: not enough to move anyone
    assert 0 < f.role_slope < 0.5  # 10 more domestic minutes, 5 more EuroLeague minutes, shrunk


def test_projection_needs_an_explicit_snapshot():
    from typer.testing import CliRunner

    from elfantasy.cli import app

    out = CliRunner().invoke(app, ["experiment", "domestic", "project", "--round", "14"])
    assert out.exit_code == 1 and "evidence" in out.output


# ------------------------------------------------------------ review 1 December
def _evidence(cutoff, **kw):
    from datetime import datetime, timezone

    from elfantasy.experiments import domestic as X

    games, lines, xw, proj, avail = _ev_inputs()
    t = datetime.fromisoformat(cutoff).replace(tzinfo=timezone.utc)
    args = {"pool": _ev_pool(), "el_tipoffs": EL_TIPS, **kw}
    return X.build_evidence(14, t, games, lines, xw, X.DomesticSettings(), **args), proj


def test_a_player_listed_out_is_never_moved():
    from elfantasy.experiments import domestic as X
    from elfantasy.season.inputs import key

    cfg = X.DomesticSettings()
    ev, proj = _evidence("2026-11-24T17:00:00")
    for p in proj["players"]:
        if p["code"] in ("A", "C"):
            p["proj"]["14"]["play"] = 0.0
    # A played two days ago (a doubt_played case if he were doubtful), C was not in the game.
    avail = {key("MAD", "Al"): (0.0, 0.5, 0.9), key("MAD", "Cy"): (0.0, 0.0, 0.5)}
    sig = X.signals(ev, avail, proj, 14, cfg)
    assert (
        sig["A"]["class"] is None and sig["C"]["class"] is None
    )  # no class: never fitted or moved
    assert sig["A"]["conflict"]["played_on"] == "2026-11-22" and sig["C"]["conflict"] is None
    assert [c["code"] for c in X.conflicts(sig)] == ["A"]  # reported, not acted on
    lift = {f"{c}|{t}": {"shift": 0.2} for c in X.CLASSES for t in ("deep", "fringe", "rotation")}
    groups = ("out|rotation", "out|fringe", "out|deep", "healthy|rotation", "doubtful|rotation")
    patched, changes = X.shifted_availability(
        avail, proj, 14, settings=cfg, calibration={g: {"shift": 0.2} for g in groups},
        the_fit=X.Fit(classes=lift), sig=sig, clubs={"MAD"},
    )  # fmt: skip
    assert patched[key("MAD", "Al")][0] == 0.0 and patched[key("MAD", "Cy")][0] == 0.0
    assert {c["code"] for c in changes} == {"B", "D"}  # the healthy and the doubtful move


def test_israel_live_scores_are_not_results():
    from datetime import datetime, timezone

    teams = P.parse_ibba_teams(_ibba_teams(), 2027)

    def feed(day, clock, s1="21", s2="19"):
        return json.dumps({"games": [{"game_id": "9", "game_date_txt": day, "year_id": "2027", "team1": "2111",
                                      "team2": "2121", "score_team1": s1, "score_team2": s2,
                                      "TimeOfGame": clock}]})  # fmt: skip

    def status(body, now):
        return P.parse_ibba_games(body, 2027, teams, now)[0].status

    live = feed("01/12/2026", "19:00")  # 17:00 UTC
    assert status(live, datetime(2026, 12, 1, 18, 30, tzinfo=timezone.utc)) == IN_PROGRESS
    assert status(live, date(2026, 12, 1)) == IN_PROGRESS  # a bare date: its first moment
    assert status(live, datetime(2026, 12, 1, 20, 0, tzinfo=timezone.utc)) == FINAL  # 3 hours on
    no_clock = feed("01/12/2026", "TBD")
    assert status(no_clock, datetime(2026, 12, 1, 23, 0, tzinfo=timezone.utc)) == IN_PROGRESS
    assert status(no_clock, date(2026, 12, 2)) == FINAL  # the next day


def test_fetch_quarantines_a_box_that_fails_the_checks():
    g = DomesticGame("ibba", "Winner League", 2027, "x", "2026-11-01", None, "Asia/Jerusalem", FINAL, "A", "B",
                     "A", "B", home_score=100, away_score=90)  # fmt: skip

    class One:
        def box(self, _):
            return [
                _line(
                    provider="ibba",
                    game_id="x",
                    team_id="A",
                    minutes=1.0,
                    pts=1.0,
                    fgm2=0,
                    fgm3=0,
                    ftm=1,
                )
            ]

    outcome, detail = C._fetch_box(One(), g)
    assert outcome == INVALID and "quarantined" in detail


def _row(gid, pid, name, club, day, mins=20.0):
    return dict(_dl("acb", pid, name, club, day), game_id=gid, participation="played", minutes=mins,
                starter=True, tipoff_utc=f"{day}T16:00:00+00:00",
                box_retrieved_at="2026-11-20T00:00:00+00:00")  # fmt: skip


def _games_of(lines):
    return [{"provider": ln["provider"], "game_id": ln["game_id"], "local_date": ln["local_date"],
             "tipoff_utc": ln["tipoff_utc"], "home_club": ln["club"], "away_club": None, "status": "final",
             "box": "ok"} for ln in lines]  # fmt: skip


def test_registration_is_checked_for_every_observation():
    from datetime import datetime, timezone

    from elfantasy.experiments import domestic as X

    # The same provider id before and after his EuroLeague registration (26 October).
    pool = [{"code": "K", "name": "Keen Evans", "club": "ZAL", "pos": "G",
             "registrations": [{"club": "ZAL", "from": "2026-10-26", "until": None}]}]  # fmt: skip
    lines = [_row("g1", "keen", "Keen Evans", "ZAL", "2026-10-25"),
             _row("g2", "keen", "Keen Evans", "ZAL", "2026-10-31")]  # fmt: skip
    cw = I.build_crosswalk(lines, pool, {})
    assert cw["players"]["acb:keen"]["el_code"] == "K"  # who he is ...
    ev = X.build_evidence(9, datetime(2026, 11, 2, tzinfo=timezone.utc), _games_of(lines), lines, cw,
                          X.DomesticSettings(), pool=pool, el_tipoffs={})  # fmt: skip
    # ... is not which of his games count: the 25 October one predates his registration.
    assert [o["game_id"] for o in ev["observations"]] == ["g2"]
    assert [o["game_id"] for o in ev["set_aside"]["outside_registration"]] == ["g1"]


def test_absence_needs_a_registration_on_the_day():
    from elfantasy.experiments import domestic as X

    cfg = X.DomesticSettings()
    # C was not in Madrid's 22 November game -- but he only joined on the 23rd.
    ev, proj = _evidence("2026-11-24T17:00:00", pool=_ev_pool(C="2026-11-23"))
    sig = X.signals(ev, {}, proj, 14, cfg)
    assert sig["C"]["class"] is None and not sig["C"]["eligible_latest"]
    ev, proj = _evidence("2026-11-24T17:00:00")
    assert X.signals(ev, {}, proj, 14, cfg)["C"]["class"] == "healthy_absent"


def test_a_transfer_between_covered_clubs_counts_at_each_club_in_turn():
    from datetime import datetime, timezone

    from elfantasy.experiments import domestic as X

    pool = [{"code": "T", "name": "Tom Mover", "club": "MAD", "pos": "F",
             "registrations": [{"club": "BAS", "from": "2026-08-01", "until": "2026-11-10"},
                               {"club": "MAD", "from": "2026-11-12", "until": None}]}]  # fmt: skip
    lines = [_row("g1", "77", "Tom Mover", "BAS", "2026-11-09"),
             _row("g2", "77", "Tom Mover", "BAS", "2026-11-15"),
             _row("g3", "77", "Tom Mover", "MAD", "2026-11-16")]  # fmt: skip
    cw = I.build_crosswalk(lines, pool, {})
    assert cw["players"]["acb:77"]["el_code"] == "T" and cw["players"]["acb:77"]["clubs"] == [
        "BAS",
        "MAD",
    ]
    ev = X.build_evidence(12, datetime(2026, 11, 18, tzinfo=timezone.utc), _games_of(lines), lines, cw,
                          X.DomesticSettings(), pool=pool, el_tipoffs={})  # fmt: skip
    # Baskonia's game while he was theirs counts; theirs after he left does not; Madrid's does.
    assert [o["game_id"] for o in ev["observations"]] == ["g1", "g3"]
    assert [o["game_id"] for o in ev["set_aside"]["outside_registration"]] == ["g2"]


def test_workload_window_uses_the_euroleague_utc_tipoff():
    from elfantasy.experiments import domestic as X

    cfg = X.DomesticSettings()
    # A played 28 minutes on 22 November at 18:00 UTC; Madrid's EuroLeague game:
    ev, proj = _evidence("2026-11-24T17:00:00", el_tipoffs={"MAD": "2026-11-25T17:00:00+00:00"})
    assert X.signals(ev, {}, proj, 14, cfg)["A"]["workload_minutes"] == 28.0  # 71 hours before
    ev, proj = _evidence("2026-11-24T17:00:00", el_tipoffs={"MAD": "2026-11-25T19:00:00+00:00"})
    assert X.signals(ev, {}, proj, 14, cfg)["A"]["workload_minutes"] == 0.0  # 73 hours before
    ev, proj = _evidence("2026-11-24T17:00:00", el_tipoffs={})
    assert X.signals(ev, {}, proj, 14, cfg)["A"]["workload_minutes"] is None  # unknown, not zero


def test_an_old_snapshot_must_be_rebuilt():
    from elfantasy.experiments import domestic as X

    ev, proj = _evidence("2026-11-24T17:00:00")
    del ev["schema"]
    with pytest.raises(ValueError, match="rebuild"):
        X.signals(ev, {}, proj, 14, X.DomesticSettings())


def test_calibration_control_and_domestic_shift_on_top_of_it():
    from elfantasy.experiments import domestic as X

    cfg = X.DomesticSettings(prior_n=8.0, min_class_n=3)

    def row(group, cls, dressed, base=0.97):
        return {"group": group, "class": cls, "base_play": base, "dressed": dressed, "played": dressed,
                "base_min": 4.0, "actual_min": 0.0, "last_minutes": None, "workload_minutes": None,
                "locked": False}  # fmt: skip

    hist = ([row("healthy|deep", "healthy_absent|deep", False)] * 4
            + [row("healthy|deep", "healthy_played|deep", True)] * 4
            + [row("out|deep", None, False, base=0.0)] * 5)  # fmt: skip
    cal = X.fit_calibration(hist, cfg)
    assert cal["healthy|deep"]["shift"] == pytest.approx(8 * (0.5 - 0.97) / 16)
    assert cal["out|deep"]["shift"] == 0.0  # listed out: never moved
    plain = X.fit(hist, cfg)
    on_top = X.fit(hist, cfg, calibration=cal)
    assert on_top.relative_to == "calibration"
    ref = 0.97 + cal["healthy|deep"]["shift"]
    assert on_top.classes["healthy_absent|deep"]["shift"] == pytest.approx(4 * (0.0 - ref) / 12)
    assert plain.classes["healthy_absent|deep"]["shift"] == pytest.approx(4 * (0.0 - 0.97) / 12)
