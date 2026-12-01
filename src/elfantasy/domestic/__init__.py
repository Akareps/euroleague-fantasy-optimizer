"""Domestic-league player data: Spain (ACB), Israel (Winner League), Lithuania (LKL).

Collection is separate from the EuroLeague data and from the betting-odds
``domestic`` collector of ``season archive``: responses are cached with their
provenance under ``<data dir>/cache/seasons/<season>/domestic/``, normalised
into domestic game, player-line and source-status tables, and matched to
EuroLeague players through a crosswalk. Nothing here feeds the production
model; the opt-in ``domestic-v1`` experiment reads it.
"""
