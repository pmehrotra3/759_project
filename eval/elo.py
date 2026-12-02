# ---------------------------------------------------------------------------
# elo.py
#
# Turns match results into Elo ratings.
#
# The Elo model says: if A is rated d points above B, A's expected score
# (wins + half the draws, per game) is  1 / (1 + 10^(-d / 400)).
# So +400 points means about 91%, +200 about 76%, 0 means 50%.
#
# Given the results of many matches between several players, fit_elo() finds
# the ratings that explain those results best. Ratings only mean something
# relative to each other, so one player (the "anchor", normally the random
# player) is fixed at 0.
# ---------------------------------------------------------------------------
import math   # log and powers


def expected_score(rating_a, rating_b):
    """Score per game that the Elo model expects A to make against B."""
    return 1.0 / (1.0 + 10.0 ** ((rating_b - rating_a) / 400.0))   # the Elo formula


def fit_elo(num_players, results, anchor=0, iterations=20000, tolerance=1e-7):
    """Find the ratings that best explain a list of match results.

    results: list of (a, b, score_a, games): players a and b played 'games' games
             and a scored 'score_a' points in total (a win = 1, a draw = 0.5).
    anchor : the player whose rating is fixed at 0.
    Returns a list with one rating per player.
    A player who won (or lost) every single game has no finite best rating, so
    half a win and half a loss against each opponent are added for every pair;
    this keeps such ratings large but finite.
    """
    # The small correction described above: half a win and half a loss per pair
    pairs = [(a, b, score + 0.5, games + 1.0) for a, b, score, games in results]
    ratings = [0.0] * num_players                                    # start with everyone equal
    # Turns rating points into the units the maths uses
    scale = math.log(10.0) / 400.0

    # Improve the ratings step by step (Newton's method, one player at a time)
    for _ in range(iterations):
        biggest_change = 0.0                                         # how much the ratings moved in this pass

        for p in range(num_players):                                 # adjust one player at a time
            if p == anchor:                                          # the anchor stays at 0
                continue                                             # skip it

            actual = 0.0                                             # points this player really scored
            expected = 0.0                                           # points the model expects
            # How sensitive "expected" is to this player's rating
            spread = 0.0

            for a, b, score, games in pairs:                         # look at every match this player was in
                if a != p and b != p:                                # not involved
                    continue                                         # skip it

                if a == p:                                           # this player is 'a' in the match
                    other = b                                        # so the opponent is 'b'
                    mine = score                                     # and the points are a's score
                else:                                                # this player is 'b'
                    other = a                                        # so the opponent is 'a'
                    mine = games - score                             # b's points are what a did not win

                e = expected_score(ratings[p], ratings[other])       # expected score per game
                actual += mine                                       # add up the real points
                expected += games * e                                # add up the expected points
                # How fast "expected" changes with the rating
                spread += games * e * (1.0 - e)

            if spread == 0.0:                                        # the player has not played anyone
                continue                                             # leave it at 0

            # The rating change that would close the gap
            change = (actual - expected) / (spread * scale)
            change = max(-200.0, min(200.0, change))                 # never jump more than 200 points at once
            ratings[p] += change                                     # apply it
            biggest_change = max(biggest_change, abs(change))        # remember the largest move

        if biggest_change < tolerance:                               # nothing moved any more
            break                                                    # the ratings have settled

    return ratings                                                   # one rating per player


def _self_test():
    """Check fit_elo on results generated from known ratings."""
    true = [0.0, 150.0, 400.0, 620.0]                                # the ratings we pretend the players have
    results = []                                                     # the "matches"

    for a in range(4):                                               # every pair of players
        for b in range(a + 1, 4):                                    # (each pair once)
            games = 100000                                           # so many games that luck plays no part
            # Record exactly the score the model expects for these two ratings
            results.append((a, b, games * expected_score(true[a], true[b]), games))

    fitted = fit_elo(4, results)                                     # recover the ratings from the results
    worst = max(abs(f - t) for f, t in zip(fitted, true))            # the largest error
    print("true   :", [round(t, 1) for t in true])                   # show what went in
    print("fitted :", [round(f, 1) for f in fitted])                 # show what came out
    assert worst < 1.0, "fit_elo did not recover the ratings"        # must agree to within one point
    assert abs(expected_score(400, 0) - 10 / 11) < 1e-9              # +400 points means a 10:1 expected score

    shutout = fit_elo(2, [(1, 0, 50, 50)])                           # one player won all 50 games
    # Thanks to the half-win correction the rating is large but finite
    assert 400 < shutout[1] < 2000, "a shutout must give a large but finite rating"
    print("shutout:", round(shutout[1], 1))                          # show it
    print("ALL CHECKS PASSED")                                       # reached only if nothing failed


if __name__ == "__main__":   # only when run as a program, not when imported
    _self_test()             # run the checks
