# Elo ratings from match results.
#
# Expected score of A against B is 1 / (1 + 10^((R_B - R_A) / 400)): +400 is
# about 91%, +200 about 76%. fit_elo() finds the ratings that best explain a
# set of results, with one anchor player (normally random) fixed at 0.
import math


def expected_score(rating_a, rating_b):
    """Score per game that the Elo model expects A to make against B."""
    return 1.0 / (1.0 + 10.0 ** ((rating_b - rating_a) / 400.0))


def fit_elo(num_players, results, anchor=0, iterations=20000, tolerance=1e-7):
    """Ratings that best explain a list of match results.

    results: (a, b, score_a, games) per pairing; a win counts 1, a draw 0.5.
    anchor : the player fixed at 0. Returns one rating per player.
    """
    # Half a win and half a loss per pair keeps a shutout's rating finite.
    pairs = [(a, b, score + 0.5, games + 1.0) for a, b, score, games in results]
    ratings = [0.0] * num_players
    # Rating points -> natural-log units.
    scale = math.log(10.0) / 400.0

    # Newton's method, one player at a time, until nothing moves.
    for _ in range(iterations):
        biggest_change = 0.0

        for p in range(num_players):
            if p == anchor:
                continue

            actual = 0.0
            expected = 0.0
            spread = 0.0

            for a, b, score, games in pairs:
                if a != p and b != p:
                    continue

                if a == p:
                    other = b
                    mine = score
                else:
                    other = a
                    mine = games - score

                e = expected_score(ratings[p], ratings[other])
                actual += mine
                expected += games * e
                spread += games * e * (1.0 - e)

            if spread == 0.0:
                continue

            change = (actual - expected) / (spread * scale)
            # Never jump more than 200 points in one step.
            change = max(-200.0, min(200.0, change))
            ratings[p] += change
            biggest_change = max(biggest_change, abs(change))

        if biggest_change < tolerance:
            break

    return ratings


def _self_test():
    """fit_elo must recover known ratings from the scores they imply."""
    true = [0.0, 150.0, 400.0, 620.0]
    results = []

    for a in range(4):
        for b in range(a + 1, 4):
            games = 100000
            results.append((a, b, games * expected_score(true[a], true[b]), games))

    fitted = fit_elo(4, results)
    worst = max(abs(f - t) for f, t in zip(fitted, true))
    print("true   :", [round(t, 1) for t in true])
    print("fitted :", [round(f, 1) for f in fitted])
    assert worst < 1.0, "fit_elo did not recover the ratings"
    assert abs(expected_score(400, 0) - 10 / 11) < 1e-9

    # A shutout must give a large but finite rating.
    shutout = fit_elo(2, [(1, 0, 50, 50)])
    assert 400 < shutout[1] < 2000, "a shutout must give a large but finite rating"
    print("shutout:", round(shutout[1], 1))
    print("ALL CHECKS PASSED")


if __name__ == "__main__":
    _self_test()
