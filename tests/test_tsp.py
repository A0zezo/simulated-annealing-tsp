import math
import random

import pytest

from anneal import brute_force_tour, nearest_neighbour, simulated_annealing, tour_length


def cities(n=8, seed=0):
    rng = random.Random(seed)
    return [(rng.uniform(0, 100), rng.uniform(0, 100)) for _ in range(n)]


def test_tour_length_of_a_square():
    square = [(0, 0), (1, 0), (1, 1), (0, 1)]
    assert tour_length(square, [0, 1, 2, 3]) == pytest.approx(4.0)
    assert tour_length(square, [0, 2, 1, 3]) > 4.0


def test_tour_must_be_a_permutation():
    square = [(0, 0), (1, 0), (1, 1), (0, 1)]
    with pytest.raises(ValueError):
        tour_length(square, [0, 1, 2])
    with pytest.raises(ValueError):
        tour_length(square, [0, 0, 1, 2])


def test_nearest_neighbour_visits_every_city():
    points = cities(20)
    tour = nearest_neighbour(points)
    assert sorted(tour) == list(range(20))
    assert tour_length(points, tour) > 0


def test_annealing_returns_a_valid_tour_and_improves():
    points = cities(30, seed=1)
    tour, length, history = simulated_annealing(points, iterations=5000, seed=1)
    assert sorted(tour) == list(range(30))
    assert length == pytest.approx(tour_length(points, tour))
    assert history[-1] <= history[0]
    random_tour = list(range(30))
    assert length < tour_length(points, random_tour)


def test_annealing_is_deterministic_for_a_seed():
    points = cities(15, seed=2)
    a = simulated_annealing(points, iterations=2000, seed=3)
    b = simulated_annealing(points, iterations=2000, seed=3)
    c = simulated_annealing(points, iterations=2000, seed=4)
    assert a[0] == b[0] and a[1] == b[1]
    assert a[1] <= c[1] * 1.2


def test_annealing_gets_close_to_the_optimum_on_a_small_instance():
    points = cities(8, seed=5)
    _, optimum = brute_force_tour(points)
    _, length, _ = simulated_annealing(points, iterations=20000, seed=6,
                                       start_temperature=50.0, cooling=0.999)
    assert length >= optimum - 1e-9        # equal within floating point is fine
    assert length <= optimum * 1.10


def test_validation():
    with pytest.raises(ValueError):
        nearest_neighbour([(0, 0)])
    with pytest.raises(IndexError):
        nearest_neighbour(cities(5), start=9)
    with pytest.raises(ValueError):
        simulated_annealing(cities(5), iterations=0)
    with pytest.raises(ValueError):
        simulated_annealing(cities(5), cooling=1.5)
    with pytest.raises(ValueError):
        brute_force_tour(cities(11))
