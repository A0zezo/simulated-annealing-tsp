"""The travelling salesman problem: a greedy baseline, simulated annealing, and brute force.

Annealing proposes a 2-opt move (reverse a slice of the tour), accepts improvements always and
worse tours with probability exp(-delta / T), and cools T geometrically. The tour stays a
permutation throughout, so every intermediate answer is a valid route.
"""
from __future__ import annotations

import itertools
import math
import random

Point = tuple[float, float]


def _check_cities(cities):
    if len(cities) < 2:
        raise ValueError("need at least two cities")
    for city in cities:
        if len(city) != 2:
            raise ValueError("cities must be (x, y) pairs")


def tour_length(cities, tour) -> float:
    if len(tour) != len(cities):
        raise ValueError("a tour must visit every city once")
    if sorted(tour) != list(range(len(cities))):
        raise ValueError("a tour must be a permutation of the city indices")
    total = 0.0
    for i in range(len(tour)):
        x1, y1 = cities[tour[i]]
        x2, y2 = cities[tour[(i + 1) % len(tour)]]
        total += math.hypot(x1 - x2, y1 - y2)
    return total


def nearest_neighbour(cities, start: int = 0):
    _check_cities(cities)
    if not 0 <= start < len(cities):
        raise IndexError("start is not a city")
    remaining = set(range(len(cities)))
    tour = [start]
    remaining.remove(start)
    while remaining:
        x1, y1 = cities[tour[-1]]
        nearest = min(remaining, key=lambda city: math.hypot(x1 - cities[city][0], y1 - cities[city][1]))
        tour.append(nearest)
        remaining.remove(nearest)
    return tour


def brute_force_tour(cities):
    """Exact answer by trying every tour, so only usable for a handful of cities."""
    _check_cities(cities)
    if len(cities) > 10:
        raise ValueError("brute force is limited to 10 cities")
    best_tour, best_length = None, float("inf")
    for tour in itertools.permutations(range(1, len(cities))):
        candidate = (0,) + tour
        length = tour_length(cities, list(candidate))
        if length < best_length:
            best_tour, best_length = list(candidate), length
    return best_tour, best_length


def simulated_annealing(cities, iterations: int = 20000, start_temperature: float = 100.0,
                        cooling: float = 0.9995, seed: int = 0, initial_tour=None):
    """Returns (tour, length, history) where history is the best length after each iteration."""
    _check_cities(cities)
    if iterations < 1:
        raise ValueError("iterations must be at least 1")
    if start_temperature <= 0:
        raise ValueError("start_temperature must be positive")
    if not 0.0 < cooling < 1.0:
        raise ValueError("cooling must be between 0 and 1")
    rng = random.Random(seed)
    tour = list(initial_tour) if initial_tour is not None else list(range(len(cities)))
    if initial_tour is None:
        rng.shuffle(tour)
    if sorted(tour) != list(range(len(cities))):
        raise ValueError("initial_tour must be a permutation of the city indices")
    current = tour_length(cities, tour)
    best_tour, best_length = list(tour), current
    history = []
    temperature = start_temperature
    for _ in range(iterations):
        i, j = sorted(rng.sample(range(len(cities)), 2))
        if i == j:
            continue
        candidate = tour[:i] + tour[i:j + 1][::-1] + tour[j + 1:]
        length = tour_length(cities, candidate)
        delta = length - current
        if delta <= 0 or rng.random() < math.exp(-delta / temperature):
            tour, current = candidate, length
            if length < best_length:
                best_tour, best_length = list(candidate), length
        temperature *= cooling
        history.append(best_length)
    return best_tour, best_length, history
