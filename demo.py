"""Greedy, annealing and brute force on the same city sets."""
import random
import time

from anneal import brute_force_tour, nearest_neighbour, simulated_annealing, tour_length


def cities(n, seed=0):
    rng = random.Random(seed)
    return [(rng.uniform(0, 100), rng.uniform(0, 100)) for _ in range(n)]


print("how close does annealing get to the exact optimum?")
print(f"{'cities':>7}{'optimum':>10}{'greedy':>10}{'greedy gap':>12}{'annealed':>10}{'annealed gap':>14}")
for n in (7, 8, 9):
    points = cities(n, seed=n)
    _, optimum = brute_force_tour(points)
    greedy = tour_length(points, nearest_neighbour(points))
    t0 = time.perf_counter()
    _, annealed, _ = simulated_annealing(points, iterations=30000, seed=n, start_temperature=50.0,
                                         cooling=0.999)
    elapsed = (time.perf_counter() - t0) * 1000
    print(f"{n:>7}{optimum:>10.2f}{greedy:>10.2f}{(greedy / optimum - 1) * 100:>11.1f}%"
          f"{annealed:>10.2f}{(annealed / optimum - 1) * 100:>13.1f}%")

print()
print("at scale, annealing against the greedy tour")
print(f"{'cities':>7}{'greedy':>10}{'annealed':>10}{'improvement':>13}{'seconds':>9}")
for n in (50, 100, 200):
    points = cities(n, seed=n)
    greedy_tour = nearest_neighbour(points)
    greedy_length = tour_length(points, greedy_tour)
    t0 = time.perf_counter()
    tour, length, history = simulated_annealing(points, iterations=60000, seed=n,
                                                start_temperature=100.0, cooling=0.9998,
                                                initial_tour=greedy_tour)
    elapsed = time.perf_counter() - t0
    print(f"{n:>7}{greedy_length:>10.2f}{length:>10.2f}"
          f"{(1 - length / greedy_length) * 100:>12.1f}%{elapsed:>9.1f}")

print()
print("temperature schedule matters: same iterations, different cooling")
points = cities(60, seed=1)
for cooling in (0.9999, 0.999, 0.99):
    _, length, history = simulated_annealing(points, iterations=40000, seed=1,
                                             start_temperature=100.0, cooling=cooling)
    print(f"  cooling {cooling}: final {length:.2f}, best reached at iteration "
          f"{history.index(min(history)) + 1}")
