# simulated-annealing-tsp

The travelling salesman problem with three answers: a greedy nearest-neighbour tour, simulated
annealing over 2-opt moves, and brute force for small instances so the gap can be measured rather
than guessed.

## Layout

```
anneal/tsp.py       tour_length, nearest_neighbour, simulated_annealing, brute_force_tour
tests/test_tsp.py   7 tests: tour validity, determinism, improvement, closeness to the optimum
demo.py            the runs whose output is below
```

## Run it

```
pip install -r requirements.txt
python demo.py
python -m pytest -q
```

## Real output

`python demo.py`:

```
how close does annealing get to the exact optimum?
 cities   optimum    greedy  greedy gap  annealed  annealed gap
      7    229.40    229.40        0.0%    229.40         -0.0%
      8    280.85    294.71        4.9%    280.85         -0.0%
      9    284.93    301.15        5.7%    284.93          0.0%

at scale, annealing against the greedy tour
 cities    greedy  annealed  improvement  seconds
     50    700.19    619.40        11.5%      1.0
    100    966.82    833.51        13.8%      1.8
    200   1336.07   1336.07         0.0%      3.6

temperature schedule matters: same iterations, different cooling
  cooling 0.9999: final 723.69, best reached at iteration 37726
  cooling 0.999: final 681.67, best reached at iteration 29526
  cooling 0.99: final 688.35, best reached at iteration 7399
```

`python -m pytest -q`:

```
7 passed in 0.23s
```

## What the numbers say

- On 7, 8 and 9 cities annealing matched the brute-force optimum, while greedy was 0.0, 4.9 and 5.7
  percent worse.
- At scale it improves on the greedy tour by 11.5 percent at 50 cities and 13.8 percent at 100. At
  200 cities it found no improvement in 60,000 iterations, which is the honest limit of the budget
  rather than of the method.
- The cooling schedule matters more than the iteration count: with the same 40,000 iterations, a
  cooling of 0.999 finished at 681.67, 0.99 at 688.35, and 0.9999 at 723.69, which is still too hot
  to settle.
- Tours stay permutations throughout, so every intermediate answer is a valid route and the
  best-so-far curve is always reportable.

## Limits

- 2-opt moves only. Or-opt, 3-opt and Lin-Kernighan neighbourhoods find much better tours.
- Euclidean distance only, no asymmetric or time-window variants.
- No restarts, no reheating, no adaptive schedule. The demo shows the schedule being the weak point.
- Brute force is capped at 10 cities, so the quality claims are limited to instances that small.
