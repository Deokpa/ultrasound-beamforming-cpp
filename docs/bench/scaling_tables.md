### Strong scaling (min of 5 repetitions)

| Workload | Threads | Time [ms] | Speed-up | Efficiency | Karp-Flatt serial fraction |
|---|---|---|---|---|---|
| DAS, v0 kernel | 1 | 1297.4 | 1.00× | 100 % | – |
| DAS, v0 kernel | 2 | 678.9 | 1.91× | 96 % | 0.047 |
| DAS, v0 kernel | 3 | 401.5 | 3.23× | 108 % | -0.036 |
| DAS, v0 kernel | 4 | 309.9 | 4.19× | 105 % | -0.015 |
| DAS, v3 kernel | 1 | 149.3 | 1.00× | 100 % | – |
| DAS, v3 kernel | 2 | 93.6 | 1.60× | 80 % | 0.253 |
| DAS, v3 kernel | 3 | 50.9 | 2.93× | 98 % | 0.011 |
| DAS, v3 kernel | 4 | 38.3 | 3.90× | 98 % | 0.008 |
| MV (v3 delay engine) | 1 | 779.8 | 1.00× | 100 % | – |
| MV (v3 delay engine) | 2 | 373.2 | 2.09× | 104 % | -0.043 |
| MV (v3 delay engine) | 3 | 246.7 | 3.16× | 105 % | -0.025 |
| MV (v3 delay engine) | 4 | 188.2 | 4.14× | 104 % | -0.012 |
| SLSC (v3 delay engine) | 1 | 385.5 | 1.00× | 100 % | – |
| SLSC (v3 delay engine) | 2 | 201.7 | 1.91× | 96 % | 0.046 |
| SLSC (v3 delay engine) | 3 | 125.4 | 3.07× | 102 % | -0.012 |
| SLSC (v3 delay engine) | 4 | 96.0 | 4.01× | 100 % | -0.001 |

### Loop schedule (4 threads)

| Schedule | das [ms] | mv [ms] |
|---|---|---|
| static | 47.3 (1.18) | 234.2 (1.23) |
| static_1 | 41.9 (1.04) | 229.6 (1.21) |
| dynamic_1 | 38.3 (0.95) | 191.1 (1.01) |
| dynamic_4 | 40.3 (1.00) | 189.9 (1.00) |
| dynamic_64 | 39.4 (0.98) | 187.1 (0.99) |
| guided | 37.3 (0.93) | 186.2 (0.98) |

In brackets: time relative to dynamic,4 (the default).
