| Method                                    |   Seeds | Avg. return   | Success rate (%)   | Crash rate (%)   | Steps to reach 200        | Train time (min)   |
|:------------------------------------------|--------:|:--------------|:-------------------|:-----------------|:--------------------------|:-------------------|
| Random agent                              |       5 | -194.5 ± 5.8  | 0.0 ± 0.0          | 100.0 ± 0.0      | –                         | –                  |
| Heuristic controller                      |       5 | 247.5 ± 0.0   | 93.0 ± 0.0         | 5.0 ± 0.0        | –                         | –                  |
| Q-learning, ε-greedy (default)            |       5 | 134.2 ± 29.6  | 49.0 ± 11.4        | 32.8 ± 8.6       | not reached               | 7.2 ± 0.1          |
| Q-learning, exploration function (c = 10) |       5 | 148.5 ± 12.6  | 55.2 ± 4.9         | 25.8 ± 4.1       | 3800.0 ± 0.0k (1/5 seeds) | 12.2 ± 0.3         |