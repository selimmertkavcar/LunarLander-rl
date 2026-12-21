| Method                       |   Seeds | Avg. return   | Success rate (%)   | Crash rate (%)   | Steps to reach 200   | Train time (min)   |
|:-----------------------------|--------:|:--------------|:-------------------|:-----------------|:---------------------|:-------------------|
| Random agent                 |       5 | -194.5 ± 5.8  | 0.0 ± 0.0          | 100.0 ± 0.0      | –                    | –                  |
| Heuristic controller         |       5 | 247.5 ± 0.0   | 93.0 ± 0.0         | 5.0 ± 0.0        | –                    | –                  |
| Q-learning, 4 bins           |       5 | -30.8 ± 32.5  | 6.2 ± 2.0          | 76.2 ± 5.0       | not reached          | 7.2 ± 0.0          |
| Q-learning, 5 bins (default) |       5 | 134.2 ± 29.6  | 49.0 ± 11.4        | 32.8 ± 8.6       | not reached          | 7.2 ± 0.1          |
| Q-learning, 6 bins           |       5 | 17.3 ± 14.4   | 13.0 ± 6.0         | 46.6 ± 4.5       | not reached          | 7.3 ± 0.1          |