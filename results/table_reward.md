| Method                           |   Seeds | Avg. return   | Success rate (%)   | Crash rate (%)   | Steps to reach 200        | Train time (min)   |
|:---------------------------------|--------:|:--------------|:-------------------|:-----------------|:--------------------------|:-------------------|
| Random agent                     |       5 | -194.5 ± 5.8  | 0.0 ± 0.0          | 100.0 ± 0.0      | –                         | –                  |
| Heuristic controller             |       5 | 247.5 ± 0.0   | 93.0 ± 0.0         | 5.0 ± 0.0        | –                         | –                  |
| DQN, original reward (default)   |       5 | 238.3 ± 19.2  | 80.6 ± 7.3         | 10.2 ± 8.5       | 168.0 ± 41.7k (5/5 seeds) | 5.9 ± 0.1          |
| DQN, penalty with any leg down   |       5 | 270.4 ± 12.5  | 96.8 ± 5.0         | 2.8 ± 4.7        | 190.0 ± 20.0k (5/5 seeds) | 6.9 ± 0.3          |
| DQN, penalty with both legs down |       5 | 263.4 ± 12.2  | 91.8 ± 10.4        | 1.2 ± 1.6        | 208.0 ± 60.5k (5/5 seeds) | 6.9 ± 0.3          |