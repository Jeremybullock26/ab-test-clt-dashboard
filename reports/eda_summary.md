# EDA summary: customer-level population

|                    |   Repeat purchaser (0/1) |   Orders per customer |   Net revenue per customer (GBP) |
|:-------------------|-------------------------:|----------------------:|---------------------------------:|
| n                  |                 5832     |              5832     |                         5832     |
| mean               |                    0.726 |                 6.271 |                         2805.48  |
| median             |                    1     |                 3     |                          843.74  |
| std                |                    0.446 |                12.766 |                        13846.7   |
| min                |                    0     |                 1     |                            2.9   |
| p99                |                    1     |                46     |                        26543.8   |
| max                |                    1     |               373     |                       578409     |
| skewness           |                   -1.012 |                12.023 |                           26.771 |
| excess_kurtosis    |                   -0.975 |               239.37  |                          936.975 |
| min_n_rule_355     |                  364     |             51316     |                       254433     |
| top1pct_share      |                    0.014 |                 0.152 |                            0.311 |
| skew_of_mean_n30   |                   -0.187 |                 2.076 |                            4.917 |
| skew_of_mean_n100  |                   -0.082 |                 1.233 |                            2.658 |
| skew_of_mean_n1000 |                   -0.052 |                 0.369 |                            0.892 |

`min_n_rule_355`: rule of thumb (Kohavi et al.) for the sample size per group above which the normal approximation of the mean is reliable: n > 355 × skewness².

`skew_of_mean_nN`: skewness of 5,000 simulated sample means of size N (0 means symmetric, like a normal distribution).

![Population histograms](figures/population_histograms.png)
