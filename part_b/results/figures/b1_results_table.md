### Tiny-ImageNet: test top-1 / top-5 (%)

|                     | k-NN        | LP 1%       | LP 10%      | LP 100%     |
|:--------------------|:------------|:------------|:------------|:------------|
| NT-Xent             | 18.2 / 36.5 | 5.9 / 17.7  | 17.1 / 37.7 | 22.8 / 46.9 |
| NT-Logistic         | 16.6 / 34.1 | 5.6 / 17.4  | 15.4 / 35.5 | 20.9 / 43.9 |
| Margin triplet      | 17.1 / 35.0 | 5.9 / 17.5  | 15.8 / 36.1 | 20.9 / 44.1 |
| Best recipe         | 20.2 / 39.3 | 7.1 / 20.0  | 18.8 / 40.1 | 25.2 / 48.2 |
| DAE (Part A)        | 7.1 / 18.1  | 2.3 / 8.6   | 5.6 / 16.8  | 9.4 / 24.9  |
| Supervised (Part A) | 27.0 / 50.0 | 13.6 / 33.7 | 24.4 / 48.6 | 29.0 / 53.9 |
| Random init         | 4.4 / 12.4  | 2.1 / 7.7   | 4.2 / 13.6  | 7.1 / 20.1  |
| Raw pixels          | 6.1 / 15.5  | 2.1 / 8.2   | 4.0 / 13.5  | 7.6 / 20.1  |

### CIFAR-100 (transfer): test top-1 / top-5 (%)

|                     | k-NN        | LP 1%       | LP 10%      | LP 100%     |
|:--------------------|:------------|:------------|:------------|:------------|
| NT-Xent             | 33.7 / 59.3 | 12.2 / 32.1 | 28.7 / 57.6 | 36.5 / 65.4 |
| NT-Logistic         | 31.6 / 57.3 | 12.3 / 32.0 | 27.8 / 56.3 | 35.3 / 64.0 |
| Margin triplet      | 31.2 / 56.8 | 11.6 / 31.7 | 26.7 / 56.2 | 33.5 / 63.1 |
| Best recipe         | 32.8 / 59.0 | 13.3 / 33.8 | 30.4 / 59.1 | 37.1 / 67.0 |
| DAE (Part A)        | 20.1 / 42.8 | 7.0 / 20.9  | 14.5 / 34.4 | 21.3 / 45.5 |
| Supervised (Part A) | 34.1 / 60.4 | 14.2 / 35.6 | 29.0 / 57.7 | 37.8 / 67.0 |
| Random init         | 17.3 / 38.6 | 6.3 / 19.5  | 13.6 / 34.0 | 19.9 / 43.6 |
| Raw pixels          | 18.6 / 40.9 | 7.2 / 20.3  | 12.3 / 31.7 | 18.9 / 41.5 |

### Embedding statistics of z_hat on validation images (EVAL_AUGMENTATIONS views)
alignment: lower = views closer; uniformity: lower = more spread; z_std: per-dimension std, z_std_ref = 1/sqrt(D) for fully spread unit vectors, ~0 = collapse

|                | loss        | temperature   | margin   | augmentations        |   val_knn_top1 |   alignment |   uniformity |   z_std |   z_std_min |   z_std_ref |   h_std |
|:---------------|:------------|:--------------|:---------|:---------------------|---------------:|------------:|-------------:|--------:|------------:|------------:|--------:|
| NT-Xent        | nt_xent     | 0.05          | -        | crop+color+gray+blur |         0.1908 |      0.7608 |      -3.4189 |  0.0836 |      0.0686 |      0.0884 |  0.0437 |
| NT-Logistic    | nt_logistic | 0.2           | -        | crop+color+gray+blur |         0.172  |      0.8678 |      -3.8127 |  0.0881 |      0.0731 |      0.0884 |  0.0468 |
| Margin triplet | triplet     | -             | 0.1      | crop+color+gray+blur |         0.1728 |      0.5583 |      -2.7076 |  0.0747 |      0.0516 |      0.0884 |  0.0425 |
| Best recipe    | nt_xent     | 0.05          | -        | crop+color           |         0.2075 |      0.9069 |      -3.3656 |  0.0842 |      0.0693 |      0.0884 |  0.0423 |
