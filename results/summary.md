# Results

## Localisation over 20 inspection tours (mean 104 m, 250 s)

| estimator | RMSE (m) | max (m) | final (m) | heading RMSE (deg) | mean NEES | mean NIS |
|---|---|---|---|---|---|---|
| wheels | 3.646 | 8.314 | 8.314 | 20.42 | 42.41 | nan |
| wheels+gyro | 0.466 | 1.018 | 1.004 | 2.72 | 4.81 | nan |
| ekf | 0.025 | 0.064 | 0.024 | 0.19 | 46.62 | 2.52 |
| ekf+scale | 0.008 | 0.047 | 0.006 | 0.16 | 2.80 | 2.00 |

Medians over tours; NEES averaged. Consistent NEES is 3, 95% band for the average of 20 runs: 2.02 to 4.16.

## Marker density and reflections (median RMSE, m)

| markers kept | reflections | EKF no gate | EKF | EKF + scale |
|---|---|---|---|---|
| 100% | 0% | 0.022 | 0.022 | 0.008 |
| 100% | 10% | 0.167 | 0.023 | 0.009 |
| 100% | 30% | 0.352 | 0.024 | 0.010 |
| 50% | 0% | 0.032 | 0.032 | 0.015 |
| 50% | 10% | 0.233 | 0.033 | 0.013 |
| 50% | 30% | 0.562 | 0.035 | 0.015 |
| 25% | 0% | 0.065 | 0.079 | 0.031 |
| 25% | 10% | 0.308 | 0.080 | 0.029 |
| 25% | 30% | 0.783 | 0.069 | 0.030 |
| 10% | 0% | 0.133 | 0.134 | 0.057 |
| 10% | 10% | 0.462 | 0.134 | 0.081 |
| 10% | 30% | 2.182 | 0.133 | 0.056 |

## Navigation

| controller | estimator | walkers | n | success | wrong place | hit racking | hit person | timeout | contact | time (s) | median clearance (m) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| DWA | truth | 0 | 60 | 100% (94 to 100) | 0% | 0% | 0% | 0% | 0% | 26.0 | 0.14 |
| DWA | ekf+scale | 0 | 60 | 100% (94 to 100) | 0% | 0% | 0% | 0% | 0% | 26.0 | 0.14 |
| DWA | wheels+gyro | 0 | 60 | 80% (68 to 88) | 20% | 0% | 0% | 0% | 0% | 24.5 | 0.13 |
| DWA | truth | 8 | 60 | 85% (74 to 92) | 0% | 0% | 15% | 0% | 52% | 27.2 | 0.15 |
| DWA | ekf+scale | 8 | 60 | 83% (72 to 91) | 0% | 0% | 17% | 0% | 52% | 27.0 | 0.14 |
| DWA | wheels+gyro | 8 | 60 | 62% (49 to 73) | 20% | 0% | 18% | 0% | 50% | 25.2 | 0.14 |
| RL policy | truth | 0 | 180 | 91% (86 to 94) | 0% | 8% | 0% | 1% | 0% | 24.4 | 0.20 |
| RL policy | ekf+scale | 0 | 180 | 92% (87 to 95) | 0% | 7% | 0% | 1% | 0% | 24.5 | 0.20 |
| RL policy | wheels+gyro | 0 | 180 | 74% (67 to 80) | 17% | 8% | 0% | 1% | 0% | 23.1 | 0.21 |
| RL policy | truth | 8 | 180 | 52% (45 to 59) | 0% | 11% | 36% | 1% | 48% | 25.7 | 0.24 |
| RL policy | ekf+scale | 8 | 180 | 56% (49 to 63) | 0% | 9% | 34% | 1% | 47% | 25.7 | 0.24 |
| RL policy | wheels+gyro | 8 | 180 | 41% (34 to 48) | 9% | 12% | 37% | 1% | 48% | 22.9 | 0.24 |
| pure pursuit | truth | 0 | 60 | 100% (94 to 100) | 0% | 0% | 0% | 0% | 0% | 38.4 | 0.23 |
| pure pursuit | ekf+scale | 0 | 60 | 100% (94 to 100) | 0% | 0% | 0% | 0% | 0% | 38.3 | 0.23 |
| pure pursuit | wheels+gyro | 0 | 60 | 75% (63 to 84) | 22% | 0% | 0% | 3% | 0% | 36.1 | 0.22 |
| pure pursuit | truth | 8 | 60 | 65% (52 to 76) | 0% | 0% | 35% | 0% | 57% | 38.2 | 0.24 |
| pure pursuit | ekf+scale | 8 | 60 | 68% (56 to 79) | 0% | 0% | 32% | 0% | 57% | 38.2 | 0.24 |
| pure pursuit | wheels+gyro | 8 | 60 | 53% (41 to 65) | 17% | 0% | 28% | 2% | 57% | 36.6 | 0.24 |

RL policy per training seed:

| controller | estimator | walkers | seed | success | hit person | hit racking |
|---|---|---|---|---|---|---|
| RL policy | truth | 0 | 0 | 90% (80 to 95) | 0% | 10% |
| RL policy | ekf+scale | 0 | 0 | 90% (80 to 95) | 0% | 10% |
| RL policy | wheels+gyro | 0 | 0 | 73% (61 to 83) | 0% | 10% |
| RL policy | truth | 8 | 0 | 55% (42 to 67) | 35% | 10% |
| RL policy | ekf+scale | 8 | 0 | 60% (47 to 71) | 30% | 10% |
| RL policy | wheels+gyro | 8 | 0 | 40% (29 to 53) | 38% | 13% |
| RL policy | truth | 0 | 1 | 88% (78 to 94) | 0% | 12% |
| RL policy | ekf+scale | 0 | 1 | 90% (80 to 95) | 0% | 10% |
| RL policy | wheels+gyro | 0 | 1 | 68% (56 to 79) | 0% | 13% |
| RL policy | truth | 8 | 1 | 47% (35 to 59) | 33% | 20% |
| RL policy | ekf+scale | 8 | 1 | 53% (41 to 65) | 30% | 17% |
| RL policy | wheels+gyro | 8 | 1 | 38% (27 to 51) | 32% | 20% |
| RL policy | truth | 0 | 2 | 95% (86 to 98) | 0% | 2% |
| RL policy | ekf+scale | 0 | 2 | 97% (89 to 99) | 0% | 2% |
| RL policy | wheels+gyro | 0 | 2 | 80% (68 to 88) | 0% | 2% |
| RL policy | truth | 8 | 2 | 55% (42 to 67) | 40% | 2% |
| RL policy | ekf+scale | 8 | 2 | 55% (42 to 67) | 42% | 2% |
| RL policy | wheels+gyro | 8 | 2 | 45% (33 to 58) | 42% | 2% |

## Crowd sweep (EKF + scale)

| controller | walkers | n | success | wrong place | hit racking | hit person | timeout | contact | time (s) | median clearance (m) |
|---|---|---|---|---|---|---|---|---|---|---|
| DWA | 0 | 60 | 100% (94 to 100) | 0% | 0% | 0% | 0% | 0% | 26.0 | 0.14 |
| DWA | 4 | 60 | 92% (82 to 96) | 0% | 0% | 8% | 0% | 33% | 26.9 | 0.14 |
| DWA | 8 | 60 | 83% (72 to 91) | 0% | 0% | 17% | 0% | 52% | 27.0 | 0.14 |
| DWA | 12 | 60 | 80% (68 to 88) | 0% | 0% | 20% | 0% | 48% | 26.6 | 0.13 |
| DWA | 16 | 60 | 68% (56 to 79) | 0% | 0% | 32% | 0% | 70% | 27.7 | 0.13 |
| RL policy | 0 | 180 | 92% (87 to 95) | 0% | 7% | 0% | 1% | 0% | 24.5 | 0.20 |
| RL policy | 4 | 180 | 70% (63 to 76) | 0% | 9% | 20% | 1% | 26% | 24.6 | 0.21 |
| RL policy | 8 | 180 | 56% (49 to 63) | 0% | 9% | 34% | 1% | 47% | 25.7 | 0.24 |
| RL policy | 12 | 180 | 54% (47 to 61) | 0% | 11% | 35% | 1% | 44% | 23.8 | 0.24 |
| RL policy | 16 | 180 | 39% (33 to 47) | 0% | 15% | 45% | 1% | 56% | 24.3 | 0.28 |
| pure pursuit | 0 | 60 | 100% (94 to 100) | 0% | 0% | 0% | 0% | 0% | 38.3 | 0.23 |
| pure pursuit | 4 | 60 | 85% (74 to 92) | 0% | 0% | 15% | 0% | 40% | 38.9 | 0.24 |
| pure pursuit | 8 | 60 | 68% (56 to 79) | 0% | 0% | 32% | 0% | 57% | 38.2 | 0.24 |
| pure pursuit | 12 | 60 | 72% (59 to 81) | 0% | 0% | 28% | 0% | 63% | 39.4 | 0.24 |
| pure pursuit | 16 | 60 | 60% (47 to 71) | 0% | 0% | 40% | 0% | 72% | 40.3 | 0.24 |

RL policy per training seed:

| controller | walkers | seed | success | hit person | hit racking |
|---|---|---|---|---|---|
| RL policy | 0 | 0 | 90% (80 to 95) | 0% | 10% |
| RL policy | 4 | 0 | 73% (61 to 83) | 18% | 8% |
| RL policy | 8 | 0 | 60% (47 to 71) | 30% | 10% |
| RL policy | 12 | 0 | 53% (41 to 65) | 37% | 8% |
| RL policy | 16 | 0 | 38% (27 to 51) | 45% | 15% |
| RL policy | 0 | 1 | 90% (80 to 95) | 0% | 10% |
| RL policy | 4 | 1 | 70% (57 to 80) | 13% | 17% |
| RL policy | 8 | 1 | 53% (41 to 65) | 30% | 17% |
| RL policy | 12 | 1 | 60% (47 to 71) | 20% | 20% |
| RL policy | 16 | 1 | 40% (29 to 53) | 33% | 27% |
| RL policy | 0 | 2 | 97% (89 to 99) | 0% | 2% |
| RL policy | 4 | 2 | 67% (54 to 77) | 28% | 3% |
| RL policy | 8 | 2 | 55% (42 to 67) | 42% | 2% |
| RL policy | 12 | 2 | 48% (36 to 61) | 48% | 3% |
| RL policy | 16 | 2 | 40% (29 to 53) | 57% | 3% |
