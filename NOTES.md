### Notes

- Training video 11 was dropped from training because a leaf blower was detected as a person for some reason in that video (for about 2/3 of the time)
- Calibration3 was moved to training because it contained movement not found in the dataset that was not abnormal movement (working on a bike from behind it), so I moved it to include in training.
- Using model: Nov29_0018
- threshold 370.4
- N = 3
- set by Calibration2 0:42.7.

#### Test results for base SeeKer:
```
FPR@95:  0.508007653796755
Average Precision:  0.2165021680113114
AUC on test forward: 0.8855438482889292
```

#### Test results for `detect_flinch.py`:
```
Flinch_Duck flinch at 847: missed
Flinch_Duck flinch at 1739: missed
Flinch_Duck flinch at 2642: missed
Flinch_Duck flinch at 3585: missed
Flinch_Duck flinch at 4322: detected, latency 0.27 s
Flinch_Duck flinch at 5158: missed
Flinch_Hands flinch at 1183: missed
Flinch_Hands flinch at 1931: missed
Flinch_Hands flinch at 2773: missed
Flinch_Hands flinch at 3664: missed
Flinch_Hands flinch at 4311: missed
Flinch_Jump flinch at 654: missed
Flinch_Jump flinch at 1550: missed
Flinch_Jump flinch at 2352: missed
Flinch_Jump flinch at 3247: missed
Flinch_Jump flinch at 3885: missed
Flinch_Startle flinch at 566: missed
Flinch_Startle flinch at 1133: missed
Flinch_Startle flinch at 1718: missed
Flinch_Startle flinch at 2363: missed
Flinch_Startle flinch at 2942: missed
Flinch_Startle flinch at 3652: missed
NormalTesting3 false alarm at frame 7578
Detected 1 / 22 (4.545454545454546%)
```
🙁

#### Results of a sweep between thresholds:
```
Evaluating for threshold: 100
Flinch_Duck flinch at 847: detected, latency 0.20 s
Flinch_Duck flinch at 1739: detected, latency 0.23 s
Flinch_Duck flinch at 2642: detected, latency 0.33 s
Flinch_Duck flinch at 3585: detected, latency 0.17 s
Flinch_Duck flinch at 4322: detected, latency 0.17 s
Flinch_Duck flinch at 5158: detected, latency 0.17 s
Flinch_Hands flinch at 1183: detected, latency 0.20 s
Flinch_Hands flinch at 1931: detected, latency 0.20 s
Flinch_Hands flinch at 2773: detected, latency 0.13 s
Flinch_Hands flinch at 3664: detected, latency 0.10 s
Flinch_Hands flinch at 4311: detected, latency 0.17 s
Flinch_Jump flinch at 654: missed
Flinch_Jump flinch at 1550: detected, latency 0.20 s
Flinch_Jump flinch at 2352: detected, latency 0.33 s
Flinch_Jump flinch at 3247: detected, latency 0.07 s
Flinch_Jump flinch at 3885: detected, latency 0.10 s
Flinch_Jump false alarm at frame 1887
Flinch_Startle flinch at 566: missed
Flinch_Startle flinch at 1133: missed
Flinch_Startle flinch at 1718: missed
Flinch_Startle flinch at 2363: missed
Flinch_Startle flinch at 2942: missed
Flinch_Startle flinch at 3652: missed
NormalTesting1 false alarm at frame 1952
NormalTesting1 false alarm at frame 1972
NormalTesting1 false alarm at frame 3449
NormalTesting1 false alarm at frame 5263
NormalTesting2 false alarm at frame 6335
NormalTesting2 false alarm at frame 13664
NormalTesting2 false alarm at frame 13680
NormalTesting2 false alarm at frame 14226
NormalTesting2 false alarm at frame 16579
NormalTesting3 false alarm at frame 7568
NormalTesting3 false alarm at frame 7574
NormalTesting3 false alarm at frame 7578
NormalTesting3 false alarm at frame 14676
NormalTesting3 false alarm at frame 16529
NormalTesting3 false alarm at frame 17819
NormalTesting3 false alarm at frame 18153
NormalTesting3 false alarm at frame 18162
NormalTesting3 false alarm at frame 19135
NormalTesting3 false alarm at frame 19167
NormalTesting3 false alarm at frame 19892

Detected 15 / 22 (68.18181818181817%)

Evaluating for threshold: 200
Flinch_Duck flinch at 847: missed
Flinch_Duck flinch at 1739: detected, latency 0.37 s
Flinch_Duck flinch at 2642: detected, latency 0.53 s
Flinch_Duck flinch at 3585: detected, latency 0.77 s
Flinch_Duck flinch at 4322: detected, latency 0.20 s
Flinch_Duck flinch at 5158: detected, latency 0.20 s
Flinch_Hands flinch at 1183: missed
Flinch_Hands flinch at 1931: missed
Flinch_Hands flinch at 2773: detected, latency 0.40 s
Flinch_Hands flinch at 3664: detected, latency 0.13 s
Flinch_Hands flinch at 4311: missed
Flinch_Jump flinch at 654: missed
Flinch_Jump flinch at 1550: missed
Flinch_Jump flinch at 2352: missed
Flinch_Jump flinch at 3247: detected, latency 0.10 s
Flinch_Jump flinch at 3885: missed
Flinch_Jump false alarm at frame 1888
Flinch_Startle flinch at 566: missed
Flinch_Startle flinch at 1133: missed
Flinch_Startle flinch at 1718: missed
Flinch_Startle flinch at 2363: missed
Flinch_Startle flinch at 2942: missed
Flinch_Startle flinch at 3652: missed
NormalTesting2 false alarm at frame 13667
NormalTesting2 false alarm at frame 13680
NormalTesting3 false alarm at frame 7578
NormalTesting3 false alarm at frame 7584
NormalTesting3 false alarm at frame 17820

Detected 8 / 22 (36.36363636363637%)

Evaluating for threshold: 300
Flinch_Duck flinch at 847: missed
Flinch_Duck flinch at 1739: missed
Flinch_Duck flinch at 2642: missed
Flinch_Duck flinch at 3585: missed
Flinch_Duck flinch at 4322: detected, latency 0.23 s
Flinch_Duck flinch at 5158: missed
Flinch_Hands flinch at 1183: missed
Flinch_Hands flinch at 1931: missed
Flinch_Hands flinch at 2773: missed
Flinch_Hands flinch at 3664: missed
Flinch_Hands flinch at 4311: missed
Flinch_Jump flinch at 654: missed
Flinch_Jump flinch at 1550: missed
Flinch_Jump flinch at 2352: missed
Flinch_Jump flinch at 3247: missed
Flinch_Jump flinch at 3885: missed
Flinch_Startle flinch at 566: missed
Flinch_Startle flinch at 1133: missed
Flinch_Startle flinch at 1718: missed
Flinch_Startle flinch at 2363: missed
Flinch_Startle flinch at 2942: missed
Flinch_Startle flinch at 3652: missed
NormalTesting3 false alarm at frame 7578
NormalTesting3 false alarm at frame 7584
NormalTesting3 false alarm at frame 17820

Detected 1 / 22 (4.545454545454546%)

Evaluating for threshold: 400
Flinch_Duck flinch at 847: missed
Flinch_Duck flinch at 1739: missed
Flinch_Duck flinch at 2642: missed
Flinch_Duck flinch at 3585: missed
Flinch_Duck flinch at 4322: missed
Flinch_Duck flinch at 5158: missed
Flinch_Hands flinch at 1183: missed
Flinch_Hands flinch at 1931: missed
Flinch_Hands flinch at 2773: missed
Flinch_Hands flinch at 3664: missed
Flinch_Hands flinch at 4311: missed
Flinch_Jump flinch at 654: missed
Flinch_Jump flinch at 1550: missed
Flinch_Jump flinch at 2352: missed
Flinch_Jump flinch at 3247: missed
Flinch_Jump flinch at 3885: missed
Flinch_Startle flinch at 566: missed
Flinch_Startle flinch at 1133: missed
Flinch_Startle flinch at 1718: missed
Flinch_Startle flinch at 2363: missed
Flinch_Startle flinch at 2942: missed
Flinch_Startle flinch at 3652: missed
NormalTesting3 false alarm at frame 7578

Detected 0 / 22 (0.0%)
```