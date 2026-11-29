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