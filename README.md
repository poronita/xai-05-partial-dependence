# Partial dependence, and where it extrapolates

**Question:** How much of a partial dependence curve sits where there is no data?

## Result

![result](figure.png)

| s1 | mean_prediction | plausible_share |
|---|---|---|
| -0.0896 | 156.1057 | 0.1833 |
| -0.0607 | 155.6438 | 0.4548 |
| -0.0456 | 154.9324 | 0.5204 |
| -0.0373 | 152.8994 | 0.5656 |
| -0.028 | 152.2522 | 0.6448 |
| -0.0167 | 151.5363 | 0.6516 |
| -0.0095 | 151.6692 | 0.6674 |
| -0.0043 | 152.6213 | 0.6448 |
| 0.0026 | 152.5401 | 0.681 |
| 0.0122 | 152.6207 | 0.69 |
| 0.0218 | 152.7812 | 0.7127 |
| 0.0342 | 152.4684 | 0.6878 |
| 0.0466 | 152.1333 | 0.6176 |
| 0.0645 | 150.4519 | 0.5045 |
| 0.1116 | 149.6636 | 0.2376 |

At the low end of s1 only 18% of rows have a believable s2, so that part of the curve is mostly extrapolation.

## Run it

```bash
pip install -r requirements.txt
python -m unittest -v
python experiment.py
```

`notebook.ipynb` is the same thing as a self-contained Kaggle notebook. No downloads needed.

## Keep in mind

The support check here is one dimensional per grid point and pairwise for one correlated partner only.

This is a small teaching study. The numbers describe this setup only, and an explanation of a
model is not evidence that a feature causes anything.
