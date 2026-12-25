# Kits of 11 scrolls

What `sheetrays build` makes of a scroll, ready to use: a winding number for every
sheet that the published surfaces show, and the inputs of villa's `fit_spiral.py`
made from them. What each file is stands in the
[README of sheetrays](https://github.com/hau1123/sheetrays#use). The flat windings are
tifxyz surfaces over the whole height of a scroll, laid flat without a fit.

| Scroll | Windings | Numbered pieces of sheet | Kit | Flat windings |
| --- | ---: | ---: | ---: | ---: |
| PHerc. 0125 | 109 | 13.2 million | [89 MB](https://github.com/hau1123/sheetrays/raw/kits/PHerc0125.zip) | [49 and 50, 38 MB](https://github.com/hau1123/sheetrays/raw/kits/PHerc0125-flat.zip) |
| PHerc. 0139 | 116 | 10.2 million | [80 MB](https://github.com/hau1123/sheetrays/raw/kits/PHerc0139.zip) | [52 and 53, 36 MB](https://github.com/hau1123/sheetrays/raw/kits/PHerc0139-flat.zip) |
| PHerc. 0211 | 96 | 10.5 million | [73 MB](https://github.com/hau1123/sheetrays/raw/kits/PHerc0211.zip) | [43 and 44, 35 MB](https://github.com/hau1123/sheetrays/raw/kits/PHerc0211-flat.zip) |
| PHerc. 0332 | 66 | 1.3 million | [13 MB](https://github.com/hau1123/sheetrays/raw/kits/PHerc0332.zip) | [29 and 30, 5 MB](https://github.com/hau1123/sheetrays/raw/kits/PHerc0332-flat.zip) |
| PHerc. 0358 | 126 | 9.5 million | [65 MB](https://github.com/hau1123/sheetrays/raw/kits/PHerc0358.zip) | [56 and 57, 28 MB](https://github.com/hau1123/sheetrays/raw/kits/PHerc0358-flat.zip) |
| PHerc. 0813 | 108 | 11.0 million | [76 MB](https://github.com/hau1123/sheetrays/raw/kits/PHerc0813.zip) | [48 and 49, 34 MB](https://github.com/hau1123/sheetrays/raw/kits/PHerc0813-flat.zip) |
| PHerc. 0826 | 83 | 6.9 million | [50 MB](https://github.com/hau1123/sheetrays/raw/kits/PHerc0826.zip) | [37 and 38, 29 MB](https://github.com/hau1123/sheetrays/raw/kits/PHerc0826-flat.zip) |
| PHerc. 1203 | 108 | 10.2 million | [72 MB](https://github.com/hau1123/sheetrays/raw/kits/PHerc1203.zip) | [48 and 49, 32 MB](https://github.com/hau1123/sheetrays/raw/kits/PHerc1203-flat.zip) |
| PHerc. 1451 | 84 | 3.6 million | [32 MB](https://github.com/hau1123/sheetrays/raw/kits/PHerc1451.zip) | [37 and 38, 13 MB](https://github.com/hau1123/sheetrays/raw/kits/PHerc1451-flat.zip) |
| PHerc. MAN B | 70 | 3.7 million | [34 MB](https://github.com/hau1123/sheetrays/raw/kits/PHercMANB.zip) | [31 and 32, 25 MB](https://github.com/hau1123/sheetrays/raw/kits/PHercMANB-flat.zip) |
| PHerc. Paris 4 | 132 | 13.8 million | [84 MB](https://github.com/hau1123/sheetrays/raw/kits/PHercParis4.zip) | [20 to 31, 88 MB](https://github.com/hau1123/sheetrays/raw/kits/PHercParis4-flat.zip) |

```bash
curl -LO https://github.com/hau1123/sheetrays/raw/kits/PHerc0332.zip && unzip PHerc0332.zip
sheetrays unroll PHerc0332 29 30 --out flat               # two windings, laid flat
sheetrays patches PHerc0332 --z 5000 5200 --out cut       # numbered patches for the fitter
```

Made from the surface predictions, scans and centre lines that the
[Vesuvius Challenge](https://scrollprize.org) publishes, under whose terms the kits
come as well. The code is under the MIT licence.
