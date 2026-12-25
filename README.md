# sheetrays

**Numbers every visible sheet of a Herculaneum scroll. With the numbers it lays whole
windings flat without a fit, and gives villa's spiral fitter all of its inputs. For
any scroll with a published surface prediction and a centre line, on a CPU, without
training or hand work.**

![Windings 20 to 31 of PHerc. Paris 4 laid flat](docs/strip.jpg)

*PHerc. Paris 4, windings 20 to 31, 46 cm of papyrus in one piece, laid flat by one
command in about ten minutes on one CPU core: no fit, no traced segment. The paint is
the team's own published ink prediction. What is new is knowing which piece of
papyrus goes where.*

```bash
pip install git+https://github.com/hau1123/sheetrays
sheetrays build PHerc0332 --out kits/PHerc0332           # number every sheet, here in 7 minutes
sheetrays unroll kits/PHerc0332 29 30 --out flat         # lay two windings flat
sheetrays patches kits/PHerc0332 --z 5000 5200 --out cut # numbered patches for the fitter
sheetrays settle kits/PHerc0332 w042 w043 --out settled  # move fitted windings onto their sheets
```

A surface prediction shows where papyrus is, but not which winding of the spiral it
belongs to. sheetrays gives a winding number to every piece of sheet that it shows,
13.8 million pieces in PHerc. Paris 4, and the rest follows from the numbers.
Ready-made kits of 11 scrolls are on the branch [`kits`](../../tree/kits), so the rest can be
tried without waiting for `build`.

![Sections of 11 scrolls with every sheet in the colour of its winding](docs/overview.jpg)

*Half way up each of the 11 scrolls: every sheet that the surface prediction shows,
coloured by its number, from violet at the centre to red outside, and every other
winding darker. The arrows show which way the scrolls turn, which sheetrays finds out
as well.*

What that is good for, measured against what people traced and counted:

- **Text that the published fit misses.** Painted with the team's own ink prediction, sheetrays
  shows lines of Greek on the outer windings of PHerc. Paris 4 where the published full fit
  shows fragments at the same places: from winding 60 outward 1.5 times as much ink in
  strokes that hold together. `sheetrays settle` moves the published fit onto its sheets and
  makes it 1.3 times as much there.
- **Letters without hand work.** On two windings of PHerc. 0211 that one command laid flat in less
  than a minute, a public ink model reads the same three lines as clearly as on the
  published segment, which took a fit and work by hand.
- **villa's fitter gets further than with the published inputs.** On 200 sections of PHerc. Paris 4 it
  was given either the team's own rays and fibre traces, or the rays, patches and marks
  of sheetrays. Two places 10 to 19 windings apart then have the right number of
  windings between them in 41% and in 90% of the cases (77% if the little that
  sheetrays has learnt from known windings is learnt on the other scroll alone).
- **Whole windings without a fit.** Of the wraps that people traced in PHerc. 0139,
  85% of the area lies within 4 voxels (38 um) of windings that sheetrays lays flat.
- **Fitted surfaces moved onto their sheets.** A fit comes that near to the traced wraps at
  69% of the places, and at 86% after `sheetrays settle`.
- **The winding of any place.** In PHerc. Paris 4 people counted windings along lines. From
  winding 80 outward sheetrays comes to the same count, end to end, on 70% of
  53 lines, and the team's full fit, which was made with these lines, on 58%.

## The same place, on the published full fit and here

![Lines of Greek on winding 83 of PHerc. Paris 4, on the published full fit, on the same after settle, and on sheetrays](docs/ink.jpg)

*Part of winding 83 of PHerc. Paris 4, painted with the team's own ink prediction: the
largest value within 3 voxels (29 um) of the surface. Top: the published full fit, where it
passes nearest to each place. Middle: the same after `sheetrays settle`. Bottom: the
flat winding of sheetrays, made without any fit.*

The ink is the prediction that the team has published, and the same in all three
pictures; only the surfaces differ. The full fit is the result of 41,295 steps on a
graphics card, with checked patches, traced fibres and every line on which people
counted. But no spiral this smooth can follow every sheet, and where it passes beside
them the strokes fall apart. `settle` moves it onto them and brings many of the letters
back.

So that this is not only true of the best place, here is the ink on six windings from
the inside to the outside, all measured in the same way: all round the winding, in the
same three bands of 2,000 voxels (19 mm), as far as it lies in strokes that hold together
over at least a millimetre. Speckle that clumps together counts as well, on all
three alike.

| Ink in strokes, mm2, on winding | 20 | 40 | 60 | 80 | 100 | 120 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| published full fit | 85 | 159 | 220 | 153 | 176 | 151 |
| the same after `sheetrays settle` | 103 | 196 | 264 | 216 | 227 | 197 |
| **sheetrays, no fit** | 110 | 196 | 280 | 255 | 255 | 245 |
| *published full fit, ink up to 6 voxels away* | *133* | *237* | *417* | *345* | *358* | *320* |
| *sheetrays, ink up to 6 voxels away* | *150* | *252* | *446* | *397* | *391* | *396* |
| Voxels from sheetrays to the fit, median | 1.9 | 1.8 | 2.3 | 3.4 | 3.9 | 3.7 |

Looking further from the surface does not make up for it. Within 6 voxels to both sides
instead of 3 there is more ink on the published fit, but more speckle with it, and in the
place above many of the missing letters stay missing. It is better to move the surfaces
onto their sheets first, which is what
[`settle`](#settle-a-fitted-surface-moved-onto-its-sheet) is for.

## The same letters, without the hand work

![Three lines of text in PHerc. 0211, on the published segment and on flat windings of sheetrays](docs/letters.jpg)

*Three lines of PHerc. 0211 as [Reader V4](https://github.com/DomRusso2/reader-v4) sees them.
Top: on the published segment, which [came from a spiral fit and was refined and extended by
hand](https://scrollprize.substack.com/p/first-letters-emerge-from-pherc-211). Bottom: on windings 24 and 25 of the kit,
laid flat by one command in less than a minute, as far as the published segment goes.*

93% of the published segment lies within 8 voxels (75 um) of the flat windings, 77%
within 3, and there the two readings have a correlation of 0.87. The strip is cut to the
true lengths of the sheet, so letters keep their shape: nine lengths of ten differ from those on
the published segment by less than 5%.

## Flat windings of other scrolls

[![Windings 31 and 32 of PHerc. MAN B laid flat](docs/flat/PHercMANB.jpg)](docs/flat/PHercMANB.jpg)

*PHerc. MAN B, windings 31 and 32, over the whole height of the scroll, painted with
the scan. The cracks on the left, in the outer winding, come back on the right in the next.*

Papyrus shows by itself whether a surface lies on it. Where it does, its fibres are
seen, across and along, and as the strips are cut to the true lengths of the sheet, they
run straight; where the surface cuts through the sheets there are bands like the
grain of wood. And the creases of one winding come back in the next. This can be measured as well: 85% of the area of the 34 wraps that
people traced by hand in PHerc. 0139 lies within 4 voxels (38 um) of windings laid
flat like these, half of it within 1.3 voxels.

Two windings of each of the others, from the middle of the scroll and over its
whole height:

| PHerc. 0125 | PHerc. 0139 | PHerc. 0211 | PHerc. 0332 | PHerc. 0358 |
| --- | --- | --- | --- | --- |
| [![PHerc. 0125](docs/flat/PHerc0125.jpg)](docs/flat/PHerc0125.jpg) | [![PHerc. 0139](docs/flat/PHerc0139.jpg)](docs/flat/PHerc0139.jpg) | [![PHerc. 0211](docs/flat/PHerc0211.jpg)](docs/flat/PHerc0211.jpg) | [![PHerc. 0332](docs/flat/PHerc0332.jpg)](docs/flat/PHerc0332.jpg) | [![PHerc. 0358](docs/flat/PHerc0358.jpg)](docs/flat/PHerc0358.jpg) |

| PHerc. 0813 | PHerc. 0826 | PHerc. 1203 | PHerc. 1451 |
| --- | --- | --- | --- |
| [![PHerc. 0813](docs/flat/PHerc0813.jpg)](docs/flat/PHerc0813.jpg) | [![PHerc. 0826](docs/flat/PHerc0826.jpg)](docs/flat/PHerc0826.jpg) | [![PHerc. 1203](docs/flat/PHerc1203.jpg)](docs/flat/PHerc1203.jpg) | [![PHerc. 1451](docs/flat/PHerc1451.jpg)](docs/flat/PHerc1451.jpg) |

The flat windings are tifxyz surfaces, ready for VC3D and, with `sheetrays layers`,
for ink detection.

## Side by side with what there is

### villa's fitter with the team's inputs, and with these

![Cross-section of PHerc. Paris 4 with five sets of surfaces](docs/section_paris4.jpg)

*PHerc. Paris 4 at z 8,879, 2.9 mm across. White dots are where people counted the
windings, one further from dot to dot. Coloured lines are surfaces in cross-section,
with the same colour for the same winding, counted from the dot in the middle. First row:
the scan, and what villa's `fit_spiral.py` finds from the published normals alone. Second
row: what it finds when it is also given the team's own rays (the winding model) and all of
its fibre traces in this part of the scroll, or the rays, patches and marks of sheetrays
instead. Third row: the published full fit, and windings that sheetrays laid flat without
any fit.*

How often has the fitted spiral the right number of windings between two places that
people numbered?

| PHerc. Paris 4, the fitter is given; windings apart | 1 | 2 to 4 | 5 to 9 | 10 to 19 | 20 or more |
| --- | ---: | ---: | ---: | ---: | ---: |
| **z 8,750 to 8,950**, pairs of places | 156 | 375 | 461 | 625 | 432 |
| the published normals only | 85.3% | 60.8% | 31.7% | 11.4% | 13.9% |
| and the team's rays | 86.5% | 66.7% | 45.1% | 16.6% | 0.7% |
| and the team's rays and fibre traces | 87.8% | 73.6% | 59.2% | 40.6% | 7.6% |
| and these, and the team's checked patches and marks | 89.1% | 62.9% | 51.0% | 24.5% | 1.4% |
| the same, with the team's own outer shell and winding count | 87.8% | 57.6% | 33.4% | 12.2% | 1.2% |
| and the rays of sheetrays | 88.5% | 73.1% | 52.9% | 25.8% | 5.8% |
| and the rays, patches and marks of sheetrays | **93.6%** | **88.8%** | **90.7%** | **90.1%** | **78.7%** |
| and these, and the team's fibre traces | 93.0% | 88.0% | 87.2% | 84.0% | 76.2% |
| the rays, patches and marks of sheetrays, with its tables measured on PHerc. 0139 alone | 94.2% | 86.7% | 77.9% | 77.3% | 47.2% |
| *no fit: the numbers of sheetrays themselves* | 96.6% | 94.4% | 93.4% | 93.6% | 79.2% |
| **z 15,300 to 15,500**, pairs of places | 155 | 373 | 446 | 640 | 749 |
| and the team's rays and fibre traces | 83.2% | 63.3% | 56.5% | 36.2% | 2.9% |
| and the rays, patches and marks of sheetrays | **95.5%** | **87.7%** | **86.3%** | **89.1%** | **86.5%** |
| *no fit: the numbers of sheetrays themselves* | 95.2% | 90.7% | 90.8% | 94.1% | 93.2% |

Each fit is a short one, 1,201 steps on a CPU, with the same centre line and, but for the
one line that says so, with the outer shell and the winding count of sheetrays. Patches
and fibres are drawn more often than by default, theirs and ours alike, as so few
sections would hardly get any. The lines on which people counted are what is asked here,
so no fit was given them. The last line of each part leaves out the few pairs, 2% and
6%, where no sheet is seen at one of the two places.

It is the numbers on the patches that make the difference: the rays alone do little
better than the team's, and the team's fibre traces on top of all three add nothing.
The team's patches say that a piece lies on one winding, but not on which, so the fitter
goes by where its spiral happens to be, and in so short a fit that is often the wrong
one. This is no verdict on those patches. The team's full fit had them for 41,295 steps,
and comes out about as good as the numbers of sheetrays, as the next part shows.

Two small tables in sheetrays say how often sheets are left out of the published
surfaces, and they were measured partly on nine layers of this very scroll
([method](docs/method.md)). So the first part has a line with both tables measured on
PHerc. 0139 alone, a scroll with other sheets and other gaps. That costs something, most
of all beyond 20 windings, but 77% at 10 to 19 windings is still far more than the
41% of the team's rays and fibre traces.

The same for PHerc. 0139, where the team's data has no such rays, fibre traces or
numbered patches to compare with:

![Cross-section of PHerc. 0139 with four sets of surfaces](docs/section.jpg)

*PHerc. 0139 at one height, 2.9 mm across. Top: the wraps that people traced; and the
spiral that the fitter finds from the published normals. Bottom: the one that it
finds with the inputs of sheetrays; and the windings of sheetrays without any fit.*

| PHerc. 0139, the fitter is given; windings apart | 1 | 2 to 4 | 5 to 9 | 10 to 19 |
| --- | ---: | ---: | ---: | ---: |
| pairs of places | 38,595 | 72,742 | 50,192 | 4,832 |
| the published normals only | 79.7% | 61.9% | 42.1% | 30.8% |
| and the rays of sheetrays | 80.8% | 69.5% | 59.8% | 46.7% |
| and the rays, patches and marks of sheetrays | 85.1% | 79.1% | 68.4% | 53.4% |

The wraps that people traced are what is asked here, and no fit was given them. They
are, though, one of the two places where the tables of sheetrays were measured (see
[method](docs/method.md)). The gain is smaller here than in Paris 4. Beyond five windings
the rays bring about two thirds of it, and the patches the rest.

### The published full fit of PHerc. Paris 4

The Scroll Prize team's full fit took 41,295 steps on a graphics card and was given
verified patches, traced fibres, the winding model and every line on which people
counted windings. sheetrays was given none of these; only its two small tables of how often
sheets are left out were measured partly with that fit, on nine of 98 layers
([method](docs/method.md)). Both are compared with the people's lines, from end to
end:

| Line begins at winding | Lines | Windings, people | published fit | sheetrays | Lines right, published fit | sheetrays |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 10 to 40 | 81 | 1,049 | 1,052 | 1,050 | 98% | 95% |
| 40 to 60 | 74 | 452 | 475 | 455 | 76% | 77% |
| 60 to 80 | 30 | 95 | 99 | 100 | 83% | 83% |
| 80 to 100 | 39 | 152 | 136 | 152 | 56% | 64% |
| 100 on | 14 | 50 | 48 | 52 | 64% | 86% |

A line counts as right if it has as many windings, from end to end, as people
say; where it begins is told by the published fit. From winding 40 outward people
count 749 windings, the fit comes to 758 and sheetrays to 759. Mind that the fit
was made with the very lines on which it is checked here.

Another check needs no marks at all: who goes along a visible sheet stays on one
winding. 5 mm further along a sheet the published fit is on another winding, by
more than one, in 2% of the cases at windings 10 to 40 and in 6 to 9% from 60
outward.

![The published fit and the numbered sheets at a crease](docs/crease.jpg)

*Why the two differ, at z 13,488: a smooth spiral cannot follow a crease this
sharp and cuts across the sheets. The numbered lines stay on theirs.
Not that they are perfect: along some sheets the number slips by one. (The kit
counts six windings less than the fit here, as the innermost ones cannot be seen.)*

### `settle`: a fitted surface moved onto its sheet

![A winding of the published fit before and after](docs/settle.jpg)

*Winding 82 of the published full fit, painted with the scan, and the windings about
it in cross-section: left as published, right after `sheetrays settle`.*

A fit is smooth, so further out its surfaces lie beside their sheets more often than
on them, and ink detection looks where the surface is. `settle` moves any tifxyz
surface, across itself, onto the sheet that the prediction shows next to it.

| Winding of the published fit | 20 | 30 | 40 | 50 | 60 | 70 | 80 | 90 | 100 | 110 | 120 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| On a sheet, as published | 54% | 42% | 50% | 32% | 36% | 23% | 22% | 28% | 24% | 27% | 30% |
| after `settle` | 84% | 80% | 80% | 64% | 70% | 55% | 57% | 63% | 61% | 60% | 60% |

Whether it is the right sheet can be checked on PHerc. 0139. Of 18,083 places on
the wraps that people traced, 69% lie within 4 voxels (38 um) of the fit above, and
86% once it is settled; half of them within 1.2 voxels instead of 2.4. Windings that are
given together are kept apart, so that no two of them end on the same sheet.

## What a kit holds

| Input of `fit_spiral.py` | Published for PHerc. Paris 4 | sheetrays, for any scroll |
| --- | --- | --- |
| patches, and marks that say on which winding each is | traced, checked and numbered by people | cut from the numbered sheets |
| `winding_inference`: how many windings lie between two points | a neural model on GPUs, seeded on an existing fit | counted, then corrected by the numbers |
| `spiral_outward_sense` | "No automated method determines it" ([tutorial](https://scrollprize.org/tutorial_spiral)) | read off the surfaces |
| outer shell, `num_windings` | a mesh and a count made for this scroll | taken from the numbers; the shell is 1.4% of the radius away from theirs (median) |
| surface tracks | villa's extractor, on a GPU | thinned from the surfaces, on a CPU |
| input manifest | written by hand | written |

The numbers are useful without a fit too: to see where a traced segment belongs, to
put segments in order, to notice that one jumped to the next sheet, or to find where
a fit has left the sheets. `sheetrays winding KIT Z Y X` tells the winding of any
place.

## How far to trust the numbers

**PHerc. Paris 4.** All pairs of marks along the lines on which people counted, by how
many windings lie between them:

| Windings apart | 1 | 2 to 4 | 5 to 9 | 10 to 19 | 20 to 60 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Pairs of marks | 1,845 | 4,165 | 3,862 | 3,560 | 2,395 |
| Right | 95.4% | 91.7% | 89.1% | 91.6% | 93.6% |
| At most one off | 99.8% | 98.9% | 97.4% | 96.3% | 99.2% |

And do places on one sheet get one number?

| What lies on one sheet | Number | Places checked | With the number of the sheet | At most one off |
| --- | ---: | ---: | ---: | ---: |
| points that people marked as on one sheet | 125 | 5,291 | 97.2% | 99.5% |
| patches that the team grew and checked | 597 | 6,723 | 93.1% | 99.2% |
| patches that people made by hand | 38 | 14,064 | 86.5% | 98.6% |
| fibres that people followed, up to several turns long | 645 | 11,831 | 54.2% | 83.1% |

The last line is the weak spot. Most of these fibres run on for a long way, up
the scroll or round it, beyond winding 60, and on the way the number wobbles by
one. The published fit is smooth and steadier there: where both have a number, on
160 of these fibres, it stays on one winding at 85% of the places and sheetrays at
57%. So the numbers are the better guide to how many windings lie in between, and a
fit to what belongs together over a long way. The kits are made to give the one to
the other.

**PHerc. 0139, which has no published fit.** People traced 37 wraps one after another,
w023 to w059, which string together to one long sheet; 34 of them do so without
a jump.

| Windings apart | 1 | 2 to 4 | 5 to 9 | 10 to 19 |
| --- | ---: | ---: | ---: | ---: |
| Right | 83.5% | 79.9% | 74.5% | 62.4% |
| At most one off | 99.0% | 98.4% | 97.5% | 96.6% |

Errors sit where sheets are pressed together. Neighbouring wraps that are more
than 12 voxels (115 um) apart are told right in 88 to 90% of the cases, those
less than 8 voxels apart in only 31%: there the surface prediction shows two
sheets as one, and only the weight of the papyrus tells.

**Six scrolls with no windings to compare with.** [ATLAS-15k](https://huggingface.co/datasets/Qualzz20/ATLAS-15k)
by Samir Lerognon holds pieces of single sheets, some 4 mm wide, that were traced in 28
scrolls. Nobody knows on which winding they are, but each is on one. Twelve places
on every piece, with PHerc. 0139 for comparison:

| Scroll | Pieces of sheet | Places checked | With the number of the piece | At most one off |
| --- | ---: | ---: | ---: | ---: |
| PHerc. 0125 | 1,035 | 10,965 | 89.0% | 97.5% |
| PHerc. 0139 | 1,178 | 13,591 | 95.6% | 99.6% |
| PHerc. 0211 | 103 | 1,152 | 91.9% | 99.2% |
| PHerc. 0358 | 86 | 945 | 86.1% | 98.0% |
| PHerc. 0813 | 569 | 5,601 | 85.1% | 95.0% |
| PHerc. 0826 | 611 | 6,638 | 90.3% | 97.9% |
| PHerc. 1203 | 807 | 8,475 | 90.0% | 97.7% |

So the number seldom jumps within such a piece. Whether the count from one sheet to the
next is right this cannot tell.

**Which way a scroll turns.** Seen from the top every scroll shows the same spiral, so the
catalogue settles the sense where it says which end of the volume is the top. It does for
twelve of the 18 scrolls that were tried. sheetrays reads the same sense off the surfaces of
eleven of them, leaves one open (1218), and gets none wrong. Where the catalogue does not
say, it gives a first answer: 0125 CW, 0332 ACW, 1203 CW, 1451 CW, 0846A CW; only MAN 5 stays open. For
seven of the scrolls no centre line is published; two centres placed by eye were enough.

**Limits.**

- **Numbers are good over some distance, not absolutely.** Where the count slips by one, everything further out is one off as well. In the outer third of a scroll take a number as "this winding or one next to it".
- **Creases are the worst place.** The surface prediction ends at a sharp fold, and the count across it can be off by one or two, as in the picture above.
- **Two scrolls could be checked against counted windings.** For the others there are none. `facts.json` in every kit says which share of the evidence agrees with the numbers.
- **The innermost windings** are often too broken to be seen. The count then begins with the first that shows.
- **The fits above are short ones** on 200 sections, as there was no GPU at hand. What the inputs do for a full fit remains to be seen.
- A large scroll takes up to 7 GB of memory.

## How it works

Lines of sheet in planes across the scroll are the nodes of a graph, and links between
them say how many windings lie between two of them: none along a sheet, as many as were
counted along rays that run across the sheets, one or more between neighbours. Where a
scroll is pressed together the prediction leaves sheets out, and nothing in it tells.
But the papyrus is still in the scan, so sheetrays weighs it: a gap that holds the
papyrus of three sheets hides two. Then every line gets the number that contradicts as
few links as possible, by least squares and minimum cuts, as in phase unwrapping.
[More about it, and about the little that was learnt from known windings.](docs/method.md)

## Use

`build` finds the newest m7 surfaces, the scan and the centre line of a scroll in
the [open-data bucket](https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/index.html)
and reads them chunk by chunk; nothing has to be downloaded first. On four CPU cores
PHerc. 0332, the smallest scroll here, takes 7 minutes and 3 GB of memory from nothing
to the finished kit; the large ones take an hour or more, and up to 7 GB. An
interrupted run goes on where it stopped. For your own volumes give `--surfaces`
(a zarr v2 mask of the recto surfaces) and `--umbilicus` (villa's JSON format).

| File of a kit | What it is |
| --- | --- |
| `strands.npz` | every visible line of sheet in planes 48 voxels apart, with its winding: what `unroll` and `patches` work from |
| `winding_map.npz` | about which winding any place is on, also where no sheet is seen |
| `spiral-inputs.json` | `--inputs` of `fit_spiral.py` |
| `winding_inference/` | the rays, in villa's store format |
| `outer_shell/` | the last winding as a tifxyz surface |
| `umbilicus.json`, `lasagna/` | the centre line, and the description of the published sheet normals; fetch the arrays beside it into the same folder |
| `facts.json` | sense, number of windings, and how well the evidence agrees |

Windings are counted as the fitter does: from the inside out, a new one on the
positive x axis of the scan for a scroll that turns CW, on the negative one for
ACW. Where the innermost windings are too broken to see, the count starts later
than the scroll does.

To start a fit:

```bash
sheetrays patches kits/PHerc0139 --z 5030 5230 --out cut
vc_object_ingest --db scroll.vcobj --author me --surface kits/PHerc0139/outer_shell \
    --surface cut --point-collections cut/abs_winding.json
python fit_spiral.py --inputs kits/PHerc0139/spiral-inputs.json \
    --object-store scroll.vcobj --cache cache
```

To look at flat windings, or at any other tifxyz surface:

```bash
sheetrays unroll kits/PHercParis4 20 31 --out flat
sheetrays paint flat INK.zarr/1 --out ink.tif                        # 9.6 um voxels
sheetrays paint flat SCAN.zarr/3 --scale 2 --depth 2 --mean --out papyrus.tif
```

`paint` takes any zarr v2 volume of the scroll; `--scale` is the size of its voxels
in voxels of the kit, which are those of `fitted_volume` in `facts.json`.

To look for ink on them:

```bash
sheetrays unroll kits/PHerc0211 24 25 --z 7000 9800 --out flat
sheetrays layers flat SCAN.zarr/0 --out layers.zarr  # the scan in 21 layers about the surface
python -m vesuvius.ink_detection.inference.infer layers.zarr MODEL.pth ink.tif  # villa's program
VILLA=villa python evaluation/read_ink.py layers.zarr MODEL.pth --out ink.tif   # without a GPU
```

The layers run from the outside in, as they do in the published segments, on which the
models were trained. In the other direction the letters above vanish.

`sheetrays turn SCROLL` tells only which way a scroll turns, in a minute or so, and
`sheetrays tracks KIT --z BEGIN END --out tracks.dbm` writes surface tracks in
villa's format.

## Reproduce

```bash
git clone --single-branch https://github.com/hau1123/sheetrays && cd sheetrays
pip install '.[evaluation]' && cd evaluation

sheetrays build PHercParis4 --out ../kits/PHercParis4
python paris4_whole.py ../kits/PHercParis4 --out ../results/paris4_whole.json
python paris4_fit.py ../kits/PHercParis4 --out ../results/paris4_fit.json
python paris4_settle.py ../kits/PHercParis4 --out ../results/paris4_settle.json
python paris4_map.py ../kits/PHercParis4 --out ../results/paris4_map.json
for n in 20 40 60 80 100 120; do sheetrays unroll ../kits/PHercParis4 $n $n --out flat_$n; done
python paris4_ink.py ../kits/PHercParis4 flat_* --out ../results/paris4_ink.json
sheetrays unroll ../kits/PHercParis4 82 83 --out flat_82_83
python paris4_ink.py ../kits/PHercParis4 flat_82_83 --picture ../docs/ink.jpg \
    --part 420 1500 3800 6200
sheetrays build PHerc0139 --out ../kits/PHerc0139
python pherc0139_whole.py ../kits/PHerc0139 --out ../results/pherc0139_whole.json
python pherc0139_flat.py ../kits/PHerc0139 --out ../results/pherc0139_flat.json
python atlas.py ../kits/* --out ../results/atlas.json
python figure_letters.py ../kits/PHerc0211 flat ink.tif --out ../docs/letters.jpg   # after the
                                                  # commands under "To look for ink on them"
python missed_sheets.py ../kits/PHercParis4 ../kits/PHerc0139 \
    --out ../results/missed_sheets.json   # the tables of odds.py, and those of each scroll alone
python turns.py ../kits/* centres/* --out ../results/turns.json
python figures.py ../kits/* --out ../docs/overview.jpg
./fits.sh ../kits/PHercParis4 8750 8950 3400 marks ../fits   # villa's fitter with every
                                                  # set of inputs; more in the script
python figure_section.py --help; python figure_settle.py --help; python figure_fit.py --help
```

Everything that is not in this repository is fetched from the open-data bucket.
`pytest tests` checks every step on scrolls drawn with known windings, and, if
villa's `spiral-fitting` is on the Python path, that its own loader reads the rays.

## Related work

- [HerculeX](https://github.com/adambetka2/HerculeX) starts from the same surfaces,
  finds whole windings with minimum cuts slab by slab, and joins them to one strip.
- [windcon](https://github.com/praysimanjuntak/windcon),
  [winding-sync](https://github.com/abundantjoe/winding-sync),
  [winding-phase](https://github.com/millerandmuller/winding-phase) and
  [winding-field](https://github.com/LimeGS/winding-field) find relative windings for
  a fit or a mesh, from sheet arcs, counted layers, a wrapped phase and a field.
- villa's own [`vc_wgraph`](https://github.com/ScrollPrize/villa/blob/main/vesuvius/docs/wgraph-quickstart.md)
  solves for the windings of traced fibres on a GPU.
- The recipe that read [PHerc. 343](https://github.com/Nieuwlaar/pherc343-first-letters)
  snaps a fit to the surface prediction as well, and
  [spiral-winding-audit](https://github.com/TAUIL-Abd-Elilah/spiral-winding-audit)
  parts windings that such a step has put on one sheet. `settle` moves all windings
  that it is given together, and keeps them apart from the start.

What sheetrays adds is the weighing of papyrus where the prediction leaves sheets
out, a check against people's counts from end to end of two scrolls, and all inputs
of the official fitter at once.

## Licence and credits

MIT. Scans, surface and ink predictions, the published fit and all annotations are
the work of the [Vesuvius Challenge](https://scrollprize.org) and come under its
own terms. The text in PHerc. 211 was found by Priyank Aranke; Reader V4 is by Domenico
Russo, ATLAS-15k by Samir Lerognon (both MIT). The code and this text were written with
Claude (Anthropic).
