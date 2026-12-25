# How sheetrays works

**Survey.** The published surfaces are thinned to lines in planes 48 voxels apart
across the scroll and 64 apart along it. Rays run across the sheets, 96 voxels
apart, each the middle one of a bundle of 49 × 17. Between two sheets there are as
many windings as at least 15% of the bundle sees: sheets that are pressed together
in one place part again close by.

**A graph.** Cut into pieces of 48 pixels, the lines become the nodes of a graph.
Links say how many windings lie between two pieces: none where one line goes on or
two planes cross, as many as were counted along the rays, and one or more between
lines that lie side by side.

**Weighing the papyrus.** Where a scroll is pressed together the surface prediction
leaves sheets out, and nothing in it tells. But the papyrus is still in the scan. So
the grey value of the scan, less that of air, is added up across every gap and
compared with what is usual in that part of the scroll. And a sheet that is not seen
here is often seen again further on, so a gap that goes on for long between the same
two lines hides none. Both together say how likely one, two or more windings lie in
it.

**What was learnt from known windings.** Only two small tables and six numbers in
[`odds.py`](../src/sheetrays/odds.py), which say how often sheets are left out and how
much papyrus then lies in a gap. They were measured with
[`missed_sheets.py`](../evaluation/missed_sheets.py) on nine of the 98 layers of Paris 4,
with the published fit, and on the traced wraps of PHerc. 0139, half the weight for
each, and are the same for all scrolls. What they are worth on a scroll
that they were not measured on was tried as well. With both tables from PHerc. 0139 alone,
pairs of marks in Paris 4 that lie 1 / 2 to 4 / 5 to 9 / 10 to 19 / 20 to 60 windings apart are right in
95 / 89 / 85 / 88 / 88% of the cases, instead of 95 / 92 / 89 / 92 / 94%, and at most one off in
100 / 99 / 97 / 95 / 96%, instead of 100 / 99 / 97 / 96 / 99%. A fit made from them is less good as well, but still far better
than one made from the published inputs ([table](../README.md#villas-fitter-with-the-teams-inputs-and-with-these)).

**Solving.** Many links are wrong and nobody knows which, so every link that the
numbers contradict has a cost, and the sum is made small. This is phase unwrapping,
and is solved like it: least squares with changing weights first, and then minimum
cuts, each of which finds, among all sets of pieces however large, the one whose
rise or fall by one winding lowers the costs most.

**Laying flat.** A winding is drawn, by angle and height, through all lines that carry
its number, first roughly and then more and more closely. All of its lines count until
the surface is where most of them are, so that it follows a sheet however crumpled, and
only then are those left out that lie elsewhere. But wherever a sheet runs at a slant,
more papyrus lies between two places than between their angles and heights, and letters
on it look squeezed, some of them to half their size. So every node gets a place on a
plane where its neighbours are as far away as they are on the sheet
([as rigid as possible](https://diglib.eg.org/handle/10.2312/SGP.SGP07.109-116), solved with cosine
transforms), and the strip is cut again in even steps of that plane. Last it is settled
onto the sheet that the prediction shows next to it.

**Shell and count.** The numbers fill a map that knows the winding of any place,
seen or not. The fitter pins its last winding to an outer shell; the outline of the
scroll will not do for that, as outer windings are lost on some sides. So the shell
is the surface where the map reaches the last winding.

**Turn.** Followed once round the umbilicus a sheet comes back as its own neighbour,
one further out or one further in. No sheet is unbroken in the surfaces, so a whole
layer votes: an electric current is driven once round, along sheets for free and
across to the neighbour at the price of one step, and the mean number of steps
outward per turn is +1 for CW, -1 for ACW.
