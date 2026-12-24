#!/bin/bash
# The fits of villa's fitter that the README compares, on a part of a scroll:
#
#   export VILLA=/path/to/villa
#   ./fits.sh ../kits/PHercParis4 8750 8950 3400 marks OUT
#   ./fits.sh ../kits/PHercParis4 15300 15500 3400 marks OUT
#   ./fits.sh ../kits/PHerc0139 5030 5230 3000 wraps OUT
#
# The arguments are a kit, the heights, how far from the umbilicus the scroll
# reaches there, what known_windings.py is to compare with, and a folder to
# write. Needs an environment in which villa's fit_spiral.py runs. With
# FIT_SPIRAL_DEVICE=cpu a fit takes some twenty minutes on two cores.
set -e
kit=$(realpath "$1") z="$2 $3" radius=$4 known=$5
mkdir -p "$6"
out=$(realpath "$6")
cd "$(dirname "$0")"

fit() {  # NAME, which rays, and what else goes into the window
    local name=$1 rays=$2
    shift 2
    python villa_fit.py inputs "$kit" "$out/$name" --z $z --radius $radius "$@"
    (cd "$VILLA/spiral-fitting" && FIT_SPIRAL_OUT_DIR="$out/$name" \
        FIT_SPIRAL_CONFIG_OVERRIDES="$(cat "$out/$name/config-$rays.json")" \
        python fit_spiral.py --inputs "$out/$name/inputs-$rays.json" \
        --object-store "$out/$name/scroll.vcobj" --object-store-author me \
        --cache "$out/$name/cache")
}

sheetrays patches "$kit" --z $z --out "$out/cut"
fit none none
fit rays sheetrays
fit patches sheetrays --patches "$out/cut"
runs="$kit/winding_map.npz none rays patches"
if [ "$known" = marks ]; then
    # What the team publishes for PHerc. Paris 4.
    team=$out/team
    python paris4_data.py "$team" --z $z
    model="--rays model=$team/winding_inference"
    fibres="--fibres $team/fibers.afv"
    fit model model $model
    fit fibres model $model $fibres
    # The marks that say which winding it is go with the team's own count.
    cp -rs "$(realpath "$team/patches")" "$out/unnumbered"
    rm "$out/unnumbered/abs_winding.json"
    fit same model $model $fibres --patches "$out/unnumbered"
    fit checked model $model $fibres --patches "$team/patches" \
        --shell "$team/outer_shell" --windings 130
    fit both sheetrays --patches "$out/cut" $fibres
    runs="$kit/layers none rays patches model fibres same checked both"
fi
cd "$out"
python "$OLDPWD/known_windings.py" $known "$kit" $runs --out known.json
