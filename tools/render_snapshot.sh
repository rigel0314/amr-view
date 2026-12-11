#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."

snapshot=$1
snapshot_dir=$2
info="$snapshot_dir/info_${snapshot}.txt"
output_dir=$3
python_bin=${PYTHON:-.venv/bin/python}

# Coordinates and cutout size are fractions of the simulation box.
size=0.125
camera_radius=${CAMERA_RADIUS:-0.53}
camera_end_radius=${CAMERA_END_RADIUS:-0.16}
elevation_deg=${CAMERA_ELEVATION:-45}
sweep_deg=${CAMERA_SWEEP:-360}
duration=${DURATION:-20}
framerate=30
colormap=${COLORMAP:-magma}
quantity=$4
case "$quantity" in
    density) unit='mp/cm**3'; lower=-2; upper=2 ;;
    temperature_over_mu) unit=K; lower=2; upper=7 ;;
    *) printf 'Unknown quantity: %s\n' "$quantity" >&2; exit 1 ;;
esac
min_val=${MIN_VAL:-$lower}
max_val=${MAX_VAL:-$upper}

if [[ ! -d "$snapshot_dir" ]]; then
    printf 'Snapshot directory not found: %s\n' "$snapshot_dir" >&2
    exit 1
fi

missing=0
if [[ ! -s "$info" ]]; then
    printf 'Missing metadata: %s\n' "$info" >&2
    exit 1
fi

ncpu=$(awk -F= '$1 ~ /^[[:space:]]*ncpu[[:space:]]*$/ {print $2 + 0; exit}' "$info")
if [[ ! "$ncpu" =~ ^[1-9][0-9]*$ ]]; then
    printf 'Could not read ncpu from %s\n' "$info" >&2
    exit 1
fi

for field in amr hydro; do
    count=0
    for ((rank = 1; rank <= ncpu; rank++)); do
        printf -v rank_id '%05d' "$rank"
        if [[ ! -s "$snapshot_dir/${field}_${snapshot}.out${rank_id}" ]]; then
            count=$((count + 1))
        fi
    done
    if ((count > 0)); then
        printf 'Missing or empty %s files: %d of %d\n' "$field" "$count" "$ncpu" >&2
        missing=1
    fi
done
if ((missing)); then
    exit 1
fi

if ! "$python_bin" -c 'import yt, numba, tqdm, scipy, pandas, f90nml' 2>/dev/null; then
    printf 'Python dependencies are missing from %s.\n' "$python_bin" >&2
    printf '%s\n' 'Set PYTHON to a configured interpreter, or run:' \
        '  python3 -m venv .venv' \
        '  .venv/bin/python -m pip install yt numba tqdm scipy pandas f90nml' >&2
    exit 1
fi
if [[ ! -x zig-out/bin/amr-view ]]; then
    zig build -Doptimize=ReleaseFast
fi

mkdir -p "$output_dir"
amrv="$output_dir/$quantity.amrv"
path="$output_dir/path_disk_zup_${elevation_deg}el_${sweep_deg}deg_${duration}s.txt"
cmap="$output_dir/$colormap.cmap"

"$python_bin" tools/create_cutout_svo.py "$info" \
    --center 0.5 0.5 0.5 --size "$size" \
    --field "gas.$quantity" "$unit" --weight gas.cell_mass Msun \
    --output "$amrv"

# Convert the simulation center into coordinates relative to the actual cutout.
target=$("$python_bin" - "$amrv" <<'PYTHON'
import struct
import sys
with open(sys.argv[1], "rb") as stream:
    stream.seek(8 + struct.calcsize("<BBBQQQQ"))
    size, *center = struct.unpack("<ffff", stream.read(16))
print(*( (0.5 - value) / size for value in center ))
PYTHON
)
read -r tx ty tz <<< "$target"
awk -v tx="$tx" -v ty="$ty" -v tz="$tz" -v start="$camera_radius" -v end="$camera_end_radius" \
    -v elevation="$elevation_deg" -v sweep="$sweep_deg" \
    -v duration="$duration" -v framerate="$framerate" 'BEGIN {
    frames = int(duration * framerate + 0.5)
    if (frames < 2) exit 1
    pi = atan2(0, -1)
    tilt = elevation * pi / 180
    horizontal = cos(tilt)
    vertical = sin(tilt)
    for (frame = 0; frame < frames; frame++) {
        t = frame / (frames - 1)
        angle = (-22.5 + sweep * t) * pi / 180
        radius = end + (start - end) * (1 - t)^2
        x = cos(angle)
        y = sin(angle)
        # Camera up is the normalized projection of world +Z onto the image plane.
        printf "%.9f %.9f %.9f %.9f %.9f %.9f %.9f %.9f %.9f\n", \
            tx + radius * horizontal * x, ty + radius * horizontal * y, tz + radius * vertical, \
            -horizontal * x, -horizontal * y, -vertical, \
            -vertical * x, -vertical * y, horizontal
    }
}' > "$path"

"$python_bin" tools/create_colormap.py --colormap "$colormap" --output "$cmap"

video="$output_dir/${quantity}_zup_${colormap}_${elevation_deg}el_${sweep_deg}deg_${duration}s_upright.mkv"
raw_video=$(mktemp "$output_dir/.amr-render.XXXXXX")
trap 'rm -f -- "$raw_video" "$raw_video.mkv"' EXIT

./zig-out/bin/amr-view \
    --data-file "$amrv" --path-file "$path" \
    --colormap-file "$cmap" \
    --min-val="$min_val" --max-val="$max_val" \
    --video-file "$raw_video.mkv" \
    --width 1920 --height 1080 --framerate "$framerate"

# The normal projection maps camera up toward increasing image row indices.
filters=(-vf vflip)
if [[ "$quantity" == temperature_over_mu ]]; then
    legend="$output_dir/temperature_over_mu_legend.png"
    "$python_bin" - "$cmap" "$legend" "$min_val" "$max_val" <<'PYTHON'
import sys
from PIL import Image, ImageDraw, ImageFont
from matplotlib import font_manager

palette, output, lo, hi = sys.argv[1:]
legend = Image.new("RGB", (432, 88), "#101014")
draw = ImageDraw.Draw(legend)
font = ImageFont.truetype(font_manager.findfont("DejaVu Sans"), 20)
draw.text((16, 4), "T/μ [K]", font=font)
with open(palette, "rb") as stream:
    strip = Image.frombytes("RGBA", (256, 1), stream.read())
legend.paste(strip.convert("RGB").resize((400, 15)), (16, 36))
for i in range(6):
    exponent = float(lo) + (float(hi) - float(lo)) * i / 5
    draw.text((16 + i * 399 / 5, 56), f"1e{exponent:g}", font=font,
              anchor=("lt" if i == 0 else "rt" if i == 5 else "mt"))
legend.save(output)
PYTHON
    filters=(-i "$legend" -filter_complex '[0:v]vflip[v];[v][1:v]overlay=W-w-24:H-h-24')
fi
ffmpeg -y -v error -i "$raw_video.mkv" "${filters[@]}" \
    -c:v libx264 -crf 18 -preset fast "$video"
printf 'Video written to %s\n' "$video"
