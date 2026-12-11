"""Export the legacy G300 RAMSES star catalog as a threaded GPU bounding-box tree."""
from pathlib import Path
import struct
import numpy as np
from scipy.io import FortranFile

snapshot = Path("data/G300/output_00509")
output = Path("renders/g300_00509")
info = {}
for line in (snapshot / "info_00509.txt").read_text().splitlines():
    if "=" in line:
        key, value = line.split("=", 1)
        info[key.strip()] = value
boxlen = float(info["boxlen"])
with (output / "density.amrv").open("rb") as f:
    header = struct.unpack("<8sBBBQQQQffff", f.read(59))
size, *center = header[-4:]
header_star_count = int((snapshot / "header_00509.txt").read_text().split("Total number of star particles")[1].split()[0])
# Illustrative V-band mass-to-light ratios per unit current stellar mass.
age_grid_myr = np.array([3, 10, 100, 1000, 10000])
mlv_grid = np.array([0.012, 0.025, 0.16, 0.85, 3.0])
time_myr = float(info["unit_t"]) / (365.25 * 86400 * 1e6)
mass_msun = float(info["unit_d"]) * float(info["unit_l"])**3 / 1.98847e33
ages = []
stars = []
identified = 0
for cpu in range(1, int(info["ncpu"]) + 1):
    path = snapshot / f"part_00509.out{cpu:05d}"
    with FortranFile(path, "r") as f:
        for _ in range(8):
            f.read_record("u1")
        pos = np.column_stack([f.read_reals("<f8") for _ in range(3)])
        for _ in range(3):
            f.read_record("u1")
        mass = f.read_reals("<f8")
        ids = f.read_ints("<i4")
        f.read_record("u1")  # refinement level
        birth = f.read_reals("<f8")
    star = (birth > 0) & (ids > 0) & (ids <= header_star_count)
    identified += star.sum()
    local = (pos / boxlen - center) / size
    keep = star & (np.abs(local) <= 0.5).all(axis=1)
    age = (float(info["time"]) - birth[keep]) * time_myr
    if not np.isfinite(age).all() or np.any(age < 0):
        raise ValueError(f"Invalid stellar ages in {path}")
    ages.append(age)
    mlv = np.exp(np.interp(np.log(np.maximum(age, age_grid_myr[0])),
                           np.log(age_grid_myr), np.log(mlv_grid)))
    lv = mass[keep] * mass_msun / mlv
    stars.append(np.column_stack((local[keep], lv)))
catalog = np.concatenate(stars)
print(f"Selected {identified} formed positive-ID particles; {len(catalog)} in cutout", flush=True)
if not len(catalog):
    raise ValueError("No selected stars in cutout")
age = np.concatenate(ages)
exposure = np.median(catalog[:, 3])
print(f"Age range {age.min():.3f} to {age.max():.3f} Myr; median V luminosity {exposure:.4g} solar")
catalog[:, 3] /= exposure
# All addresses count 8-byte words. Each box is followed by its children
# or by packed (x,y,z,relative V luminosity) records for a leaf.
payload = bytearray()
sigma = 0.000275

def emit(points):
    offset = len(payload)
    payload.extend(bytes(32))
    lo = points[:, :3].min(axis=0)
    hi = points[:, :3].max(axis=0)
    count = len(points)
    if count <= 12:
        payload.extend(points.astype("<f4").tobytes())
    else:
        axis = np.argmax(hi - lo)
        mid = count // 2
        ordered = points[np.argpartition(points[:, axis], mid)]
        emit(ordered[:mid])
        emit(ordered[mid:])
        count = 0
    struct.pack_into("<6fII", payload, offset, *(lo-3*sigma), *(hi+3*sigma),
                     len(payload)//8, count)

emit(catalog)
dest = output / "stars_bvh.amrv"
with dest.open("wb") as f:
    f.write(struct.pack("<8sBBBQQQQffff", b"AMR-VIEW", 0,2,0,len(payload)//8,0,len(catalog),0,size,*center))
    for value in (b"G300", b"star-bvh-v1", b"relative V luminosity"):
        f.write(struct.pack("<Q",len(value)) + value)
    f.write(payload)
