"""Apply foreground AMR optical depth to a private copy of a stellar BVH for one pose."""
import struct
import sys
import numpy as np
from numba import njit, prange


def payload(path):
    with open(path, "rb") as f:
        if f.read(11) != b"AMR-VIEW\x00\x02\x00":
            raise ValueError("Expected AMR-VIEW 0.2")
        f.seek(59)
        for _ in range(3):
            f.seek(struct.unpack("<Q", f.read(8))[0], 1)
        return f.tell()


@njit
def transmission(nodes, values, origin, star):
    ray = star - origin
    distance = np.sqrt(np.dot(ray, ray))
    if distance == 0:
        return 1.0
    ray /= distance
    start, stop = 0., distance
    for j in range(3):
        if ray[j] == 0:
            if abs(origin[j]) > .5:
                return 1.
        else:
            a, b = (-.5-origin[j])/ray[j], (.5-origin[j])/ray[j]
            start, stop = max(start, min(a,b)), min(stop, max(a,b))
    tau = 0.
    while start < stop:
        point = origin + ray * min(start + 1e-10, (start+stop)/2)
        center = np.zeros(3)
        width = 1.
        idx = 0
        density = 0.
        while True:
            width *= .5
            octant = 0
            for j in range(3):
                above = point[j] >= center[j]
                octant |= int(above) << j
                center[j] += (.5 if above else -.5) * width
            base, mask = nodes[idx]
            if not (mask & (1 << octant)):
                break
            idx = int(base)
            for k in range(octant):
                idx += (mask >> k) & 1
            if mask & (256 << octant):
                density = values[idx,0]
                break
        end = stop
        for j in range(3):
            if ray[j] != 0:
                edge = center[j] + np.copysign(width*.5, ray[j])
                end = min(end, (edge-origin[j])/ray[j])
        if density > 0:
            level = min(1., max(0., (np.log10(density)+1.5)/2.5))
            tau += 300 * level**2 * max(0., end-start)
        start = max(start + 1e-10, end)
    return np.exp(-tau)


@njit(parallel=True)
def attenuate(nodes, values, origin, records, offsets):
    result = np.empty(len(offsets))
    for i in prange(len(offsets)):
        j = offsets[i]
        result[i] = transmission(nodes, values, origin, records[j:j+3])
        records[j+3] *= result[i]
    return result


def main():
    gas, stars, pose = sys.argv[1:]
    nodes = np.memmap(gas, '<u4', 'r', offset=payload(gas)).reshape(-1, 2)
    words = np.memmap(stars, '<u4', 'r+', offset=payload(stars))
    offsets = []
    j = 0
    while j < len(words):
        count = int(words[j+7])
        j += 8
        offsets.extend(range(j, j+4*count, 4))
        j += 4*count
    origin = np.loadtxt(pose)[:3]
    t = attenuate(nodes, nodes.view('<f4'), origin, words.view('<f4'), np.asarray(offsets))
    words.flush()
    print(f"Transmission percentiles (10,50,90): {np.percentile(t,[10,50,90])}; stars: {len(t)}")


if __name__ == "__main__":
    main()
