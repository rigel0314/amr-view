"""Render the 30-second G300 gas + foreground-attenuated stars preview."""
from pathlib import Path
import shutil
import subprocess
import tempfile
import numpy as np
from g300_foreground import attenuate, payload

directory = Path("renders/g300_00509")
fps = 12
flight = np.loadtxt(directory / "path_dive_loop_tracked_5dx_20s.txt")
time = np.linspace(0, len(flight)-1, 30*fps)
poses = np.column_stack([np.interp(time, np.arange(len(flight)), col) for col in flight.T])
forward, up = poses[:, 3:6], poses[:, 6:9]
forward /= np.linalg.norm(forward, axis=1, keepdims=True)
up -= (forward*up).sum(axis=1, keepdims=True)*forward
up /= np.linalg.norm(up, axis=1, keepdims=True)

def render(mode, data, path, video, *options):
    subprocess.run(["./zig-out/bin/amr-view", "--width", "1024", "--height", "512",
                    "--framerate", str(fps), "--colormap-file", directory/"magma.cmap",
                    "--mode", mode, "--data-file", data, "--path-file", path,
                    "--video-file", video, *options], check=True)

with tempfile.TemporaryDirectory(dir=directory) as temp:
    tmp = Path(temp)
    gas = directory/"density.amrv"
    path = tmp/"path.txt"
    np.savetxt(path, poses)
    render("vr360", gas, path, tmp/"gas.mkv", "--volume-opacity=300",
           "--volume-smoothing=on", "--min-val=-1.5", "--max-val=1.0")
    nodes = np.memmap(gas, "<u4", "r", offset=payload(gas)).reshape(-1,2)
    stars = tmp/"stars.amrv"
    shutil.copyfile(directory/"stars_bvh.amrv", stars)
    words = np.memmap(stars, "<u4", "r+", offset=payload(stars))
    records = words.view("<f4")
    offsets = []
    j = 0
    while j < len(words):
        count = int(words[j+7])
        j += 8
        offsets.extend(range(j,j+4*count,4))
        j += 4*count
    offsets = np.asarray(offsets)
    intrinsic = records[offsets+3].copy()
    with (tmp/"list.txt").open("w") as playlist:
        for i, pose in enumerate(poses):
            records[offsets+3] = intrinsic
            attenuate(nodes, nodes.view("<f4"), pose[:3], records, offsets)
            np.savetxt(path, pose[None,:])
            name = f"star{i:04}.mkv"
            render("stars360", stars, path, tmp/name)
            playlist.write(f"file '{name}'\nduration {1/fps:.12f}\n")
            if i % fps == 0:
                print(f"Frame {i}/{len(poses)}", flush=True)
    out = tmp/"preview.mp4"
    subprocess.run(["ffmpeg","-v","error","-i",tmp/"gas.mkv","-f","concat","-safe","0",
                    "-i",tmp/"list.txt","-filter_complex",
                    "[0:v]format=gbrp[g];[1:v]settb=1/12,setpts=N,format=gbrp[s];[g][s]blend=all_mode=screen:all_opacity=0.72,vflip,format=yuv420p",
                    "-frames:v",str(len(poses)),"-c:v","libx264","-crf","18","-movflags","+faststart",out],check=True)
    out.replace(directory/"G300_gas_stars_extinction_preview_30s_360.mp4")
