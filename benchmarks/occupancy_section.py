"""Inspect a physical x-z section of an unthresholded fine SPH occupancy field."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
import numpy as np
from scipy.ndimage import label

from physicalai_engine.detail import AXES, IMPACT, PITCH, occupancy
from physicalai_engine.trajectory import Trajectory

EXAMPLE = Path(__file__).resolve().parent / "test02/splash/section/fine-frame-024.npz"
XMIN, XMAX = .344, 1.144
HIGH = .30


def measure(field):
    rows = []
    for threshold in (.05, .10, .15, .20, .25, .30, .35, .40, .45, .50):
        wet = field >= threshold
        labels, n = label(wet)  # global six-connectivity, before ROI restriction
        main = labels == np.bincount(labels.ravel())[1:].argmax() + 1 if n else wet
        row = {"threshold": threshold}
        for prefix, mask in (("all", wet), ("connected", main)):
            z = AXES[2][np.nonzero(mask & IMPACT)[2]]
            row[prefix + "_voxels_above_30cm"] = int((z >= HIGH).sum())
            row[prefix + "_top_m"] = round(float(z.max()), 4) if z.size else None
        rows.append(row)
    return rows


def plot(xyz, field, plane_y, time, output):
    x, y, z = AXES
    if not y[0] <= plane_y <= y[-1]:
        raise ValueError("Section plane is outside the sampled grid")
    right = int(np.clip(np.searchsorted(y, plane_y), 1, len(y)-1))
    section = field[:, right-1] + (field[:, right]-field[:, right-1])*((plane_y-y[right-1])/PITCH)
    near = (np.abs(xyz[:,1]-plane_y) <= PITCH/2) & (xyz[:,0] > XMIN) & (xyz[:,0] < XMAX)
    sx = (x > XMIN) & (x < XMAX)
    sy = np.abs(y-.5) < .35
    style = {0.30: "#b45213", 0.50: "#762664"}
    colors = LinearSegmentedColormap.from_list("occupancy",
             ["#f7faf8", "#d8e9e2", "#9bcdbe", "#50a798", "#247b79", "#064a51"])
    fig, (ax, profile) = plt.subplots(1, 2, sharey=True, figsize=(9, 5.4),
                                      gridspec_kw={"width_ratios": [1.55, 1]})
    fig.subplots_adjust(left=.085, right=.98, bottom=.24, top=.82, wspace=.12)
    im = ax.pcolormesh(x, z, section.T, shading="nearest", cmap=colors, vmin=0, vmax=1)
    for level, color in style.items():
        if section.min() < level < section.max():
            ax.contour(x, z, section.T, levels=[level], colors=[color], linewidths=1.5)
    ax.scatter(xyz[near,0], xyz[near,2], s=14, marker="o", facecolors="none",
               edgecolors="#243b50", linewidths=.9)
    if .295 <= plane_y <= .698:
        ax.add_patch(Rectangle((.6635,0),.161,.161, facecolor="#c2beb1",edgecolor="#716e65"))
    ax.set(xlim=(XMIN,XMAX), ylim=(0,1.20), xlabel="x along tank (m)", ylabel="Height above floor (m)")
    ax.set_title(f"Section at y = {plane_y:.3f} m", loc="left", fontsize=11)
    profile.plot(section[sx].max(axis=0), z, color="#176964", lw=2, label="Centre section" if plane_y==.5 else "Selected section")
    profile.plot(field[sx][:,sy].max(axis=(0,1)), z, color="#68757c", ls="--", lw=1.5,
                 label="Full impact-region width")
    for level, color in style.items():
        profile.axvline(level, color=color, lw=.8, alpha=.85)
    for a in (ax, profile):
        a.axhline(HIGH, color="#727c80", linestyle=":", lw=.9)
        a.spines[["top","right"]].set_visible(False)
    profile.set_title("Strongest signal at each height",loc="left",fontsize=11)
    profile.set(xlim=(0, max(1.1,1.05*float(field[sx][:,sy].max()))),xlabel="Maximum occupancy")
    profile.legend(loc="upper right",frameon=False,fontsize=8)
    fig.suptitle(f"Fine SPH   /   obstacle section at {time:.3f} s",x=.085,ha="left",fontsize=16)
    cb_ax=fig.add_axes([.085,.060,.25,.025])
    colorbar=fig.colorbar(im,cax=cb_ax,orientation="horizontal",extend="max",ticks=[0,.25,.5,.75,1])
    colorbar.ax.set_title("Continuous occupancy",loc="left",fontsize=9)
    fig.legend(handles=[Line2D([],[],marker="o",ls="",mfc="none",mec="#243b50",label="Fine particles in 25 mm slab")]
               + [Line2D([],[],color=c,label=f"{v:.1f} contour") for v,c in style.items()],
               loc="lower right",bbox_to_anchor=(.99,.04),frameon=False,ncol=3,fontsize=8)
    fig.savefig(output,dpi=160,facecolor="white")
    plt.close(fig)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input",type=Path,default=EXAMPLE)
    p.add_argument("--time",type=float,default=.60)
    p.add_argument("--y",type=float,default=.50)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    with Trajectory(a.input) as replay:
        hits=np.flatnonzero(np.isclose(replay.time,a.time,rtol=0,atol=1e-8))
        if len(hits)!=1:
            raise ValueError("Requested physical time must match one saved frame")
        points=replay.frame(int(hits[0]))
        field=occupancy(points,replay.spacing,replay.volume)
    a.out.mkdir(parents=True,exist_ok=True)
    plot(points,field,a.y,a.time,a.out/"section.png")
    rows=measure(field)
    with (a.out/"connectivity.csv").open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=rows[0],lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


if __name__=="__main__":
    main()
