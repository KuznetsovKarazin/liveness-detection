"""The figure of §6.5 of the registered note (first part), drawn from the public files figure_data_arch.csv and
figure_data_anet.csv of the evaluation: per network, the within-unit changes A_u, D_u and E11 - E00 of the ACER at 0.5 on
the test (percentage points) against the restored epoch of the checkpoint; patience 4 small filled markers, patience 12
larger open markers, drawn underneath (where the values coincide the filled marker sits inside the open one); the
three series are drawn at epoch - 0.18 (A), epoch (D) and epoch + 0.18 (E11 - E00), for legibility only; one
panel per network; one figure per registration (arch: LivenessNet and ResNet-18, PR #43; anet: the three AttackNets,
PR #44), never the five networks together. The coefficient 0.99^(88 e) is written on the top horizontal axis, as labels
of the same epochs (choice of the author: a secondary horizontal axis, not a second vertical axis). The second part of
§6.5 (per-layer moment discrepancies) consists of development quantities already public in layers.csv of the 2x2 runs
and is not drawn again here.

Writes in <output folder>: figure_arch.png, figure_arch.pdf, figure_anet.png, figure_anet.pdf (PNG at 300 dpi; PDF and
PNG with no date and no software name in the metadata). Stops with a message "STOP:" if a file lacks a column, holds an
unexpected network, a non-finite value or a number of rows other than networks x 2 patiences x 12 units.
Requires matplotlib and NumPy. Usage: python make_figure.py <public folder of the evaluation> <output folder>
"""
import csv
import math
import sys
from pathlib import Path

NETWORKS = {"arch": ("LivenessNet", "ResNet-18"), "anet": ("AttackNetV1", "AttackNetV2_1", "AttackNetV2_2")}
UNITS = 12
COLUMNS = ("network", "patience", "fold", "seed", "restored_epoch", "ema_coefficient", "augmentation_acer_pp",
           "dropout_acer_pp", "e11_minus_e00_acer_pp")
# (column, label, colour, marker, horizontal offset): colours of the validated categorical palette,
# different markers so that identity does not rest on colour alone
SERIES = (("augmentation_acer_pp", "A = E10 − E00", "#257de0", "o", -0.18),
          ("dropout_acer_pp", "D = E01 − E00", "#f47230", "s", 0.0),
          ("e11_minus_e00_acer_pp", "E11 − E00", "#00b894", "^", 0.18))


def stop(message):
    raise SystemExit("STOP: " + message)


def load(path, reg):
    with path.open(newline="", encoding="utf-8") as h:
        reader = csv.DictReader(h)
        missing = [c for c in COLUMNS if c not in (reader.fieldnames or [])]
        rows = list(reader)
    if missing:
        stop(f"{path.name}: missing columns {missing}")
    nets = NETWORKS[reg]
    if {r["network"] for r in rows} - set(nets):
        stop(f"{path.name}: networks {sorted({r['network'] for r in rows} - set(nets))} not in this registration")
    if len(rows) != len(nets) * 2 * UNITS:
        stop(f"{path.name}: {len(rows)} rows, expected {len(nets) * 2 * UNITS}")
    for r in rows:
        for c in COLUMNS[4:]:
            if not math.isfinite(float(r[c])):
                stop(f"{path.name}: non-finite {c}")
    return rows


def draw(rows, reg, out):
    import matplotlib
    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt
    matplotlib.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7, "axes.linewidth": 0.6,
                                "svg.hashsalt": "fixed", "pdf.fonttype": 42})
    nets = NETWORKS[reg]
    epochs = sorted({int(r["restored_epoch"]) for r in rows})
    ema = {int(r["restored_epoch"]): float(r["ema_coefficient"]) for r in rows}
    fig, axes = plt.subplots(1, len(nets), figsize=(2.6 * len(nets), 2.6), sharey=True, squeeze=False)
    for ax, net in zip(axes[0], nets):
        ax.axhline(0.0, color="#9c9c9c", linewidth=0.6, zorder=0)
        ax.grid(axis="y", color="#e6e6e6", linewidth=0.5, zorder=0)
        for col, label, color, marker, dx in SERIES:
            # first patience 12 (open, larger), then patience 4 (filled, smaller) on top: where the two patiences give
            # the same value the filled marker sits inside the open one and neither is hidden
            for patience, filled, size in (("12", False, 30), ("4", True, 12)):
                pts = [(int(r["restored_epoch"]) + dx, float(r[col])) for r in rows
                       if r["network"] == net and r["patience"] == patience]
                ax.scatter([p[0] for p in pts], [p[1] for p in pts], s=size, marker=marker, linewidths=0.8,
                           facecolors=color if filled else "none", edgecolors=color, zorder=3 if filled else 2,
                           label=f"{label}, patience {patience}")
        ax.set_title(net, fontsize=8)
        ax.set_xlabel("restored epoch")
        ax.set_xticks(epochs)
        top = ax.secondary_xaxis("top")
        top.set_xticks(epochs)
        top.set_xticklabels([f"{ema[e]:.2g}" for e in epochs], rotation=90, fontsize=5)
        top.set_xlabel("0.99^(88 e)", fontsize=6)
        for side in ("right",):
            ax.spines[side].set_visible(False)
    axes[0][0].set_ylabel("change in test ACER at 0.5 (pp)")
    handles, labels = axes[0][0].get_legend_handles_labels()
    # legend: for each series patience 4 first, then 12
    order = sorted(range(len(labels)), key=lambda i: (i // 2, "patience 12" in labels[i]))
    handles, labels = [handles[i] for i in order], [labels[i] for i in order]
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False, fontsize=6, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.12, 1, 1))
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / f"figure_{reg}.png", format="png", dpi=300, metadata={"Software": None})
    fig.savefig(out / f"figure_{reg}.pdf", format="pdf", metadata={"Creator": None, "Producer": None, "CreationDate": None})
    plt.close(fig)


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) != 2:
        raise SystemExit("usage: python make_figure.py <public folder of the evaluation> <output folder>")
    public, out = Path(argv[0]), Path(argv[1])
    for reg in NETWORKS:
        rows = load(public / f"figure_data_{reg}.csv", reg)
        draw(rows, reg, out)
        print(f"figure_{reg}.png and figure_{reg}.pdf written from figure_data_{reg}.csv ({len(rows)} rows)")


if __name__ == "__main__":
    main()
