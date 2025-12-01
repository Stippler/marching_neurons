import shutil
import sys
from argparse import ArgumentParser
from pathlib import Path
from itertools import chain, zip_longest

sys.path.append(str(Path(__file__).parent.parent))

import numpy as np
import re
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

root_dir = Path(__file__).parent.parent
plt.rcParams["font.sans-serif"] = "Linux Libertine O"


def summarize(task_name, arch_names):
    collect = {}
    for arch_dir in (root_dir / "nets" / task_name).iterdir():
        if arch_names and arch_dir.name not in arch_names:
            continue
        for net_dir in arch_dir.iterdir():
            for extractor_name in (p.stem[8:] for p in net_dir.glob("extract_*.ply")):
                if net_dir.name == "ShapeNet_04468005_1fff38d54059eb1465547fd38c0cec46":
                    continue
                try:
                    runtime = np.loadtxt(net_dir / f"runtime_{extractor_name}.csv", delimiter=",", skiprows=1)
                except FileNotFoundError:
                    runtime = np.full((), np.nan)
                try:
                    metrics = np.loadtxt(net_dir / f"metrics_{extractor_name}.csv", delimiter=",", skiprows=1)
                except FileNotFoundError:
                    metrics = np.full(4, np.nan)
                collect.setdefault((arch_dir.name, extractor_name), []).append((*metrics[:2], runtime, *metrics[2:]))
    collect = {k: np.array(collect[k]) for k in
               sorted(collect, key=lambda k: [int(e) if e.isdigit() else e for s in k for e in re.split(r"(\d+)", s)])}
    summary = {k: (*np.mean(v, axis=0), len(v)) for k, v in collect.items()}

    summary_dir = root_dir / "summary"
    summary_dir.mkdir(exist_ok=True)

    np.savez(summary_dir / "collection.npz", **{",".join(k): v for k, v in collect.items()})

    with open(summary_dir / "summary.csv", "w") as f:
        f.write(f"{'arch': >24},{'extractor': >34},"
                f"{'precision': >14},{'recall': >14},{'runtime': >14},{'faces': >14},{'triangles': >14},{'nets': >5}\n")
        for (arch, extractor), (precision, recall, runtime, faces, triangles, nets) in summary.items():
            f.write(f"{arch: >24},{extractor: >34},"
                    f"{precision:14.10f},{recall:14.10f},{runtime:14.5f},{faces:14.2f},{triangles:14.2f},{nets: 5}\n")

    write_paper_table(summary_dir / "table.tex", summary)
    plot_paper_boxplots(summary_dir / "boxplots.pdf", collect)
    plot_paper_runtime(summary_dir / "runtime.pdf", summary)

    boxplots_dir = summary_dir / "boxplots"
    shutil.rmtree(boxplots_dir, ignore_errors=True)
    boxplots_dir.mkdir()
    for arch_name in {a for a, _ in collect}:
        plot_boxplots(boxplots_dir, collect, arch_name)

    runtime_dir = summary_dir / "runtime"
    shutil.rmtree(runtime_dir, ignore_errors=True)
    runtime_dir.mkdir()
    for extractor_res in [64, 128, 256, 512]:
        plot_runtime(runtime_dir, summary, "depth", [3, 4, 5, 6, 7, 8], lambda d: f"relu_mlp_d{d}_w128", extractor_res)
        plot_runtime(runtime_dir, summary, "depth", [3, 4, 5, 6, 7, 8], lambda d: f"relu_mlp_d{d}_w256", extractor_res)
        plot_runtime(runtime_dir, summary, "width", [32, 64, 128, 256, 512], lambda w: f"relu_mlp_d4_w{w}", extractor_res)
        plot_runtime(runtime_dir, summary, "max_pe_freq", [10, 20, 30, 50, 70, 100], lambda f: f"pe_relu_mlp_d3_w256_f{f}", extractor_res)


def write_paper_table(path, summary):
    all_extractor_resolutions = [64, 128, 256, 512]
    all_extractor_names = [
        *chain.from_iterable([f"marching_cubes_r{r}", f"dual_contouring_r{r}", f"hierarchical_marching_cubes_r{r}",
                              f"reach_for_the_arcs_r{r}"] for r in all_extractor_resolutions),
        "analytic_marching", "relu_edge_subdivision", "marching_neurons_triangulated", "marching_neurons"
    ]
    latex = ""

    def append_rows(*extractors):
        nonlocal latex
        for extractor_name, extractor_bullet, extractor_label in extractors:
            latex += f"\\{extractor_bullet:<10} \\baseline{f'{{{extractor_label}}}':<23}"
            for arch_name, _ in get_paper_arch_names_with_labels():
                metrics = np.asarray(summary.get((arch_name, extractor_name), np.full(6, np.nan)))[[0, 1, 2, 4]]
                best = metrics[:2] <= np.nanmin([
                    summary.get((arch_name, other_extractor_name), np.full(6, np.nan))[:2]
                    for other_extractor_name in all_extractor_names
                ], axis=0)
                for i, (m, b) in enumerate(zip_longest(metrics, best)):
                    latex += " & "
                    if np.isnan(m):
                        latex += "--"
                    elif i == 3:
                        m /= 1e3
                        latex += f"{m:.2f}"
                    else:
                        if i != 2:
                            m *= 1e6
                        s = f"{m:.2f}"
                        latex += f"\\textbf{{{s}}}" if b else s
            latex += r" \\" "\n"

    for res in all_extractor_resolutions:
        latex += r"\hspace{-.25cm} \vspace{-.1cm} \emph{Approx. - $" f"{res}" r"^3$} \\" "\n" r"\midrule" "\n\n"
        append_rows(
            (f"marching_cubes_r{res}", "mcbullet", "Marching Cubes"),
            (f"dual_contouring_r{res}", "dcbullet", "Dual Contouring"),
            (f"hierarchical_marching_cubes_r{res}", "hmcbullet", "Hier. Marching Cubes"),
            (f"reach_for_the_arcs_r{res}", "arcbullet", "Reach for the Arcs")
        )
        latex += "\n"
    latex += r"\hspace{-.25cm} \vspace{-.1cm} \emph{Exact} \\" "\n" r"\midrule" "\n\n"
    append_rows(
        ("analytic_marching", "ambullet", "Analytic Marching"),
        ("relu_edge_subdivision", "esbullet", "Edge Subdivision"),
        ("marching_neurons_triangulated", "oursbullet", "Ours (Triangulated)"),
        ("marching_neurons", "oursbullet", "Ours (Polygons)")
    )

    with open(path, "w") as f:
        f.write(latex)


def plot_boxplots(path, collect, arch_name):
    fig, ax1 = plt.subplots(figsize=(10, 3))
    ax2 = ax1.twinx()
    legend_handles = paint_boxplots(ax1, ax2, collect, arch_name)
    ax1.set_title(arch_name)
    ax1.legend(handles=legend_handles, loc="center left", bbox_to_anchor=(1.15, 0.5))
    fig.tight_layout()
    fig.savefig(path / f"{arch_name}.png", bbox_inches="tight")
    plt.close()


def plot_paper_boxplots(path, collect):
    paper_archs = get_paper_arch_names_with_labels()
    # Check if we have data for at least one architecture
    if not any((arch_name, extractor) in collect for arch_name, _ in paper_archs for _, extractor in collect.keys()):
        print("Warning: Not enough data for paper boxplots, skipping...")
        return
    
    fig, ax1s = plt.subplots(1, len(paper_archs), figsize=(11.3, 3), sharey=True)
    ax2s = [ax1.twinx() for ax1 in ax1s]
    for ax2 in ax2s[:-1]:
        ax2.sharey(ax2s[-1])
        ax2.yaxis.set_tick_params(which="both", labelright=False)
    legend_handles = []
    for ax1, ax2, (arch_name, arch_label) in zip(ax1s, ax2s, paper_archs):
        ax1.xaxis.tick_top()
        ax1.set_title(arch_label, pad=23)
        handles = paint_boxplots(ax1, ax2, collect, arch_name)
        if handles:
            legend_handles = handles
    for ax1 in ax1s[1:]:
        ax1.set_ylabel(None)
    for ax2 in ax2s[:-1]:
        ax2.set_ylabel(None)
    if legend_handles:
        fig.legend(handles=legend_handles, loc="upper center", bbox_to_anchor=(0.5, 0.05), ncol=len(legend_handles))
    fig.tight_layout(w_pad=2.5)
    fig.savefig(path, bbox_inches="tight", pad_inches=0.01)
    plt.close()


def paint_boxplots(ax1, ax2, collect, arch_name):
    extractor_names_with_labels_and_colors = [t for t in get_extractor_names_with_labels_and_colors(512, 128) if (arch_name, t[0]) in collect]
    
    # If no standard extractors found, check for marching_neurons_triangulated
    if not extractor_names_with_labels_and_colors:
        available_extractors = [(name, name.replace("_", " ").title(), "#ff0000") 
                               for arch, name in collect.keys() if arch == arch_name]
        if available_extractors:
            extractor_names_with_labels_and_colors = available_extractors
    
    # Handle empty case gracefully
    if not extractor_names_with_labels_and_colors:
        return []
    
    extractor_names, _, colors = zip(*extractor_names_with_labels_and_colors)
    gap = 0.5
    air = 0.05
    off = 0.5 / len(extractor_names)
    for i, ax in enumerate([ax1, ax1, ax2]):
        x = (1 + gap) * i
        box = ax.boxplot(
            [collect[arch_name, extractor_name][:, i] for extractor_name in extractor_names],
            positions=np.linspace(x + off, x + 1 - off, len(extractor_names)),
            widths=(1 - air) / len(extractor_names) - air,
            sym=".", showmeans=True
        )
        for key, artists in box.items():
            for artist, color in zip(artists, np.repeat(colors, len(artists) / len(colors))):
                artist.set_color(color)
                artist.set_markeredgecolor(color)
                if key == "means":
                    artist.set_markerfacecolor(color)
        if i != 0:
            ax1.axvline(x - gap / 2, lw=1, ls=(0, (5, 9)) if i == 1 else "-", c="black")
    if not all(np.isnan(collect[arch_name, extractor_name][:, :2]).all() for extractor_name in extractor_names):
        ax1.semilogy()
    ax2.semilogy()
    ax1.set_xlim(-0.5 * gap, 3 + 2.5 * gap)
    ax1.set_xticks([0.5, 1.5 + gap, 2.5 + 2 * gap], labels=["SP", "SR", "Runtime"])
    ax1.xaxis.set_ticks_position("none")
    ax1.xaxis.set_tick_params(pad=0)
    ax1.set_ylabel("SP / SR")
    ax2.set_ylabel("Runtime")
    return [Patch(edgecolor=color, facecolor="#0000", label=label)
            for _, label, color in extractor_names_with_labels_and_colors]


def plot_runtime(path, summary, var_name, var_steps, arch_name_fn, extractor_res):
    fig, ax = plt.subplots(figsize=(7, 3))
    paint_runtime(ax, summary, var_name, var_steps, arch_name_fn, extractor_res)
    ax.set_ylim(1e-3, 1e5)
    ax.set_title(f"{var_name} / r{extractor_res} / {arch_name_fn('X')}")
    ax.legend(loc="center left", bbox_to_anchor=(1, 0.5))
    fig.tight_layout()
    fig.savefig(path / f"{var_name}_r{extractor_res}_{arch_name_fn('X')}.png", bbox_inches="tight")
    plt.close()


def plot_paper_runtime(path, summary):
    vars_info = [
        ("Layers", [3, 4, 5, 6, 7, 8], lambda d: f"relu_mlp_d{d}_w128", 512, 128),
        ("Neurons", [32, 64, 128, 256, 512], lambda w: f"relu_mlp_d4_w{w}", 512, 128)
    ]
    fig, axs = plt.subplots(1, len(get_paper_arch_names_with_labels()), figsize=(11.3, 2.5), sharey=True)
    for ax, var_info in zip(axs, vars_info):
        ax.xaxis.tick_top()
        ax.xaxis.set_label_position("top")
        paint_runtime(ax, summary, *var_info)
    for ax in axs[1:]:
        ax.set_ylabel(None)
    fig.legend(*axs[0].get_legend_handles_labels(), loc="upper center", bbox_to_anchor=(0.5, 0.05), ncol=7)
    fig.tight_layout(w_pad=2.5)
    fig.savefig(path, bbox_inches="tight", pad_inches=0.01)
    plt.close()


def paint_runtime(ax, summary, var_name, var_steps, arch_name_fn, extractor_res, reach_for_the_arcs_res=None):
    for extractor_name, label, color in get_extractor_names_with_labels_and_colors(extractor_res, reach_for_the_arcs_res):
        ys = [summary.get((arch_name, extractor_name), np.full(7, np.nan))[2] for arch_name in map(arch_name_fn, var_steps)]
        ax.plot(var_steps, ys, "-x", c=color, label=label)
    ax.semilogy()
    ax.set_xticks(var_steps)
    ax.set_xlabel(var_name)
    ax.set_ylabel("Runtime")


def get_extractor_names_with_labels_and_colors(extractor_res, reach_for_the_arcs_res=None):
    return [
        (f"marching_cubes_r{extractor_res}", "Marching Cubes", "#8e6be6"),
        (f"dual_contouring_r{extractor_res}", "Dual Contouring", "#1f73c2"),
        (f"hierarchical_marching_cubes_r{extractor_res}", "Hier. Marching Cubes", "#46bdc4"),
        (f"reach_for_the_arcs_r{reach_for_the_arcs_res or extractor_res}", "Reach for the Arcs", "#42c730"),
        ("analytic_marching", "Analytic Marching", "#ff9900"),
        ("relu_edge_subdivision", "Edge Subdivision", "#ff0099"),
        ("marching_neurons_triangulated", "Marching Neurons (Triangulated)", "#ff0000"),
        ("marching_neurons", "Marching Neurons (Polygons)", "#cc0000")
    ]


def get_paper_arch_names_with_labels():
    return [
        ("relu_mlp_d4_w128", "d4_w128"),
        ("relu_mlp_d4_w256", "d4_w256")
    ]


if __name__ == "__main__":
    parser = ArgumentParser(description="Collects runtimes and metrics, summarizes, and generates a table and plots.")
    parser.add_argument("--task", required=True)
    parser.add_argument("--arch", action="extend", nargs="+")
    args = parser.parse_args()
    summarize(args.task, args.arch)
