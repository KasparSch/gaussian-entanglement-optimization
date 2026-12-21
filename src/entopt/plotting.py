"""Diagnostic and publication plots.

Everything indexes the covariance through :func:`entopt.linalg.diagonal_positions`
rather than the literal ``0, 4, 7, 9`` the original code repeated in a dozen
places, so the same functions work for any number of modes.
"""

from __future__ import annotations

import math
import os
import warnings
from pathlib import Path
from typing import Sequence

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Ellipse

from .gaussian import logarithmic_negativity
from .linalg import diagonal_positions, matrix_dimension, unvech

__all__ = [
    "latex_figure_size",
    "use_latex_style",
    "paper_macros",
    "plot_covariance_diagonal",
    "plot_modulation",
    "plot_gains",
    "shade_mask",
    "mark_isolated",
    "plot_log_negativity",
    "plot_conditional_overview",
    "plot_unconditional_overview",
    "plot_lqr_overview",
    "plot_heatmap",
    "plot_heatmap_row",
    "plot_separability_boundaries",
    "BOUNDARY_STYLES",
    "find_inkscape",
    "rasterise_svg",
    "add_image_insets",
    "INKSCAPE_CANDIDATES",
    "covariance_ellipse_animation",
    "one_sigma_ellipse",
]

#: Width of the LaTeX text block these figures are sized for, in points.
DEFAULT_TEXTWIDTH_PT = 345.0
PT_PER_INCH = 72.27
GOLDEN_RATIO = (math.sqrt(5.0) - 1.0) / 2.0


def latex_figure_size(
    *,
    textwidth_pt: float = DEFAULT_TEXTWIDTH_PT,
    width_scale: float = 1.0,
    height_scale: float = 1.0,
) -> tuple[float, float]:
    """Figure size in inches for a LaTeX column of ``textwidth_pt`` points."""
    width = width_scale * textwidth_pt / PT_PER_INCH
    return width, height_scale * width * GOLDEN_RATIO


def paper_macros(tex_file: str | os.PathLike) -> str:
    r"""The macro definitions from the preamble of a LaTeX document.

    Returns the ``\newcommand`` (also ``\renewcommand``, ``\providecommand`` and
    ``\DeclareMathOperator``) lines that stand before ``\begin{document}``, one
    per line, so that figure labels can use the paper's own macros --
    ``\lognegativity`` rather than ``\mathcal{E}_{\mathcal{N}}`` -- and follow the
    definitions if they change.

    Matplotlib runs its own LaTeX to measure text and, with ``usetex``, to draw
    it, and that run knows nothing of the paper's macros; this is what it is told.

    Only single-line definitions are read.  A multi-line one would be cut in half
    and fail later in a confusing place, so it raises here instead.
    """
    import re

    definition = re.compile(
        r"\\(?:newcommand|renewcommand|providecommand|DeclareMathOperator)\b"
    )
    lines = []
    for number, raw in enumerate(Path(tex_file).read_text(encoding="utf-8").splitlines(), 1):
        if raw.lstrip().startswith(r"\begin{document}"):
            break
        code = re.sub(r"(?<!\\)%.*$", "", raw).strip()   # a comment, not an escaped \%
        if not definition.match(code):
            continue
        if code.count("{") != code.count("}"):
            raise ValueError(
                f"{tex_file}:{number}: a macro definition over several lines is "
                f"not supported: {raw.strip()!r}"
            )
        lines.append(code)
    return "\n".join(lines)


def use_latex_style(
    font_size: float = 12.0,
    *,
    usetex: bool = True,
    paper_tex: str | os.PathLike | None = None,
) -> None:
    """Match matplotlib's typography to a serif LaTeX document.

    ``usetex=True`` needs a working LaTeX installation; pass ``False`` to get the
    same sizes with matplotlib's own mathtext.

    ``paper_tex`` is the paper's main ``.tex`` file.  Its macro definitions
    (see :func:`paper_macros`) are then available in every label, both in the
    notebook's preview and in ``.pgf`` figures, which is what lets a label say
    ``\\lognegativity`` and mean what the paper means by it.  Without it the
    labels must spell their symbols out.
    """
    packages = [r"\usepackage{amsmath}", r"\usepackage{amssymb}"]
    macros = [paper_macros(paper_tex)] if paper_tex is not None else []
    preamble = "\n".join(packages + macros)

    plt.rcParams.update(
        {
            "text.usetex": usetex,
            "font.family": "serif",
            "font.size": font_size,
            "axes.labelsize": font_size,
            "legend.fontsize": font_size,
            "xtick.labelsize": font_size,
            "ytick.labelsize": font_size,
            # Only used when a figure is saved with ``backend="pgf"``; the
            # inline display is unaffected.
            #
            # pdflatex, to match the document -- matplotlib's default is xelatex.
            "pgf.texsystem": "pdflatex",
            # False: do not write the rcParams font into the file, so the text
            # is set in whatever font the document is using (Computer Modern in
            # revtex4-2).  The *size* is still taken from font.size above, as an
            # absolute \fontsize, which is why font_size must be the size the
            # text should have on the printed page.
            "pgf.rcfonts": False,
            # The packages the labels need, and the paper's macros if given.
            # Two settings because there are two LaTeX runs: ``text.usetex``
            # (the notebook preview) reads the first, the PGF backend the second.
            "text.latex.preamble": preamble,
            "pgf.preamble": preamble,
        }
    )


# --------------------------------------------------------------------------- #
# building blocks
# --------------------------------------------------------------------------- #
def plot_covariance_diagonal(
    ax,
    times: np.ndarray,
    covariance_vectors: np.ndarray,
    *,
    symbol: str = r"\Sigma",
    labels: Sequence[str] | None = None,
    **plot_kwargs,
):
    """Plot the diagonal entries of a packed covariance time series."""
    n = matrix_dimension(covariance_vectors.shape[0])
    positions = diagonal_positions(n)
    for index, position in enumerate(positions):
        label = labels[index] if labels else rf"${symbol}_{{{index + 1}{index + 1}}}$"
        ax.plot(times, covariance_vectors[position, :], label=label, **plot_kwargs)
    ax.legend()
    ax.grid(True)
    return ax


def plot_modulation(ax, times: np.ndarray, modulation: np.ndarray, names: Sequence[str] | None = None):
    """Plot the modulation inputs."""
    names = names or [rf"$u_{{{i + 1}}}$" for i in range(modulation.shape[0])]
    for row, name in zip(modulation, names):
        ax.plot(times, row, label=name)
    ax.legend()
    ax.grid(True)
    return ax


def shade_mask(ax, x: np.ndarray, mask: np.ndarray, **kwargs):
    """Shade the ``x`` ranges where ``mask`` is true, one span per run.

    Used to mark the sweep points skipped as uncontrollable.  Each contiguous run
    gets its own span: the low-margin region is not one band -- with a single
    actuator it appears near ``m_2/m_1 = 1.18`` and again at the top of the
    range -- so shading from the first flagged point to the last would condemn
    everything in between.

    A run of one point would be a zero-width span, i.e. invisible, so it is
    widened by 1% on each side.
    """
    mask = np.asarray(mask, dtype=bool)
    if mask.size == 0 or not mask.any():
        return ax
    style = {"color": "red", "alpha": 0.08, "zorder": 0, "linewidth": 0}
    style.update(kwargs)
    edges = np.flatnonzero(np.diff(np.concatenate(([0], mask.view(np.int8), [0]))))
    for start, stop in zip(edges[::2], edges[1::2]):
        left, right = x[start], x[stop - 1]
        if left == right:
            left, right = left * 0.99, right * 1.01
        ax.axvspan(left, right, **style)
    return ax


def mark_isolated(ax, x: np.ndarray, y: np.ndarray, **kwargs):
    """Draw a marker on each finite point whose neighbours are both missing.

    A line plot renders a lone surviving point as *nothing*: there is no segment
    to draw between it and anything else.  In a sweep that is mostly gaps -- one
    stretch skipped as uncontrollable, another not converged -- the points that
    did work would vanish from the figure entirely, which is the same silent loss
    of data the ``NaN``-as-gap convention exists to prevent.
    """
    y = np.asarray(y, dtype=float)
    finite = np.isfinite(y)
    if not finite.any():
        return ax
    has_left = np.concatenate(([False], finite[:-1]))
    has_right = np.concatenate((finite[1:], [False]))
    lonely = finite & ~has_left & ~has_right
    if lonely.any():
        style = {"marker": ".", "linestyle": "none", "markersize": 3}
        style.update(kwargs)
        ax.plot(np.asarray(x)[lonely], y[lonely], **style)
    return ax


def plot_gains(ax, times: np.ndarray, gains: np.ndarray):
    """Plot every entry of a ``(n_control, nx, n_t)`` gain schedule."""
    n_control, nx, _ = gains.shape
    for i in range(n_control):
        for j in range(nx):
            ax.plot(times, gains[i, j, :], label=rf"$K_{{{i + 1}{j + 1}}}$")
    ax.legend(ncol=2, fontsize="small")
    ax.grid(True)
    return ax


def plot_log_negativity(
    ax,
    times: np.ndarray,
    covariance_vectors: np.ndarray,
    theta: np.ndarray,
    *,
    vacuum: float = 0.5,
    label: str = r"$\mathcal{E}_{\mathcal{N}}$",
    **plot_kwargs,
):
    """Plot the logarithmic negativity of a covariance time series."""
    values = np.atleast_1d(
        logarithmic_negativity(covariance_vectors, theta, vacuum=vacuum)
    )
    ax.plot(times, values, label=label, **plot_kwargs)
    ax.axhline(0.0, color="grey", linewidth=0.5)
    ax.legend()
    ax.grid(True)
    return ax


# --------------------------------------------------------------------------- #
# overview figures
# --------------------------------------------------------------------------- #
def plot_conditional_overview(
    times: np.ndarray,
    covariance_vectors: np.ndarray,
    modulation: np.ndarray,
    theta: np.ndarray,
    *,
    vacuum: float = 0.5,
    modulation_names: Sequence[str] | None = None,
    figsize: tuple[float, float] = (10.0, 8.0),
):
    """Covariance diagonal, logarithmic negativity, and modulation."""
    fig, axes = plt.subplots(3, 1, figsize=figsize, sharex=True)
    plot_covariance_diagonal(axes[0], times, covariance_vectors)
    axes[0].set_ylabel(r"$\Sigma_{ii}$")

    plot_log_negativity(axes[1], times, covariance_vectors, theta, vacuum=vacuum)
    axes[1].set_ylabel(r"$\mathcal{E}_{\mathcal{N}}$")

    plot_modulation(axes[2], times, modulation, modulation_names)
    axes[2].set_ylabel("modulation")
    axes[2].set_xlabel("t")

    fig.tight_layout()
    return fig, axes


def plot_unconditional_overview(
    times: np.ndarray,
    state_vectors: np.ndarray,
    modulation: np.ndarray,
    theta: np.ndarray,
    *,
    vacuum: float = 0.5,
    modulation_names: Sequence[str] | None = None,
    figsize: tuple[float, float] = (10.0, 10.0),
):
    """Conditional block, excess-noise block, their sum, modulation, entanglement.

    ``state_vectors`` is the stacked ``[vech(Sigma); vech(Xi)]`` trajectory.
    """
    block = state_vectors.shape[0] // 2
    conditional = state_vectors[:block, :]
    excess = state_vectors[block:, :]
    unconditional = conditional + excess

    fig, axes = plt.subplots(5, 1, figsize=figsize, sharex=True)
    plot_covariance_diagonal(axes[0], times, conditional, symbol=r"\Sigma")
    axes[0].set_ylabel(r"$\Sigma^{c}$")

    plot_covariance_diagonal(axes[1], times, excess, symbol=r"\Xi")
    axes[1].set_ylabel(r"$\Xi$")

    plot_covariance_diagonal(axes[2], times, unconditional, symbol=r"\Sigma^{u}")
    axes[2].set_ylabel(r"$\Sigma^{u}$")

    plot_modulation(axes[3], times, modulation, modulation_names)
    axes[3].set_ylabel("modulation")

    plot_log_negativity(
        axes[4], times, unconditional, theta, vacuum=vacuum, label=r"unconditional"
    )
    plot_log_negativity(
        axes[4], times, conditional, theta, vacuum=vacuum, label=r"conditional", linestyle="--"
    )
    axes[4].set_ylabel(r"$\mathcal{E}_{\mathcal{N}}$")
    axes[4].set_xlabel("t")

    fig.tight_layout()
    return fig, axes


def plot_lqr_overview(
    times: np.ndarray,
    value_vectors: np.ndarray,
    gains: np.ndarray,
    modulation: np.ndarray,
    *,
    modulation_names: Sequence[str] | None = None,
    figsize: tuple[float, float] = (10.0, 8.0),
):
    """Value-function diagonal, feedback gains, and modulation."""
    fig, axes = plt.subplots(3, 1, figsize=figsize, sharex=True)
    plot_covariance_diagonal(axes[0], times, value_vectors, symbol="V")
    axes[0].set_ylabel(r"$V_{ii}$")

    plot_gains(axes[1], times, gains)
    axes[1].set_ylabel(r"$K_{ij}$")

    plot_modulation(axes[2], times, modulation, modulation_names)
    axes[2].set_ylabel("modulation")
    axes[2].set_xlabel("t")

    fig.tight_layout()
    return fig, axes


# --------------------------------------------------------------------------- #
# parameter-sweep heatmap
# --------------------------------------------------------------------------- #
def _close_mesh_seams(mesh) -> None:
    """Stop a vector-rendered mesh showing white lines between its cells.

    Each cell of a ``pcolormesh`` is its own polygon.  A PDF or SVG renderer
    antialiases every polygon against the background rather than against its
    neighbour, so a hairline of background shows through along each shared edge
    and the map acquires a white lattice -- invisible on screen, obvious in the
    saved file.  Painting the edges in the face colour covers those seams, and
    switching antialiasing off stops new ones appearing.
    """
    mesh.set_edgecolor("face")
    mesh.set_linewidth(0.0)
    mesh.set_antialiased(False)


def _label_contours_inside(ax, lines, fmt, x_values, y_values, margin):
    """Label each contour of ``lines`` near the panel centre, clear of the edges.

    See ``plot_heatmap``'s ``contour_label_margin``.  ``fmt`` maps a level to its
    text.  The positions handed to ``clabel`` are vertices of the contours
    themselves, so each one snaps to its own line -- ``manual`` takes the nearest
    contour of any level, which would otherwise be a risk where two run close.
    All of them go in one call: matplotlib mis-indexes the levels when ``manual``
    is combined with a subset of them.
    """
    x_low, x_high = float(np.min(x_values)), float(np.max(x_values))
    y_low, y_high = float(np.min(y_values)), float(np.max(y_values))
    x_inset, y_inset = margin * (x_high - x_low), margin * (y_high - y_low)
    centre = np.array([(x_low + x_high) / 2, (y_low + y_high) / 2])
    scale = np.array([x_high - x_low, y_high - y_low])

    positions = []
    for level, segments in zip(lines.levels, lines.allsegs):
        best, best_distance = None, np.inf
        for segment in segments:
            for point in np.asarray(segment):
                inside = (
                    x_low + x_inset <= point[0] <= x_high - x_inset
                    and y_low + y_inset <= point[1] <= y_high - y_inset
                )
                if not inside:
                    continue
                distance = float(np.hypot(*((point - centre) / scale)))
                if distance < best_distance:
                    best, best_distance = tuple(point), distance
        if best is not None:
            positions.append(best)
    if positions:
        ax.clabel(lines, fmt=fmt, fontsize="small", manual=positions)


def plot_heatmap(
    x_values: np.ndarray,
    y_values: np.ndarray,
    z_values: np.ndarray,
    *,
    ax=None,
    interpolate: int | None = None,
    cmap: str = "viridis",
    vmin: float | None = None,
    vmax: float | None = None,
    xlabel: str = r"$\max(\nu)$",
    ylabel: str = r"$\max(\xi)$",
    colorbar_label: str = r"$\mathcal{E}_{\mathcal{N}}$",
    colorbar: bool = True,
    contours: Sequence[float] | None = None,
    contour_color: str = "red",
    contour_label_margin: float | None = None,
    rasterized: bool = True,
):
    """Heatmap of a swept quantity, optionally spline-interpolated onto a finer grid.

    ``z_values`` is indexed ``[x, y]`` (``indexing='ij'``), matching the sweep
    loops.

    Pass ``colorbar=False`` when several panels share one scale -- give them a
    common ``vmin``/``vmax`` and attach a single bar to the whole row, otherwise
    the panels look comparable while being coloured on different scales.

    ``contours`` draws labelled iso-lines, e.g. ``(0.0, 0.2, 0.4)`` to mark where
    entanglement appears and how far it gets.  Levels outside the data range are
    dropped rather than warned about.

    ``contour_label_margin`` is for panels too small for matplotlib's automatic
    label placement, which happily puts a label where it is cut off by the edge
    of the axes.  Given a fraction of the axes (say ``0.15``), each label is put
    instead at the point of its contour nearest the centre of the panel that lies
    at least that far from every edge; a contour with no such point is drawn
    unlabelled rather than labelled where it would be clipped.  ``None`` leaves
    the placement to matplotlib.

    ``rasterized`` decides how the mesh survives being written to PDF or SVG.
    A mesh is one filled polygon per cell and a vector renderer antialiases each
    against the *background*, so a hairline shows through every shared edge and
    the map acquires a white lattice -- fine on screen, wrong in the file.  Both
    remedies are applied: the cell edges are painted in the face colour, and the
    mesh is rasterised at the save dpi while axes, labels and contours stay
    vector.  ``rasterized=False`` keeps the mesh vector; the edge trick alone
    usually suffices, but which viewers "usually" covers is not worth relying on
    for a figure going into a paper.
    """
    import scipy.interpolate as sci

    x_values = np.asarray(x_values, dtype=float)
    y_values = np.asarray(y_values, dtype=float)
    z_values = np.asarray(z_values, dtype=float)
    if z_values.shape != (x_values.size, y_values.size):
        raise ValueError(
            f"z must have shape ({x_values.size}, {y_values.size}), got {z_values.shape}"
        )

    if interpolate:
        # A cubic spline needs more than three points per axis; fall back to a
        # lower degree rather than dying on a small sweep.
        kx = min(3, x_values.size - 1)
        ky = min(3, y_values.size - 1)
        if kx < 1 or ky < 1:
            raise ValueError("interpolation needs at least two points along each axis")
        spline = sci.RectBivariateSpline(x_values, y_values, z_values, kx=kx, ky=ky)
        x_values = np.linspace(x_values.min(), x_values.max(), interpolate)
        y_values = np.linspace(y_values.min(), y_values.max(), interpolate)
        z_values = spline(x_values, y_values)

    if ax is None:
        _, ax = plt.subplots()

    mesh = ax.pcolormesh(
        x_values, y_values, z_values.T, cmap=cmap, vmin=vmin, vmax=vmax,
        shading="auto", rasterized=rasterized,
    )
    _close_mesh_seams(mesh)
    # ``shading="auto"`` centres each cell on its sample, so a raw grid overhangs
    # the swept range by half a cell while an interpolated one does not.  Pin the
    # limits to the data: otherwise panels in a row -- some interpolated, some not
    # because they have gaps -- end up with visibly different extents.
    ax.set_xlim(x_values.min(), x_values.max())
    ax.set_ylim(y_values.min(), y_values.max())
    if contours is not None and np.any(np.isfinite(z_values)):
        low, high = np.nanmin(z_values), np.nanmax(z_values)
        levels = sorted(level for level in contours if low < level < high)
        if levels:
            lines = ax.contour(
                x_values, y_values, z_values.T,
                levels=levels, colors=contour_color, linewidths=1.0,
            )
            fmt = {level: f"{level:g}" for level in levels}
            if contour_label_margin is None:
                ax.clabel(lines, fmt=fmt, fontsize="small")
            else:
                _label_contours_inside(
                    ax, lines, fmt, x_values, y_values, contour_label_margin
                )

    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    if colorbar:
        bar = ax.figure.colorbar(mesh, ax=ax)
        bar.set_label(colorbar_label)
    return ax, mesh


def plot_heatmap_row(
    x_values: np.ndarray,
    y_values: np.ndarray,
    planes: np.ndarray,
    labels: Sequence[str] | None = None,
    *,
    axes=None,
    figsize: tuple[float, float] | None = None,
    cmap: str = "viridis",
    contours: Sequence[float] | None = None,
    interpolate: int | None = 100,
    xlabel: str = r"$\max|\nu|$",
    ylabel: str = r"$\max|\xi|$",
    colorbar_label: str = r"$\mathcal{E}_{\mathcal{N}}$",
    vmin: float | None = None,
    vmax: float | None = None,
    colorbar: bool = True,
    contour_label_margin: float | None = None,
    rasterized: bool = True,
):
    """One panel per plane of ``planes``, on a **single shared colour scale**.

    ``planes`` is indexed ``[panel, x, y]``.  The shared normalisation is the
    whole point: panels coloured independently look like a comparison while
    being three different scales, which is exactly the misreading a row of heat
    maps invites.  One colour bar is attached to the row for the same reason.

    Panels containing gaps are drawn without interpolation -- a spline across a
    ``NaN`` would invent values where the optimiser failed -- so a row can mix
    smooth and blocky panels.  That difference is information, not a blemish.

    ``vmin``/``vmax`` override the range taken from ``planes``, which is how two
    rows drawn by separate calls share one scale; ``colorbar=False`` then leaves
    the bar to the caller, who can attach a single one to every row at once.
    Sharing is worth the loss of contrast whenever the rows are meant to be read
    against each other rather than each on its own.

    Returns ``(fig, axes, mesh)``.
    """
    planes = np.asarray(planes, dtype=float)
    if planes.ndim == 2:
        planes = planes[np.newaxis]
    n_panels = planes.shape[0]
    labels = list(labels) if labels is not None else [""] * n_panels

    if axes is None:
        fig, axes = plt.subplots(
            1, n_panels, squeeze=False, sharey=True, layout="constrained",
            figsize=figsize or (4.5 * n_panels, 4.2),
        )
        axes = axes[0]
    else:
        axes = np.atleast_1d(axes)
        fig = axes[0].figure

    finite = np.isfinite(planes)
    if vmin is None:
        vmin = float(np.nanmin(planes)) if finite.any() else 0.0
    if vmax is None:
        vmax = float(np.nanmax(planes)) if finite.any() else 1.0

    mesh = None
    for column in range(n_panels):
        plane = planes[column]
        _, mesh = plot_heatmap(
            x_values, y_values, plane, ax=axes[column],
            interpolate=interpolate if np.all(np.isfinite(plane)) else None,
            cmap=cmap, vmin=vmin, vmax=vmax,
            contours=contours, colorbar=False, rasterized=rasterized,
            contour_label_margin=contour_label_margin,
            xlabel=xlabel,
            ylabel=ylabel if column == 0 else "",
        )
        if labels[column]:
            axes[column].set_title(labels[column], fontsize="medium")

    if colorbar:
        bar = fig.colorbar(mesh, ax=list(axes))
        bar.set_label(colorbar_label)
    return fig, axes, mesh


#: Line styles for the separability boundaries, in scenario order.  The first is
#: solid because it is the bound the others cannot cross: no feedback scheme can
#: beat the conditional state.
BOUNDARY_STYLES = ("-", "--", "-.", ":")


def plot_separability_boundaries(
    x_values: np.ndarray,
    y_values: np.ndarray,
    planes: np.ndarray,
    labels: Sequence[str] | None = None,
    *,
    ax=None,
    background: int | None = 0,
    cmap: str = "viridis",
    interpolate: int | None = 100,
    level: float = 0.0,
    colors: Sequence[str] | None = None,
    styles: Sequence[str] = BOUNDARY_STYLES,
    xlabel: str = "",
    ylabel: str = "",
    colorbar_label: str = r"$\mathcal{E}_{\mathcal{N}}$",
    rasterized: bool = True,
):
    """Every scenario's separability boundary on **one** pair of axes.

    A row of panels shows how much entanglement each scenario reaches; this
    shows the question that usually matters instead -- *where does each one have
    any at all* -- by drawing the ``E_N = 0`` contour of every plane together.
    Overlaying them makes the gaps between the scenarios directly readable,
    which side-by-side panels leave to the eye.

    ``background`` selects which plane is drawn as the filled map (``0``, the
    conditional one, by default: it is the envelope the others sit inside).
    ``None`` draws no fill.

    The boundaries are contours of *interpolated* data unless a plane has gaps,
    in which case that plane's contour is drawn on the raw grid -- a spline
    across a ``NaN`` would place a boundary through points nobody computed.
    """
    import scipy.interpolate as sci

    planes = np.asarray(planes, dtype=float)
    if planes.ndim == 2:
        planes = planes[np.newaxis]
    x_values = np.asarray(x_values, dtype=float)
    y_values = np.asarray(y_values, dtype=float)
    labels = list(labels) if labels is not None else [""] * len(planes)

    if ax is None:
        _, ax = plt.subplots()
    if colors is None:
        colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]

    def refined(plane):
        """Interpolated onto a fine grid, unless the plane has holes."""
        if interpolate and np.all(np.isfinite(plane)):
            kx = min(3, x_values.size - 1)
            ky = min(3, y_values.size - 1)
            if kx >= 1 and ky >= 1:
                spline = sci.RectBivariateSpline(x_values, y_values, plane, kx=kx, ky=ky)
                fine_x = np.linspace(x_values.min(), x_values.max(), interpolate)
                fine_y = np.linspace(y_values.min(), y_values.max(), interpolate)
                return fine_x, fine_y, spline(fine_x, fine_y)
        return x_values, y_values, plane

    if background is not None:
        fx, fy, plane = refined(planes[background])
        mesh = ax.pcolormesh(fx, fy, plane.T, cmap=cmap, shading="auto",
                             rasterized=rasterized)
        _close_mesh_seams(mesh)
        bar = ax.figure.colorbar(mesh, ax=ax)
        bar.set_label(colorbar_label)
        ax.set_xlim(fx.min(), fx.max())
        ax.set_ylim(fy.min(), fy.max())

    for index, plane in enumerate(planes):
        if not np.any(np.isfinite(plane)):
            continue
        low, high = np.nanmin(plane), np.nanmax(plane)
        style = styles[index % len(styles)]
        colour = colors[index % len(colors)]
        if not (low < level < high):
            # No boundary inside this window: say which side it is on, rather
            # than leaving the reader to wonder why a curve is missing.
            ax.plot([], [], style, color=colour,
                    label=f"{labels[index]} ({'all' if low >= level else 'none'} entangled)")
            continue
        fx, fy, refined_plane = refined(plane)
        ax.contour(fx, fy, refined_plane.T, levels=[level],
                   colors=[colour], linestyles=[style], linewidths=1.6)
        ax.plot([], [], style, color=colour, lw=1.6, label=labels[index])

    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    if any(labels):
        ax.legend(fontsize="small", framealpha=0.9)
    return ax


# --------------------------------------------------------------------------- #
# vector drawings as figure insets
# --------------------------------------------------------------------------- #
#: Where Inkscape usually lives when it is installed but not on ``PATH`` --
#: which is the normal state of affairs on Windows.
INKSCAPE_CANDIDATES = (
    "inkscape",
    r"C:\Program Files\Inkscape\bin\inkscape.exe",
    r"C:\Program Files (x86)\Inkscape\bin\inkscape.exe",
    "/usr/bin/inkscape",
    "/usr/local/bin/inkscape",
    "/Applications/Inkscape.app/Contents/MacOS/inkscape",
)


def find_inkscape() -> str | None:
    """The Inkscape executable, or ``None``.

    Checked in order: ``PATH``, then the usual install locations.  Being
    installed but absent from ``PATH`` is the normal case on Windows, and
    refusing to look there would report "no converter" on a machine that has one.
    """
    import shutil

    for candidate in INKSCAPE_CANDIDATES:
        found = shutil.which(candidate) if not os.path.isabs(candidate) else candidate
        if found and os.path.exists(found):
            return found
    return None


def rasterise_svg(
    path, *, dpi: int = 400, cache: bool = True, trim: bool = True
) -> np.ndarray:
    """An SVG as an RGBA array, for use as a figure inset.

    Matplotlib has no vector import: anything placed *inside* a figure has to be
    pixels.  That is a real limitation and not one this function hides -- see
    :func:`add_image_insets` for what it costs and what the alternatives are.

    Conversion uses ``cairosvg`` when it is installed and Inkscape otherwise.
    The result is cached beside the SVG as ``<name>.<dpi>dpi.png`` and reused
    while it is newer than its source, since converting on every redraw makes
    iterating on a figure unpleasant.
    """
    import subprocess

    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"no such drawing: {path}")

    target = path.with_suffix(f".{dpi}dpi.png")
    if cache and target.exists() and target.stat().st_mtime >= path.stat().st_mtime:
        return plt.imread(target)

    try:
        import cairosvg

        cairosvg.svg2png(url=str(path), write_to=str(target), dpi=dpi)
    except ImportError:
        inkscape = find_inkscape()
        if inkscape is None:
            raise RuntimeError(
                f"cannot convert {path.name}: matplotlib has no SVG import, and "
                "neither cairosvg nor Inkscape was found.  Install one -- "
                "'pip install cairosvg' is the smaller of the two -- or pass "
                "images that are already PNG"
            ) from None
        subprocess.run(
            [inkscape, str(path), "--export-type=png",
             f"--export-filename={target}", f"--export-dpi={dpi}"],
            check=True, capture_output=True,
        )
    return _trim_transparent(plt.imread(target)) if trim else plt.imread(target)


def _trim_transparent(image: np.ndarray, *, pad: int = 2) -> np.ndarray:
    """Crop the fully transparent border off an RGBA image.

    A drawing exported from Inkscape carries its whole page, so a shape occupying
    a third of a 90 mm canvas arrives with two thirds of it empty.  Placed as an
    inset that reads as a much smaller drawing than asked for, and the sizing
    becomes a matter of guessing how much of the page the artwork uses.
    """
    if image.ndim != 3 or image.shape[2] < 4:
        return image
    opaque = image[:, :, 3] > 0.01
    if not opaque.any():
        return image
    rows = np.flatnonzero(opaque.any(axis=1))
    columns = np.flatnonzero(opaque.any(axis=0))
    top, bottom = max(rows[0] - pad, 0), min(rows[-1] + 1 + pad, image.shape[0])
    left, right = max(columns[0] - pad, 0), min(columns[-1] + 1 + pad, image.shape[1])
    return image[top:bottom, left:right]


def add_image_insets(
    ax,
    positions,
    images,
    *,
    width: float = 0.13,
    y: float = 0.15,
    headroom: float = 0.55,
    expand_x: bool = True,
    dpi: int = 400,
    zoom: float | None = None,
    labels=None,
    label_offset: float = -0.10,
):
    """Put a small drawing under each ``x`` position, in a reserved strip.

    ``width`` is the drawing's width as a fraction of the *axes* width, and the
    scale factor is computed from it.  Sizing by fraction rather than by a raw
    ``zoom`` is what makes the result predictable: a zoom is pixels per pixel, so
    the same number gives wildly different sizes depending on the resolution the
    SVG happened to be rasterised at.  Pass ``zoom`` to override.

    The strip sits in *axes* coordinates, so it stays put whatever the data does,
    and the lower y-limit is extended by ``headroom`` (a fraction of the current
    span) to make room rather than letting the drawings sit over the curves.
    ``expand_x`` widens the x-limits so a drawing at either end is not cut in
    half by the spine.

    ``images`` may be arrays or paths; paths ending in ``.svg`` are converted at
    ``dpi`` by :func:`rasterise_svg`.  Missing or unconvertible drawings are
    skipped with a warning rather than taking the whole figure down -- a figure
    without its decorations is still a figure.
    """
    from matplotlib.offsetbox import AnnotationBbox, OffsetImage

    low, high = ax.get_ylim()
    ax.set_ylim(low - headroom * (high - low), high)

    # A drawing centred on the first or last position hangs half its width over
    # the spine, so make room rather than letting it be clipped.
    if expand_x and len(positions):
        left, right = ax.get_xlim()
        pad = 0.5 * width * (right - left)
        ax.set_xlim(min(left, min(positions) - pad), max(right, max(positions) + pad))

    figure = ax.figure
    axes_width_inches = ax.get_window_extent().width / figure.dpi

    drawn = 0
    for index, (x, image) in enumerate(zip(positions, images)):
        if image is None:
            continue
        try:
            if isinstance(image, (str, Path)):
                image = (
                    rasterise_svg(image, dpi=dpi)
                    if str(image).lower().endswith(".svg")
                    else plt.imread(image)
                )
        except (FileNotFoundError, RuntimeError, OSError) as error:
            warnings.warn(f"inset for x={x} skipped: {error}", RuntimeWarning, stacklevel=2)
            continue

        scale = zoom
        if scale is None:
            wanted_pixels = width * axes_width_inches * figure.dpi
            scale = wanted_pixels / np.shape(image)[1]

        ax.add_artist(AnnotationBbox(
            OffsetImage(image, zoom=scale),
            (x, y),
            xycoords=("data", "axes fraction"),
            frameon=False,
            box_alignment=(0.5, 0.5),
            annotation_clip=False,
        ))
        if labels is not None and index < len(labels) and labels[index]:
            ax.annotate(
                labels[index], (x, y + label_offset),
                xycoords=("data", "axes fraction"),
                ha="center", va="top", fontsize="x-small", color="0.35",
                annotation_clip=False,
            )
        drawn += 1
    return drawn


# --------------------------------------------------------------------------- #
# phase-space animation
# --------------------------------------------------------------------------- #
def one_sigma_ellipse(block) -> tuple[float, float, float]:
    """Width, height and angle (degrees) of a 2x2 covariance block's ellipse.

    The one-sigma ellipse is ``{z : z^T block^-1 z = 1}``: its semi-axes are the
    square roots of the eigenvalues, along the eigenvectors.  So a vacuum block
    ``nu_vac * I`` draws a circle of radius ``sqrt(nu_vac)``, a squeezed state an
    ellipse of the same area, and a heated one a larger ellipse -- the area
    ``pi sqrt(det)`` is the phase-space volume the state occupies, and
    ``sqrt(det)`` is the single-mode symplectic eigenvalue.

    Returned in matplotlib's ``Ellipse`` convention (full widths, not semi-axes)
    so it can be handed straight to the patch.
    """
    values, vectors = np.linalg.eigh(np.asarray(block, dtype=float))
    order = values.argsort()[::-1]
    values, vectors = values[order], vectors[:, order]
    width, height = 2 * np.sqrt(np.maximum(values, 0.0))
    angle = np.degrees(np.arctan2(vectors[1, 0], vectors[0, 0]))
    return float(width), float(height), float(angle)


def covariance_ellipse_animation(
    covariance_series: dict[str, np.ndarray],
    *,
    quadrature_pairs: Sequence[tuple[int, int]] = ((0, 2), (1, 3)),
    limits: float = 8.0,
    interval_ms: int = 15,
    figsize: tuple[float, float] = (10.0, 5.0),
):
    """Animate one-sigma ellipses of selected quadrature pairs.

    Parameters
    ----------
    covariance_series
        Label -> packed covariance time series, all the same length.
    quadrature_pairs
        Which ``(i, j)`` quadratures each subplot shows.  The default pairs each
        position with its conjugate momentum for a two-mode state.
    """
    import matplotlib.animation as animation

    labels = list(covariance_series)
    matrices = {label: unvech(np.asarray(value)) for label, value in covariance_series.items()}
    lengths = {value.shape[2] for value in matrices.values()}
    if len(lengths) != 1:
        raise ValueError(f"all series must have the same length, got {lengths}")
    n_frames = lengths.pop()

    fig, axes = plt.subplots(
        1, len(quadrature_pairs), subplot_kw={"aspect": "equal"}, figsize=figsize
    )
    axes = np.atleast_1d(axes)

    colours = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    ellipses: list[list[Ellipse]] = []
    for ax, (i, j) in zip(axes, quadrature_pairs):
        ax.set_xlim(-limits, limits)
        ax.set_ylim(-limits, limits)
        ax.set_xlabel(rf"$r_{{{i + 1}}}$")
        ax.set_ylabel(rf"$r_{{{j + 1}}}$")
        row = []
        for index, label in enumerate(labels):
            patch = Ellipse(
                (0, 0),
                width=1,
                height=1,
                angle=0,
                edgecolor=colours[index % len(colours)],
                facecolor="none",
                label=label,
            )
            ax.add_patch(patch)
            row.append(patch)
        ax.legend(loc="upper left")
        ellipses.append(row)

    def update(frame: int):
        artists = []
        for row, (i, j) in zip(ellipses, quadrature_pairs):
            for patch, label in zip(row, labels):
                block = matrices[label][:, :, frame][np.ix_([i, j], [i, j])]
                patch.width, patch.height, patch.angle = one_sigma_ellipse(block)
                artists.append(patch)
        return artists

    animation_object = animation.FuncAnimation(
        fig, update, frames=n_frames, interval=interval_ms, blit=True
    )
    return fig, animation_object
