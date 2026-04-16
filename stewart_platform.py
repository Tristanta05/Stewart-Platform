"""
2D Planar Stewart Platform -- Full Numerical Analysis
ME 360 Final Project | Spring 2026

Based on: Sauer, T.D., Numerical Analysis, 3rd Edition,
          Chapter 1 & Reality Check 1

Authors: Andrey Young, Yi-wen Lasure, Joon Kim, Tristan Ta, Andrew Lee

This module implements:
  1. Inverse kinematics  -- given (x, y, theta)       -> find (p1, p2, p3)
  2. Forward kinematics  -- given (p1, p2, p3)     -> find all (x, y, theta) poses
     Solved via Powell's hybrid method (scipy.optimize.fsolve / MINPACK HYBRD)
  3. Parameter sweeps    -- strut lengths, platform geometry, anchor positions, gamma

Mathematical background
-----------------------
The planar platform is a rigid triangle with vertices:
    V1 = (x, y)
    V2 = (x + L3*cos theta,     y + L3*sin theta)
    V3 = (x + L2*cos(theta+gamma),  y + L2*sin(theta+gamma))

Three struts connect V1, V2, V3 to fixed base anchors (0,0), (x1,0), (x2,y2).

Inverse kinematics: distance formula applied directly (Sauer eq. 1.38).
Forward kinematics: solve the 3x3 nonlinear system F(x,y,theta) = 0
                    using Powell's hybrid method with multiple initial guesses.
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import Polygon as MplPolygon
from matplotlib.lines import Line2D
from scipy.optimize import fsolve
import warnings
import os

warnings.filterwarnings("ignore")
os.makedirs("outputs", exist_ok=True)

# ---------------------------------------------------------------------------
# Colour palette
# ---------------------------------------------------------------------------

PALETTE = ["#E63946", "#2196F3", "#4CAF50", "#FF9800", "#9C27B0", "#00BCD4"]


# ---------------------------------------------------------------------------
# 1. Core geometry helpers
# ---------------------------------------------------------------------------

def compute_AB(theta, L2, L3, gamma, x1, x2, y2):
    """
    Compute intermediate variables A2, B2, A3, B3 for a given theta.
    These encode the geometry of each strut relative to the platform origin.
    See Sauer eq. (1.38).
    """
    A2 = L3 * np.cos(theta) - x1
    B2 = L3 * np.sin(theta)
    A3 = L2 * np.cos(theta + gamma) - x2
    B3 = L2 * np.sin(theta + gamma) - y2
    return A2, B2, A3, B3


def platform_vertices(x, y, theta, L2, L3, gamma):
    """Return the three triangle vertices as numpy arrays."""
    v1 = np.array([x, y])
    v2 = np.array([x + L3 * np.cos(theta),         y + L3 * np.sin(theta)])
    v3 = np.array([x + L2 * np.cos(theta + gamma),  y + L2 * np.sin(theta + gamma)])
    return v1, v2, v3


# ---------------------------------------------------------------------------
# 2. Inverse kinematics
# ---------------------------------------------------------------------------

def inverse_kinematics(x, y, theta, L2, L3, gamma, x1, x2, y2):
    """
    Given a platform pose (x, y, theta) and geometry, return strut lengths
    (p1, p2, p3). This is a direct application of the distance formula
    -- Sauer eq. (1.38).
    Used for validation: a correct forward solution must reproduce the
    original struts to within floating-point precision.
    """
    A2, B2, A3, B3 = compute_AB(theta, L2, L3, gamma, x1, x2, y2)
    p1 = np.sqrt(x**2 + y**2)
    p2 = np.sqrt((x + A2)**2 + (y + B2)**2)
    p3 = np.sqrt((x + A3)**2 + (y + B3)**2)
    return p1, p2, p3


# ---------------------------------------------------------------------------
# 3. Forward kinematics (Powell's hybrid method)
# ---------------------------------------------------------------------------

def equations(vars, p1, p2, p3, L2, L3, gamma, x1, x2, y2):
    """
    System of 3 nonlinear equations for Powell's hybrid method (fsolve).
    vars = [x, y, theta]
    Returns [F1, F2, F3] -- all three should equal zero at a valid pose.
    Based on Sauer eq. (1.38).
    """
    x, y, theta = vars
    A2, B2, A3, B3 = compute_AB(theta, L2, L3, gamma, x1, x2, y2)
    F1 = x**2 + y**2 - p1**2
    F2 = (x + A2)**2 + (y + B2)**2 - p2**2
    F3 = (x + A3)**2 + (y + B3)**2 - p3**2
    return [F1, F2, F3]


def f_theta(theta, p1, p2, p3, L2, L3, gamma, x1, x2, y2):
    """
    The scalar equation f(theta) = N1^2 + N2^2 - p1^2 * D^2 = 0
    (Sauer eq. 1.40). Used for visualization of root structure in figures.
    Returns NaN near the degenerate configuration D ~ 0.
    """
    A2, B2, A3, B3 = compute_AB(theta, L2, L3, gamma, x1, x2, y2)
    D = 2.0 * (A2 * B3 - B2 * A3)
    if abs(D) < 1e-14:
        return np.nan
    N1 = (B3 * (p2**2 - p1**2 - A2**2 - B2**2)
        - B2 * (p3**2 - p1**2 - A3**2 - B3**2))
    N2 = (-A3 * (p2**2 - p1**2 - A2**2 - B2**2)
        +  A2 * (p3**2 - p1**2 - A3**2 - B3**2))
    return N1**2 + N2**2 - p1**2 * D**2


def theta_to_pose(theta, p1, p2, p3, L2, L3, gamma, x1, x2, y2):
    """
    Convert a root theta into a full pose (x, y, theta) via Sauer eq. (1.39).
    Returns None if the configuration is degenerate (D ~ 0).
    Used to generate initial guesses for Powell's hybrid method.
    """
    A2, B2, A3, B3 = compute_AB(theta, L2, L3, gamma, x1, x2, y2)
    D = 2.0 * (A2 * B3 - B2 * A3)
    if abs(D) < 1e-10:
        return None
    N1 = (B3 * (p2**2 - p1**2 - A2**2 - B2**2)
        - B2 * (p3**2 - p1**2 - A3**2 - B3**2))
    N2 = (-A3 * (p2**2 - p1**2 - A2**2 - B2**2)
        +  A2 * (p3**2 - p1**2 - A3**2 - B3**2))
    return N1 / D, N2 / D, theta


def forward_kinematics(p1, p2, p3, L2, L3, gamma, x1, x2, y2, n_grid=200):
    """
    Find all platform poses given strut lengths (p1, p2, p3).

    Uses Powell's hybrid method (scipy.optimize.fsolve) with multiple
    initial guesses to find all solutions of the 3x3 nonlinear system.

    Strategy:
      1. Sample n_grid initial guesses for theta across [-pi, pi].
      2. For each theta, compute an initial (x, y) guess from eq. (1.39).
      3. Call fsolve (Powell's hybrid method) from each starting point.
      4. Accept solutions where the residual norm < 1e-8.
      5. Deduplicate solutions within tolerance 1e-4.
      6. Verify each solution with inverse kinematics round-trip check.

    Returns list of (x, y, theta) tuples.
    """
    theta_guesses = np.linspace(-np.pi, np.pi, n_grid, endpoint=False)

    raw_solutions = []

    for theta_init in theta_guesses:
        # Get initial x, y guess from the analytic formula
        pose_init = theta_to_pose(theta_init, p1, p2, p3, L2, L3, gamma, x1, x2, y2)
        if pose_init is None:
            x_init, y_init = 0.0, 0.0
        else:
            x_init, y_init, _ = pose_init

        x0 = [x_init, y_init, theta_init]

        try:
            sol, info, ier, msg = fsolve(
                equations, x0,
                args=(p1, p2, p3, L2, L3, gamma, x1, x2, y2),
                full_output=True,
                xtol=1e-10
            )
            # Accept only converged solutions with small residual
            residual = np.linalg.norm(info['fvec'])
            if residual < 1e-8:
                raw_solutions.append(sol)
        except Exception:
            pass

    # Deduplicate: cluster solutions within tolerance
    unique = []
    for sol in raw_solutions:
        x, y, theta = sol
        # Normalize theta to [-pi, pi]
        theta = (theta + np.pi) % (2 * np.pi) - np.pi
        sol_norm = np.array([x, y, theta])
        is_dup = False
        for u in unique:
            if np.linalg.norm(sol_norm - u) < 1e-4:
                is_dup = True
                break
        if not is_dup:
            unique.append(sol_norm)

    # Verify each solution with inverse kinematics
    poses = []
    for sol in unique:
        x, y, theta = sol
        ok, _ = verify_pose(x, y, theta, p1, p2, p3, L2, L3, gamma, x1, x2, y2)
        if ok:
            poses.append((float(x), float(y), float(theta)))

    # Sort by theta for consistent ordering
    poses.sort(key=lambda p: p[2])
    return poses


# ---------------------------------------------------------------------------
# 4. Validation helper
# ---------------------------------------------------------------------------

def verify_pose(x, y, theta, p1_target, p2_target, p3_target,
                L2, L3, gamma, x1, x2, y2, tol=1e-6):
    """
    Round-trip check: plug the forward solution back into inverse kinematics
    and confirm the recovered strut lengths match the originals within tol.
    Returns (ok: bool, (p1_computed, p2_computed, p3_computed)).
    """
    p1c, p2c, p3c = inverse_kinematics(x, y, theta, L2, L3, gamma, x1, x2, y2)
    ok = (abs(p1c - p1_target) < tol and
          abs(p2c - p2_target) < tol and
          abs(p3c - p3_target) < tol)
    return ok, (p1c, p2c, p3c)


# ---------------------------------------------------------------------------
# 5. Drawing utilities
# ---------------------------------------------------------------------------

def draw_platform(ax, x, y, theta, L2, L3, gamma, x1, x2, y2,
                  color="#2196F3", label=None, alpha=1.0):
    """Render one platform pose: filled triangle, outline, struts, joints."""
    v1, v2, v3 = platform_vertices(x, y, theta, L2, L3, gamma)
    anchors = np.array([[0, 0], [x1, 0], [x2, y2]])
    verts   = np.array([v1, v2, v3])

    # Filled semi-transparent triangle
    tri = MplPolygon(verts, closed=True,
                     facecolor=color, edgecolor=color,
                     alpha=0.18 * alpha, zorder=3)
    ax.add_patch(tri)
    # Solid triangle outline
    tri_edge = MplPolygon(verts, closed=True,
                          fill=False, edgecolor=color,
                          linewidth=2.0, alpha=alpha, zorder=4)
    ax.add_patch(tri_edge)

    # Struts (dashed lines from anchor to platform vertex)
    for anch, vert in zip(anchors, verts):
        ax.plot([anch[0], vert[0]], [anch[1], vert[1]],
                linestyle="--", color=color, linewidth=1.4,
                alpha=0.7 * alpha, zorder=2)

    # Fixed anchor pins
    ax.scatter(anchors[:, 0], anchors[:, 1], s=60, color="black", zorder=5)

    # Platform joint dots
    ax.scatter(verts[:, 0], verts[:, 1], s=40, color=color, zorder=6)

    # Optional centroid label
    if label:
        cx = (v1[0] + v2[0] + v3[0]) / 3
        cy = (v1[1] + v2[1] + v3[1]) / 3
        ax.text(cx, cy, label, ha="center", va="center",
                fontsize=8, color=color, fontweight="bold", zorder=7)


def anchor_frame(ax, x1, x2, y2):
    """Draw the fixed base triangle and label the three anchor points."""
    ax.plot([0, x1, x2, 0], [0, 0, y2, 0],
            "k-", linewidth=1.5, alpha=0.3, zorder=1)
    ax.text(-0.1, -0.2, "(0,0)",           ha="right", va="top", fontsize=8, color="gray")
    ax.text(x1 + 0.05, -0.2, f"({x1},0)", ha="left",  va="top", fontsize=8, color="gray")
    ax.text(x2 + 0.1,  y2, f"({x2},{y2})",ha="left",             fontsize=8, color="gray")


def auto_limits(ax, x, y, theta, L2, L3, gamma, x1, x2, y2, pad=0.8):
    """Set axis limits to neatly frame the platform and anchors."""
    v1, v2, v3 = platform_vertices(x, y, theta, L2, L3, gamma)
    all_pts = np.array([[0, 0], [x1, 0], [x2, y2], v1, v2, v3])
    ax.set_xlim(all_pts[:, 0].min() - pad, all_pts[:, 0].max() + pad)
    ax.set_ylim(all_pts[:, 1].min() - pad, all_pts[:, 1].max() + pad)
    ax.set_aspect("equal")


def style_ax(ax):
    """Apply consistent axis styling."""
    ax.set_facecolor("#FFFFFF")
    ax.grid(True, alpha=0.3)
    ax.set_xlabel("x", fontsize=10)
    ax.set_ylabel("y", fontsize=10)


def pi_xticks(ax):
    """Label x-axis in multiples of pi (for theta plots)."""
    ax.set_xticks([-np.pi, -np.pi / 2, 0, np.pi / 2, np.pi])
    ax.set_xticklabels(["-pi", "-pi/2", "0", "pi/2", "pi"])
    ax.set_xlim(-np.pi, np.pi)


# ---------------------------------------------------------------------------
# FIGURE 1 -- Validation (Sauer Figure 1.15 benchmark)
# ---------------------------------------------------------------------------

def fig_validation():
    """
    Reproduce the Sauer Figure 1.15 test case:
      L1=2, L2=L3=sqrt(2), gamma=pi/2, p1=p2=p3=sqrt(5),
      anchors at (0,0), (4,0), (0,4).
    Expected roots: theta = +/-pi/4.

    Panel A: f(theta) curve with roots marked.
    Panel B: Platform pose at theta = -pi/4.
    Panel C: Platform pose at theta = +pi/4.
    Each platform subplot has a verification badge showing recovered strut
    lengths and pass/fail status.
    """
    L2 = np.sqrt(2);  L3 = np.sqrt(2)
    gamma = np.pi / 2
    x1 = 4.0;  x2 = 0.0;  y2 = 4.0
    p1 = p2 = p3 = np.sqrt(5.0)

    print("Validation benchmark: f(+/-pi/4) residuals")
    for t in [-np.pi / 4, np.pi / 4]:
        res = f_theta(t, p1, p2, p3, L2, L3, gamma, x1, x2, y2)
        print(f"  f({t:+.4f}) = {res:.3e}  (target: 0)")

    poses = forward_kinematics(p1, p2, p3, L2, L3, gamma, x1, x2, y2)
    print(f"  Found {len(poses)} poses: theta = {[f'{p[2]:.4f}' for p in poses]}\n")

    fig = plt.figure(figsize=(16, 6))
    fig.patch.set_facecolor("#F8F9FA")
    gs = gridspec.GridSpec(1, 3, figure=fig, wspace=0.35)

    # (A) f(theta) curve
    ax0 = fig.add_subplot(gs[0])
    thetas = np.linspace(-np.pi, np.pi, 2000)
    fv = np.clip([f_theta(t, p1, p2, p3, L2, L3, gamma, x1, x2, y2)
                  for t in thetas], -200, 200)
    ax0.axhline(0, color="gray", linewidth=0.8, linestyle="--")
    ax0.plot(thetas, fv, color="#2196F3", linewidth=2)
    for t, col, lbl in [(-np.pi / 4, PALETTE[0], "theta = -pi/4"),
                         ( np.pi / 4, PALETTE[1], "theta = +pi/4")]:
        ax0.axvline(t, color=col, linewidth=1.5, linestyle=":", label=lbl)
        ax0.plot(t, 0, "o", color=col, markersize=8, zorder=5)
    ax0.set_xlabel("theta  (radians)", fontsize=11)
    ax0.set_ylabel("f(theta)", fontsize=11)
    ax0.set_title("f(theta) -- roots confirm +/-pi/4", fontsize=12, fontweight="bold")
    ax0.legend(fontsize=9)
    ax0.set_facecolor("#FFFFFF")
    pi_xticks(ax0)
    ax0.grid(True, alpha=0.3)

    # (B) and (C) platform poses
    for idx, (pose, title) in enumerate(zip(poses, ["Pose  theta = -pi/4",
                                                     "Pose  theta = +pi/4"])):
        ax = fig.add_subplot(gs[idx + 1])
        xp, yp, tp = pose
        ok, (p1c, p2c, p3c) = verify_pose(xp, yp, tp, p1, p2, p3,
                                           L2, L3, gamma, x1, x2, y2)
        anchor_frame(ax, x1, x2, y2)
        draw_platform(ax, xp, yp, tp, L2, L3, gamma, x1, x2, y2, color=PALETTE[idx])
        auto_limits(ax, xp, yp, tp, L2, L3, gamma, x1, x2, y2)
        ax.set_title(f"{title}\nx={xp:.3f}, y={yp:.3f}, theta={tp:.4f}",
                     fontsize=11, fontweight="bold")
        status = "Valid" if ok else "INVALID"
        ax.text(0.97, 0.03,
                f"p1={p1c:.3f}  p2={p2c:.3f}  p3={p3c:.3f}\n{status}",
                transform=ax.transAxes, ha="right", va="bottom", fontsize=8,
                color="green" if ok else "red",
                bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.8))
        style_ax(ax)

    fig.suptitle("Validation -- Inverse & Forward Kinematics  (Sauer S1, Test Case)",
                 fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig("outputs/fig1_validation.png", dpi=150,
                bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close()
    print("Figure 1 saved -> outputs/fig1_validation.png")


# ---------------------------------------------------------------------------
# FIGURE 2 -- Forward kinematics: all 4 poses (Sauer Step 4)
# ---------------------------------------------------------------------------

def fig_four_poses():
    """
    Sauer Step 4 parameters:
      x1=5, (x2,y2)=(0,6), L1=L3=3, L2=3*sqrt(2), gamma=pi/4, p1=p2=5, p3=3.
    Top row: f(theta) across [-pi, pi] with all 4 roots marked.
    Bottom row: individual subplot for each of the 4 poses, each with a
    verification badge showing the recovered strut lengths.
    """
    L2 = 3 * np.sqrt(2);  L3 = 3.0
    gamma = np.pi / 4
    x1 = 5.0;  x2 = 0.0;  y2 = 6.0
    p1 = 5.0;  p2 = 5.0;  p3 = 3.0

    poses = forward_kinematics(p1, p2, p3, L2, L3, gamma, x1, x2, y2)
    print(f"Step 4 -- found {len(poses)} poses:")

    fig = plt.figure(figsize=(18, 10))
    fig.patch.set_facecolor("#F8F9FA")
    gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.45, wspace=0.35,
                           height_ratios=[1, 1.3])

    # Top: f(theta) spanning all three columns
    ax_f = fig.add_subplot(gs[0, :])
    thetas = np.linspace(-np.pi, np.pi, 4000)
    fv = np.clip([f_theta(t, p1, p2, p3, L2, L3, gamma, x1, x2, y2)
                  for t in thetas], -1e6, 1e6)
    ax_f.axhline(0, color="gray", linewidth=0.8, linestyle="--")
    ax_f.plot(thetas, fv, color="#1565C0", linewidth=2)
    for i, (xp, yp, tp) in enumerate(poses):
        ax_f.axvline(tp, color=PALETTE[i], linewidth=1.5, linestyle=":")
        ax_f.plot(tp, 0, "o", color=PALETTE[i], markersize=9, zorder=5,
                  label=f"Pose {i+1}  theta={tp:.3f}")
        ok, struts = verify_pose(xp, yp, tp, p1, p2, p3, L2, L3, gamma, x1, x2, y2)
        print(f"  Pose {i+1}: x={xp:.4f}, y={yp:.4f}, theta={tp:.4f} | "
              f"p1={struts[0]:.4f} p2={struts[1]:.4f} p3={struts[2]:.4f} "
              f"{'OK' if ok else 'FAIL'}")
    ax_f.set_xlabel("theta (radians)", fontsize=11)
    ax_f.set_ylabel("f(theta)", fontsize=11)
    ax_f.set_title("f(theta) for Step-4 parameters  (p1=5, p2=5, p3=3) -- 4 roots",
                   fontsize=12, fontweight="bold")
    ax_f.legend(fontsize=9, ncol=4)
    ax_f.set_facecolor("#FFFFFF")
    pi_xticks(ax_f)
    ax_f.grid(True, alpha=0.3)

    # Bottom: individual pose subplots (4th centred manually)
    for i, (xp, yp, tp) in enumerate(poses[:4]):
        ax = fig.add_subplot(gs[1, i % 3])
        if i == 3:
            ax.set_position([0.375, 0.02, 0.28, 0.38])
        anchor_frame(ax, x1, x2, y2)
        draw_platform(ax, xp, yp, tp, L2, L3, gamma, x1, x2, y2,
                      color=PALETTE[i], label=f"P{i+1}")
        auto_limits(ax, xp, yp, tp, L2, L3, gamma, x1, x2, y2)
        ax.set_title(f"Pose {i+1}  theta = {tp:.3f} rad",
                     fontsize=11, fontweight="bold")
        ok, st = verify_pose(xp, yp, tp, p1, p2, p3, L2, L3, gamma, x1, x2, y2)
        ax.text(0.97, 0.03,
                f"x={xp:.2f}, y={yp:.2f}\n"
                f"p1={st[0]:.2f}, p2={st[1]:.2f}, p3={st[2]:.2f}",
                transform=ax.transAxes, ha="right", va="bottom", fontsize=8,
                color="green",
                bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.9))
        style_ax(ax)

    fig.suptitle("Forward Kinematics -- All 4 Poses  (Sauer S1, Step 4)",
                 fontsize=14, fontweight="bold")
    plt.savefig("outputs/fig2_four_poses.png", dpi=150,
                bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close()
    print("Figure 2 saved -> outputs/fig2_four_poses.png\n")


# ---------------------------------------------------------------------------
# FIGURE 3 -- Parameter Sweep A: strut length p2
# ---------------------------------------------------------------------------

def fig_strut_sweep():
    """
    Sweep p2 from 0.5 to 12 holding p1=5, p3=3 and all geometry fixed.
    Panel A: root count vs p2 with step plot and fill.
    Panel B: f(theta) curves for p2 = 3.5, 5.0, 7.0 showing root structure.
    Bottom row: all 6 poses for the p2=7 maximum case (Sauer Step 5).
    """
    L2 = 3 * np.sqrt(2);  L3 = 3.0
    gamma = np.pi / 4
    x1 = 5.0;  x2 = 0.0;  y2 = 6.0
    p1 = 5.0;  p3 = 3.0

    p2_vals = np.linspace(0.5, 12.0, 400)
    n_roots = [len(forward_kinematics(p1, p2, p3, L2, L3, gamma, x1, x2, y2))
               for p2 in p2_vals]

    fig = plt.figure(figsize=(16, 10))
    fig.patch.set_facecolor("#F8F9FA")
    gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.45, wspace=0.35)

    # (A) Root count vs p2
    ax0 = fig.add_subplot(gs[0, :2])
    ax0.step(p2_vals, n_roots, where="mid", color="#1565C0", linewidth=2)
    ax0.fill_between(p2_vals, n_roots, step="mid", alpha=0.12, color="#1565C0")
    for level, col, ls in [(2, PALETTE[2], "--"), (4, PALETTE[1], "-."),
                            (6, PALETTE[0], ":")]:
        if level in n_roots:
            ax0.axhline(level, color=col, linewidth=1.2, linestyle=ls,
                        label=f"{level} poses")
    for p2_mark, lbl in [(5.0, "Step 4\np2=5"), (7.0, "Step 5\np2=7")]:
        nr = len(forward_kinematics(p1, p2_mark, p3, L2, L3, gamma, x1, x2, y2))
        ax0.axvline(p2_mark, color="black", linewidth=1.0, linestyle=":")
        ax0.text(p2_mark + 0.1, nr + 0.15, lbl, fontsize=8)
    ax0.set_xlabel("p2 (strut length)", fontsize=11)
    ax0.set_ylabel("Number of poses", fontsize=11)
    ax0.set_yticks([0, 2, 4, 6])
    ax0.set_title("# Poses vs p2  (p1=5, p3=3 fixed)", fontsize=12, fontweight="bold")
    ax0.legend(fontsize=9)
    ax0.set_facecolor("#FFFFFF")
    ax0.grid(True, alpha=0.3)

    # (B) f(theta) shape for 3 representative p2 values
    ax1 = fig.add_subplot(gs[0, 2])
    thetas = np.linspace(-np.pi, np.pi, 2000)
    for p2v, col, lbl in [(3.5, PALETTE[2], "p2=3.5 (2 poses)"),
                           (5.0, PALETTE[1], "p2=5.0 (4 poses)"),
                           (7.0, PALETTE[0], "p2=7.0 (6 poses)")]:
        fv = np.clip([f_theta(t, p1, p2v, p3, L2, L3, gamma, x1, x2, y2)
                      for t in thetas], -2e6, 2e6)
        ax1.plot(thetas, fv / 1e6, color=col, linewidth=1.8, label=lbl)
    ax1.axhline(0, color="gray", linewidth=0.8, linestyle="--")
    ax1.set_xlabel("theta (rad)", fontsize=10)
    ax1.set_ylabel("f(theta) x10^6", fontsize=10)
    ax1.set_title("f(theta) shape for 3 values of p2",
                  fontsize=11, fontweight="bold")
    ax1.legend(fontsize=8)
    ax1.set_facecolor("#FFFFFF")
    ax1.set_xticks([-np.pi, 0, np.pi])
    ax1.set_xticklabels(["-pi", "0", "pi"])
    ax1.set_xlim(-np.pi, np.pi)
    ax1.grid(True, alpha=0.3)

    # Bottom row: all 6 poses for p2=7
    poses6 = forward_kinematics(p1, 7.0, p3, L2, L3, gamma, x1, x2, y2)
    print(f"Step 5 (p2=7) -- found {len(poses6)} poses")
    for i, (xp, yp, tp) in enumerate(poses6[:6]):
        ax = fig.add_subplot(gs[1, i % 3])
        anchor_frame(ax, x1, x2, y2)
        draw_platform(ax, xp, yp, tp, L2, L3, gamma, x1, x2, y2,
                      color=PALETTE[i % 6], label=f"P{i+1}")
        auto_limits(ax, xp, yp, tp, L2, L3, gamma, x1, x2, y2, pad=0.7)
        ax.set_title(f"p2=7, Pose {i+1}  theta={tp:.2f}",
                     fontsize=10, fontweight="bold")
        style_ax(ax)

    fig.suptitle("Strut-Length Sweep -- Effect of p2 on Number of Platform Poses",
                 fontsize=14, fontweight="bold")
    plt.savefig("outputs/fig3_strut_sweep.png", dpi=150,
                bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close()
    print("Figure 3 saved -> outputs/fig3_strut_sweep.png\n")


# ---------------------------------------------------------------------------
# FIGURE 4 -- Parameter Sweep B: platform geometry (L1, L2, L3)
# ---------------------------------------------------------------------------

def fig_geometry_sweep():
    """
    Fix struts (p1=5, p2=5, p3=3) and anchors; vary each of L1, L2, L3.
    Top row: root count vs each Li (step plot with fill).
    Bottom row: platform shape overlay at 20th, 50th, 80th percentile of each
    sweep range, showing how the triangle morphs.
    """
    gamma = np.pi / 4
    x1 = 5.0;  x2 = 0.0;  y2 = 6.0
    p1 = 5.0;  p2 = 5.0;  p3 = 3.0
    L_base = np.array([3.0, 3 * np.sqrt(2), 3.0])   # [L1, L2, L3]

    fig, axes = plt.subplots(2, 3, figsize=(16, 10))
    fig.patch.set_facecolor("#F8F9FA")

    sweep_ranges = {
        "L1": np.linspace(0.5, 7.0, 200),
        "L2": np.linspace(0.5, 9.0, 200),
        "L3": np.linspace(0.5, 7.0, 200),
    }
    colors_sweep = {"L1": PALETTE[0], "L2": PALETTE[1], "L3": PALETTE[2]}

    for col_idx, (param, vals) in enumerate(sweep_ranges.items()):
        ax_top = axes[0, col_idx]
        n_roots_list = []
        for v in vals:
            L1_v, L2_v, L3_v = L_base.copy()
            if param == "L1":
                L1_v = v
            elif param == "L2":
                L2_v = v
            else:
                L3_v = v
            poses = forward_kinematics(p1, p2, p3, L2_v, L3_v, gamma, x1, x2, y2)
            n_roots_list.append(len(poses))

        ax_top.step(vals, n_roots_list, where="mid",
                    color=colors_sweep[param], linewidth=2)
        ax_top.fill_between(vals, n_roots_list, step="mid",
                            alpha=0.12, color=colors_sweep[param])
        base_val = L_base[col_idx]
        ax_top.axvline(base_val, color="black", linewidth=1, linestyle=":",
                       label=f"Base {param}={base_val:.2f}")
        ax_top.set_xlabel(f"{param}", fontsize=11)
        ax_top.set_ylabel("# Poses", fontsize=11)
        ax_top.set_yticks([0, 2, 4, 6])
        ax_top.set_title(f"Poses vs {param}", fontsize=12, fontweight="bold")
        ax_top.legend(fontsize=8)
        ax_top.set_facecolor("#FFFFFF")
        ax_top.grid(True, alpha=0.3)

        # Overlay 3 platform shapes at 20th/50th/80th percentile values
        ax_bot = axes[1, col_idx]
        sample_vals = np.percentile(vals, [20, 50, 80])
        for sv, col in zip(sample_vals, [PALETTE[3], PALETTE[4], PALETTE[5]]):
            L1_v, L2_v, L3_v = L_base.copy()
            if param == "L1":
                L1_v = sv
            elif param == "L2":
                L2_v = sv
            else:
                L3_v = sv
            poses = forward_kinematics(p1, p2, p3, L2_v, L3_v, gamma, x1, x2, y2)
            if poses:
                xp, yp, tp = poses[0]
                draw_platform(ax_bot, xp, yp, tp, L2_v, L3_v, gamma, x1, x2, y2,
                              color=col, alpha=0.9)
        anchor_frame(ax_bot, x1, x2, y2)
        ax_bot.set_aspect("equal")
        ax_bot.set_xlim(-2, 9);  ax_bot.set_ylim(-2, 9)
        ax_bot.set_title(
            f"Platform shape at {param} in "
            f"{{{sample_vals[0]:.1f}, {sample_vals[1]:.1f}, {sample_vals[2]:.1f}}}",
            fontsize=9, fontweight="bold")
        ax_bot.set_facecolor("#FFFFFF")
        ax_bot.set_xlabel("x");  ax_bot.set_ylabel("y")
        ax_bot.grid(True, alpha=0.3)
        handles = [Line2D([0], [0], color=c, linewidth=2, label=f"{param}={sv:.1f}")
                   for c, sv in zip([PALETTE[3], PALETTE[4], PALETTE[5]], sample_vals)]
        ax_bot.legend(handles=handles, fontsize=8)

    fig.suptitle("Geometry Sweep -- Effect of L1, L2, L3 on Platform Poses",
                 fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig("outputs/fig4_geometry_sweep.png", dpi=150,
                bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close()
    print("Figure 4 saved -> outputs/fig4_geometry_sweep.png\n")


# ---------------------------------------------------------------------------
# FIGURE 5 -- Parameter Sweep C: anchor positions (x1, x2, y2)
# ---------------------------------------------------------------------------

def fig_anchor_sweep():
    """
    Fix platform geometry and struts; sweep each anchor coordinate individually.
    Shows how widening or shifting the base triangle changes the number of poses.
    x1: right anchor (default 5)
    x2: top anchor x-coord (default 0)
    y2: top anchor y-coord (default 6)
    """
    L2 = 3 * np.sqrt(2);  L3 = 3.0
    gamma = np.pi / 4
    p1 = 5.0;  p2 = 5.0;  p3 = 3.0
    base = dict(x1=5.0, x2=0.0, y2=6.0)

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    fig.patch.set_facecolor("#F8F9FA")

    params = {
        "x1": (np.linspace(2.0, 10.0, 300), PALETTE[0]),
        "x2": (np.linspace(-4.0,  4.0, 300), PALETTE[1]),
        "y2": (np.linspace(2.0, 10.0, 300), PALETTE[2]),
    }

    for ax, (param, (vals, col)) in zip(axes, params.items()):
        n_roots_list = []
        for v in vals:
            kw = dict(base)
            kw[param] = v
            poses = forward_kinematics(p1, p2, p3, L2, L3, gamma,
                                       kw["x1"], kw["x2"], kw["y2"])
            n_roots_list.append(len(poses))

        ax.step(vals, n_roots_list, where="mid", color=col, linewidth=2)
        ax.fill_between(vals, n_roots_list, step="mid", alpha=0.12, color=col)
        ax.axvline(base[param], color="black", linewidth=1.2, linestyle=":",
                   label=f"Base {param}={base[param]}")
        ax.set_xlabel(f"{param}", fontsize=11)
        ax.set_ylabel("# Poses", fontsize=11)
        ax.set_yticks([0, 2, 4, 6])
        ax.set_title(f"Poses vs anchor {param}", fontsize=12, fontweight="bold")
        ax.legend(fontsize=9)
        ax.set_facecolor("#FFFFFF")
        ax.grid(True, alpha=0.3)

    fig.suptitle("Anchor-Point Sweep -- Effect of x1, x2, y2 on Feasible Configurations",
                 fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig("outputs/fig5_anchor_sweep.png", dpi=150,
                bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close()
    print("Figure 5 saved -> outputs/fig5_anchor_sweep.png\n")


# ---------------------------------------------------------------------------
# FIGURE 6 -- Parameter Sweep D: platform angle gamma
# ---------------------------------------------------------------------------

def fig_gamma_sweep():
    """
    Fix everything except gamma; sweep gamma in (0, pi).
    Left: root count vs gamma with pi-fraction x-axis labels.
    Right: overlay of first-pose platform shape at gamma = pi/6, pi/4, pi/3,
    pi/2, illustrating how the triangle geometry changes with the interior angle.
    """
    L2 = 3 * np.sqrt(2);  L3 = 3.0
    x1 = 5.0;  x2 = 0.0;  y2 = 6.0
    p1 = 5.0;  p2 = 5.0;  p3 = 3.0

    gamma_vals = np.linspace(0.05, np.pi - 0.05, 300)
    n_roots_list = [len(forward_kinematics(p1, p2, p3, L2, L3, g, x1, x2, y2))
                    for g in gamma_vals]

    fig = plt.figure(figsize=(16, 7))
    fig.patch.set_facecolor("#F8F9FA")
    gs = gridspec.GridSpec(1, 2, figure=fig, wspace=0.35)

    # Left: root count
    ax0 = fig.add_subplot(gs[0])
    ax0.step(gamma_vals, n_roots_list, where="mid", color=PALETTE[4], linewidth=2)
    ax0.fill_between(gamma_vals, n_roots_list, step="mid",
                     alpha=0.12, color=PALETTE[4])
    ax0.axvline(np.pi / 4, color="black", linewidth=1, linestyle=":",
                label="gamma = pi/4 (base)")
    ax0.axvline(np.pi / 2, color="gray",  linewidth=1, linestyle="--",
                label="gamma = pi/2")
    ax0.set_xlabel("gamma (radians)", fontsize=11)
    ax0.set_ylabel("# Poses", fontsize=11)
    ax0.set_yticks([0, 2, 4, 6])
    ax0.set_title("Poses vs gamma (platform angle)", fontsize=12, fontweight="bold")
    ax0.legend(fontsize=9)
    ax0.set_facecolor("#FFFFFF")
    ax0.set_xticks([0, np.pi / 4, np.pi / 2, 3 * np.pi / 4, np.pi])
    ax0.set_xticklabels(["0", "pi/4", "pi/2", "3pi/4", "pi"])
    ax0.grid(True, alpha=0.3)

    # Right: overlay platform shapes for 4 sample gamma values
    ax1 = fig.add_subplot(gs[1])
    sample_gammas = [np.pi / 6, np.pi / 4, np.pi / 3, np.pi / 2]
    labels_g      = ["gamma=pi/6", "gamma=pi/4", "gamma=pi/3", "gamma=pi/2"]
    for g, col, lbl in zip(sample_gammas, PALETTE[:4], labels_g):
        poses = forward_kinematics(p1, p2, p3, L2, L3, g, x1, x2, y2)
        if poses:
            xp, yp, tp = poses[0]
            draw_platform(ax1, xp, yp, tp, L2, L3, g, x1, x2, y2,
                          color=col, alpha=0.9)
    anchor_frame(ax1, x1, x2, y2)
    ax1.set_aspect("equal")
    ax1.set_xlim(-2, 9);  ax1.set_ylim(-2, 9)
    ax1.set_title("Platform shape for 4 values of gamma\n(first pose each)",
                  fontsize=11, fontweight="bold")
    ax1.set_facecolor("#FFFFFF")
    ax1.set_xlabel("x");  ax1.set_ylabel("y")
    ax1.grid(True, alpha=0.3)
    handles = [Line2D([0], [0], color=c, linewidth=2, label=l)
               for c, l in zip(PALETTE[:4], labels_g)]
    ax1.legend(handles=handles, fontsize=9)

    fig.suptitle("Gamma Sweep -- Effect of Platform Angle on Shape and Feasible Poses",
                 fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig("outputs/fig6_gamma_sweep.png", dpi=150,
                bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close()
    print("Figure 6 saved -> outputs/fig6_gamma_sweep.png\n")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print("=" * 60)
    print("2D Planar Stewart Platform -- Numerical Analysis")
    print("ME 360 | Based on Sauer 3rd Ed., Chapter 1, Reality Check 1")
    print("=" * 60)

    print("\n-- Figure 1: Validation (Sauer Fig. 1.15) --")
    fig_validation()

    print("\n-- Figure 2: Forward kinematics -- 4 poses (Sauer Step 4) --")
    fig_four_poses()

    print("\n-- Figure 3: Parameter Sweep A -- strut length p2 --")
    fig_strut_sweep()

    print("\n-- Figure 4: Parameter Sweep B -- platform geometry L1, L2, L3 --")
    fig_geometry_sweep()

    print("\n-- Figure 5: Parameter Sweep C -- anchor positions x1, x2, y2 --")
    fig_anchor_sweep()

    print("\n-- Figure 6: Parameter Sweep D -- platform angle gamma --")
    fig_gamma_sweep()

    print("\nAll figures saved to outputs/")
