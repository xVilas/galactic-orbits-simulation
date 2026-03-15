"""
galactic-orbits-simulation
==========================
Numerical integration of stellar orbits in a Milky Way-like gravitational
potential modelled as an NFW dark matter halo.

Three scenarios are simulated:
  1. Single star integrator comparison: Euler vs RK4.
  2. Stellar disk (10, 100, 1000 stars) external potential only.
  3. Stellar disk (10, 100 stars) external potential + stellar self-gravity,
     varying the gravitational softening length.


Plots are saved to results/plots/.
For interactive animations see galactic_orbits.ipynb.
"""

import os
import time
import numpy as np
import matplotlib.pyplot as plt

import config as cfg
from modules import (
    acceleration,
    acceleration_with_selfgravity,
    euler,
    rk4,
    integrate,
    make_animation,
    save_animation,
)


def ensure_dirs():
    os.makedirs(cfg.PLOTS_DIR, exist_ok=True)
    os.makedirs(cfg.ANIMATIONS_DIR, exist_ok=True)


def load_disk(n_stars):
    data = np.loadtxt(cfg.DISK_FILES[n_stars])
    m_star, x, y, z, vx, vy, vz = data.T
    return m_star, x, y, z, vx, vy, vz


def plot_orbits_2d_3d(x_rk4, y_rk4, z_rk4, n, title, path):
    """Save a side-by-side 2D/3D orbit plot."""
    fig = plt.figure(figsize=(14, 6))
    fig.suptitle(title)

    ax2d = fig.add_subplot(1, 2, 1)
    for j in range(n):
        ax2d.plot(x_rk4[j], y_rk4[j], lw=0.5, alpha=0.7)
    ax2d.set_xlabel("X [kpc]")
    ax2d.set_ylabel("Y [kpc]")
    ax2d.set_aspect("equal")
    ax2d.grid(alpha=0.3)

    ax3d = fig.add_subplot(1, 2, 2, projection="3d")
    for j in range(min(n, 100)):
        ax3d.plot(x_rk4[j], y_rk4[j], z_rk4[j], lw=0.4, alpha=0.6)
    ax3d.set_xlabel("X [kpc]")
    ax3d.set_ylabel("Y [kpc]")
    ax3d.set_zlabel("Z [kpc]")

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig(path, dpi=150)
    plt.close()


def integrator_comparison():
    """Euler vs RK4 for a single star — illustrates integrator accuracy."""
    print("Integrator comparison (single star)")

    pos_eu, _ = integrate(
        euler, cfg.SUN_POS0, cfg.SUN_VEL0, cfg.N_STEPS, cfg.DT, acceleration
    )
    pos_rk, _ = integrate(
        rk4, cfg.SUN_POS0, cfg.SUN_VEL0, cfg.N_STEPS, cfg.DT, acceleration
    )

    r_eu = np.linalg.norm(pos_eu, axis=1)
    r_rk = np.linalg.norm(pos_rk, axis=1)
    print(f"  Euler  radius drift: {r_eu.max() - r_eu.min():.4f} kpc")
    print(f"  RK4    radius drift: {r_rk.max() - r_rk.min():.4f} kpc")

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle("Integrator comparison — Euler vs RK4")

    for ax, pos, label, color in zip(
        axes,
        [pos_eu, pos_rk],
        ["Euler (1st order)", "RK4 (4th order)"],
        ["steelblue", "tomato"],
    ):
        ax.plot(pos[:, 0], pos[:, 1], color=color, lw=1)
        ax.plot(*cfg.SUN_POS0[:2], "ko", ms=5, label="Start")
        ax.set_title(label)
        ax.set_xlabel("X [kpc]")
        ax.set_ylabel("Y [kpc]")
        ax.set_aspect("equal")
        ax.grid(alpha=0.3)
        ax.legend()

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    path = os.path.join(cfg.PLOTS_DIR, "euler_vs_rk4.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"  Saved {path}\n")


def disk_no_selfgravity():
    """Stellar disk orbits in the NFW potential — no self-gravity."""
    print("Stellar disk — external potential only")

    n = cfg.N_STEPS
    dt = cfg.DT

    for n_stars in [10, 100, 1000]:
        m_star, x_star, y_star, z_star, vx_star, vy_star, vz_star = load_disk(n_stars)

        x_rk4 = np.zeros((n_stars, n))
        y_rk4 = np.zeros((n_stars, n))
        z_rk4 = np.zeros((n_stars, n))
        vx_rk4 = np.zeros((n_stars, n))
        vy_rk4 = np.zeros((n_stars, n))
        vz_rk4 = np.zeros((n_stars, n))

        x_rk4[:, 0] = x_star
        y_rk4[:, 0] = y_star
        z_rk4[:, 0] = z_star
        vx_rk4[:, 0] = vx_star
        vy_rk4[:, 0] = vy_star
        vz_rk4[:, 0] = vz_star

        t0 = time.time()
        for i in range(1, n):
            for j in range(n_stars):
                ax1, ay1, az1 = acceleration(
                    x_rk4[j, i - 1], y_rk4[j, i - 1], z_rk4[j, i - 1]
                )
                k1x, k1y, k1z = vx_rk4[j, i - 1], vy_rk4[j, i - 1], vz_rk4[j, i - 1]

                ax2, ay2, az2 = acceleration(
                    x_rk4[j, i - 1] + (dt / 2) * k1x,
                    y_rk4[j, i - 1] + (dt / 2) * k1y,
                    z_rk4[j, i - 1] + (dt / 2) * k1z,
                )
                k2x, k2y, k2z = (
                    vx_rk4[j, i - 1] + (dt / 2) * ax1,
                    vy_rk4[j, i - 1] + (dt / 2) * ay1,
                    vz_rk4[j, i - 1] + (dt / 2) * az1,
                )

                ax3, ay3, az3 = acceleration(
                    x_rk4[j, i - 1] + (dt / 2) * k2x,
                    y_rk4[j, i - 1] + (dt / 2) * k2y,
                    z_rk4[j, i - 1] + (dt / 2) * k2z,
                )
                k3x, k3y, k3z = (
                    vx_rk4[j, i - 1] + (dt / 2) * ax2,
                    vy_rk4[j, i - 1] + (dt / 2) * ay2,
                    vz_rk4[j, i - 1] + (dt / 2) * az2,
                )

                ax4, ay4, az4 = acceleration(
                    x_rk4[j, i - 1] + dt * k3x,
                    y_rk4[j, i - 1] + dt * k3y,
                    z_rk4[j, i - 1] + dt * k3z,
                )
                k4x, k4y, k4z = (
                    vx_rk4[j, i - 1] + dt * ax3,
                    vy_rk4[j, i - 1] + dt * ay3,
                    vz_rk4[j, i - 1] + dt * az3,
                )

                x_rk4[j, i] = x_rk4[j, i - 1] + (dt / 6) * (
                    k1x + 2 * k2x + 2 * k3x + k4x
                )
                y_rk4[j, i] = y_rk4[j, i - 1] + (dt / 6) * (
                    k1y + 2 * k2y + 2 * k3y + k4y
                )
                z_rk4[j, i] = z_rk4[j, i - 1] + (dt / 6) * (
                    k1z + 2 * k2z + 2 * k3z + k4z
                )
                vx_rk4[j, i] = vx_rk4[j, i - 1] + (dt / 6) * (
                    ax1 + 2 * ax2 + 2 * ax3 + ax4
                )
                vy_rk4[j, i] = vy_rk4[j, i - 1] + (dt / 6) * (
                    ay1 + 2 * ay2 + 2 * ay3 + ay4
                )
                vz_rk4[j, i] = vz_rk4[j, i - 1] + (dt / 6) * (
                    az1 + 2 * az2 + 2 * az3 + az4
                )

        print(f"  N={n_stars:4d}  wall time: {time.time() - t0:.1f} s")

        path = os.path.join(cfg.PLOTS_DIR, f"disk_{n_stars}stars_no_selfgravity.png")
        plot_orbits_2d_3d(
            x_rk4,
            y_rk4,
            z_rk4,
            n_stars,
            f"{n_stars} stars — NFW potential, no self-gravity",
            path,
        )
        print(f"  Saved {path}")

    print()


def disk_with_selfgravity():
    """Stellar disk orbits including self-gravity with softening."""
    print("Stellar disk — with self-gravity")

    n = cfg.N_STEPS
    dt = cfg.DT

    for n_stars in [10, 100]:
        m_star, x_star, y_star, z_star, vx_star, vy_star, vz_star = load_disk(n_stars)

        for e in cfg.SOFTENING_VALUES:
            x_rk4 = np.zeros((n_stars, n))
            y_rk4 = np.zeros((n_stars, n))
            z_rk4 = np.zeros((n_stars, n))
            vx_rk4 = np.zeros((n_stars, n))
            vy_rk4 = np.zeros((n_stars, n))
            vz_rk4 = np.zeros((n_stars, n))

            x_rk4[:, 0] = x_star
            y_rk4[:, 0] = y_star
            z_rk4[:, 0] = z_star
            vx_rk4[:, 0] = vx_star
            vy_rk4[:, 0] = vy_star
            vz_rk4[:, 0] = vz_star

            t0 = time.time()
            for i in range(1, n):
                for j in range(n_stars):
                    ax1, ay1, az1 = acceleration_with_selfgravity(
                        x_rk4[j, i - 1],
                        y_rk4[j, i - 1],
                        z_rk4[j, i - 1],
                        x_rk4[:, i - 1],
                        y_rk4[:, i - 1],
                        z_rk4[:, i - 1],
                        m_star,
                        e,
                    )
                    k1x, k1y, k1z = vx_rk4[j, i - 1], vy_rk4[j, i - 1], vz_rk4[j, i - 1]

                    ax2, ay2, az2 = acceleration_with_selfgravity(
                        x_rk4[j, i - 1] + (dt / 2) * k1x,
                        y_rk4[j, i - 1] + (dt / 2) * k1y,
                        z_rk4[j, i - 1] + (dt / 2) * k1z,
                        x_rk4[:, i - 1] + (dt / 2) * vx_rk4[:, i - 1],
                        y_rk4[:, i - 1] + (dt / 2) * vy_rk4[:, i - 1],
                        z_rk4[:, i - 1] + (dt / 2) * vz_rk4[:, i - 1],
                        m_star,
                        e,
                    )
                    k2x, k2y, k2z = (
                        vx_rk4[j, i - 1] + (dt / 2) * ax1,
                        vy_rk4[j, i - 1] + (dt / 2) * ay1,
                        vz_rk4[j, i - 1] + (dt / 2) * az1,
                    )

                    ax3, ay3, az3 = acceleration_with_selfgravity(
                        x_rk4[j, i - 1] + (dt / 2) * k2x,
                        y_rk4[j, i - 1] + (dt / 2) * k2y,
                        z_rk4[j, i - 1] + (dt / 2) * k2z,
                        x_rk4[:, i - 1] + (dt / 2) * vx_rk4[:, i - 1],
                        y_rk4[:, i - 1] + (dt / 2) * vy_rk4[:, i - 1],
                        z_rk4[:, i - 1] + (dt / 2) * vz_rk4[:, i - 1],
                        m_star,
                        e,
                    )
                    k3x, k3y, k3z = (
                        vx_rk4[j, i - 1] + (dt / 2) * ax2,
                        vy_rk4[j, i - 1] + (dt / 2) * ay2,
                        vz_rk4[j, i - 1] + (dt / 2) * az2,
                    )

                    ax4, ay4, az4 = acceleration_with_selfgravity(
                        x_rk4[j, i - 1] + dt * k3x,
                        y_rk4[j, i - 1] + dt * k3y,
                        z_rk4[j, i - 1] + dt * k3z,
                        x_rk4[:, i - 1] + dt * vx_rk4[:, i - 1],
                        y_rk4[:, i - 1] + dt * vy_rk4[:, i - 1],
                        z_rk4[:, i - 1] + dt * vz_rk4[:, i - 1],
                        m_star,
                        e,
                    )
                    k4x, k4y, k4z = (
                        vx_rk4[j, i - 1] + dt * ax3,
                        vy_rk4[j, i - 1] + dt * ay3,
                        vz_rk4[j, i - 1] + dt * az3,
                    )

                    x_rk4[j, i] = x_rk4[j, i - 1] + (dt / 6) * (
                        k1x + 2 * k2x + 2 * k3x + k4x
                    )
                    y_rk4[j, i] = y_rk4[j, i - 1] + (dt / 6) * (
                        k1y + 2 * k2y + 2 * k3y + k4y
                    )
                    z_rk4[j, i] = z_rk4[j, i - 1] + (dt / 6) * (
                        k1z + 2 * k2z + 2 * k3z + k4z
                    )
                    vx_rk4[j, i] = vx_rk4[j, i - 1] + (dt / 6) * (
                        ax1 + 2 * ax2 + 2 * ax3 + ax4
                    )
                    vy_rk4[j, i] = vy_rk4[j, i - 1] + (dt / 6) * (
                        ay1 + 2 * ay2 + 2 * ay3 + ay4
                    )
                    vz_rk4[j, i] = vz_rk4[j, i - 1] + (dt / 6) * (
                        az1 + 2 * az2 + 2 * az3 + az4
                    )

            print(f"  N={n_stars:3d}  e={e:.3f}  wall time: {time.time() - t0:.1f} s")

            e_str = str(e).replace(".", "")
            path = os.path.join(
                cfg.PLOTS_DIR, f"disk_{n_stars}stars_softening{e_str}.png"
            )
            plot_orbits_2d_3d(
                x_rk4,
                y_rk4,
                z_rk4,
                n_stars,
                f"{n_stars} stars — NFW + self-gravity, ε = {e} kpc",
                path,
            )
            print(f"  Saved {path}")

    print()


def save_animations():
    """Save GIF animations using the make_animation module for key scenarios."""
    print("Saving animations")

    # Single star — RK4
    from modules import rk4 as _rk4

    pos_rk4, _ = integrate(
        _rk4, cfg.SUN_POS0, cfg.SUN_VEL0, cfg.N_STEPS, cfg.DT, acceleration
    )
    ani = make_animation(pos_rk4, title="Single star — RK4", subsample=2)
    path = os.path.join(cfg.ANIMATIONS_DIR, "single_star_rk4.gif")
    save_animation(ani, path)

    # 10-star disk — no self-gravity
    m_star, x_star, y_star, z_star, vx_star, vy_star, vz_star = load_disk(10)
    n, dt = cfg.N_STEPS, cfg.DT
    n_stars = 10
    x_rk4 = np.zeros((n_stars, n))
    y_rk4 = np.zeros((n_stars, n))
    z_rk4 = np.zeros((n_stars, n))
    vx_rk4 = np.zeros((n_stars, n))
    vy_rk4 = np.zeros((n_stars, n))
    vz_rk4 = np.zeros((n_stars, n))
    x_rk4[:, 0] = x_star
    y_rk4[:, 0] = y_star
    z_rk4[:, 0] = z_star
    vx_rk4[:, 0] = vx_star
    vy_rk4[:, 0] = vy_star
    vz_rk4[:, 0] = vz_star
    for i in range(1, n):
        for j in range(n_stars):
            pos_j, vel_j = _rk4(
                np.array([x_rk4[j, i - 1], y_rk4[j, i - 1], z_rk4[j, i - 1]]),
                np.array([vx_rk4[j, i - 1], vy_rk4[j, i - 1], vz_rk4[j, i - 1]]),
                dt,
                acceleration,
            )
            x_rk4[j, i], y_rk4[j, i], z_rk4[j, i] = pos_j
            vx_rk4[j, i], vy_rk4[j, i], vz_rk4[j, i] = vel_j
    pos = np.stack([x_rk4, y_rk4, z_rk4], axis=2)
    ani = make_animation(
        pos, title="10 stars — NFW potential, no self-gravity", subsample=2
    )
    path = os.path.join(cfg.ANIMATIONS_DIR, "disk_10stars_no_selfgravity.gif")
    save_animation(ani, path)

    print()


if __name__ == "__main__":
    ensure_dirs()
    integrator_comparison()
    disk_no_selfgravity()
    disk_with_selfgravity()
    save_animations()
