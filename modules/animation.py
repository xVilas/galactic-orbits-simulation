import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation


def make_animation(positions, title='', xlim=None, ylim=None,
                   interval=30, frames=None, subsample=1):
    """
    Create a 2D orbit animation for one or more particles.

    Parameters
    ----------
    positions : array, shape (n_steps, 3) or (N, n_steps, 3)
        Particle trajectories. Single particle: (n_steps, 3).
        Multiple particles: (N, n_steps, 3).
    title : str
        Plot title.
    xlim, ylim : tuple (min, max) or None
        Axis limits. If None, determined from data.
    interval : int
        Delay between frames in milliseconds.
    frames : int or None
        Number of frames to animate. If None, uses all time steps.
    subsample : int
        Use every nth frame (useful for large simulations).

    Returns
    -------
    FuncAnimation object.
    """
    # Normalise to shape (N, n_steps, 3)
    if positions.ndim == 2:
        positions = positions[np.newaxis, :, :]   # (1, n_steps, 3)

    N, n_steps, _ = positions.shape

    # Subsample
    pos = positions[:, ::subsample, :]
    n_frames = pos.shape[1] if frames is None else min(frames, pos.shape[1])

    # Axis limits
    all_x = pos[:, :, 0]
    all_y = pos[:, :, 1]
    if xlim is None:
        margin = (all_x.max() - all_x.min()) * 0.05
        xlim = (all_x.min() - margin, all_x.max() + margin)
    if ylim is None:
        margin = (all_y.max() - all_y.min()) * 0.05
        ylim = (all_y.min() - margin, all_y.max() + margin)

    fig, ax = plt.subplots(figsize=(7, 7))
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_aspect('equal')
    ax.set_title(title)
    ax.set_xlabel('X [kpc]')
    ax.set_ylabel('Y [kpc]')

    orbit_lines = [ax.plot([], [], linestyle='dashed', linewidth=0.8, alpha=0.6)[0]
                   for _ in range(N)]
    dots = [ax.plot([], [], 'o', markersize=4)[0] for _ in range(N)]

    def init():
        for line, dot in zip(orbit_lines, dots):
            line.set_data([], [])
            dot.set_data([], [])
        return orbit_lines + dots

    def animate(frame):
        for j, (line, dot) in enumerate(zip(orbit_lines, dots)):
            line.set_data(pos[j, :frame, 0], pos[j, :frame, 1])
            dot.set_data([pos[j, frame, 0]], [pos[j, frame, 1]])
        return orbit_lines + dots

    plt.close()
    ani = FuncAnimation(fig, animate, frames=n_frames,
                        init_func=init, interval=interval, blit=True)
    return ani


def save_animation(ani, path, fps=30, writer='pillow'):
    """
    Save a FuncAnimation to file.

    Parameters
    ----------
    ani : FuncAnimation
    path : str
        Output path. Use .gif for pillow writer, .mp4 for ffmpeg.
    fps : int
    writer : str
        'pillow' (no ffmpeg needed) or 'ffmpeg'.
    """
    ani.save(path, writer=writer, fps=fps)
    print(f'Animation saved to {path}')
