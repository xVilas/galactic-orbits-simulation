import numpy as np


def euler(pos, vel, dt, accel_func, **kwargs):
    """
    First-order Euler integrator for a single time step.

    Parameters
    ----------
    pos : array, shape (3,)
        Current position [x, y, z].
    vel : array, shape (3,)
        Current velocity [vx, vy, vz].
    dt : float
        Time step.
    accel_func : callable
        Function accel_func(x, y, z, **kwargs) → (ax, ay, az).
    **kwargs
        Additional arguments passed to accel_func.

    Returns
    -------
    pos_new : array, shape (3,)
    vel_new : array, shape (3,)
    """
    x, y, z = pos
    vx, vy, vz = vel

    ax, ay, az = accel_func(x, y, z, **kwargs)

    pos_new = pos + dt * vel
    vel_new = vel + dt * np.array([ax, ay, az])

    return pos_new, vel_new


def rk2(pos, vel, dt, accel_func, **kwargs):
    """
    Second-order Runge-Kutta (midpoint method) for a single time step.

    Parameters
    ----------
    pos : array, shape (3,)
        Current position [x, y, z].
    vel : array, shape (3,)
        Current velocity [vx, vy, vz].
    dt : float
        Time step.
    accel_func : callable
        Function accel_func(x, y, z, **kwargs) → (ax, ay, az).
    **kwargs
        Additional arguments passed to accel_func.

    Returns
    -------
    pos_new : array, shape (3,)
    vel_new : array, shape (3,)
    """
    x, y, z = pos
    vx, vy, vz = vel

    # k1
    ax1, ay1, az1 = accel_func(x, y, z, **kwargs)
    k1_pos = vel
    k1_vel = np.array([ax1, ay1, az1])

    # k2 (midpoint)
    pos_mid = pos + (dt / 2) * k1_pos
    vel_mid = vel + (dt / 2) * k1_vel
    ax2, ay2, az2 = accel_func(*pos_mid, **kwargs)
    k2_pos = vel_mid
    k2_vel = np.array([ax2, ay2, az2])

    pos_new = pos + dt * k2_pos
    vel_new = vel + dt * k2_vel

    return pos_new, vel_new


def rk4(pos, vel, dt, accel_func, **kwargs):
    """
    Fourth-order Runge-Kutta integrator for a single time step.

    Parameters
    ----------
    pos : array, shape (3,)
        Current position [x, y, z].
    vel : array, shape (3,)
        Current velocity [vx, vy, vz].
    dt : float
        Time step.
    accel_func : callable
        Function accel_func(x, y, z, **kwargs) → (ax, ay, az).
    **kwargs
        Additional arguments passed to accel_func.

    Returns
    -------
    pos_new : array, shape (3,)
    vel_new : array, shape (3,)
    """
    x, y, z = pos
    vx, vy, vz = vel

    # k1
    ax1, ay1, az1 = accel_func(x, y, z, **kwargs)
    k1_pos = vel
    k1_vel = np.array([ax1, ay1, az1])

    # k2
    ax2, ay2, az2 = accel_func(*(pos + (dt / 2) * k1_pos), **kwargs)
    k2_pos = vel + (dt / 2) * k1_vel
    k2_vel = np.array([ax2, ay2, az2])

    # k3
    ax3, ay3, az3 = accel_func(*(pos + (dt / 2) * k2_pos), **kwargs)
    k3_pos = vel + (dt / 2) * k2_vel
    k3_vel = np.array([ax3, ay3, az3])

    # k4
    ax4, ay4, az4 = accel_func(*(pos + dt * k3_pos), **kwargs)
    k4_pos = vel + dt * k3_vel
    k4_vel = np.array([ax4, ay4, az4])

    pos_new = pos + (dt / 6) * (k1_pos + 2 * k2_pos + 2 * k3_pos + k4_pos)
    vel_new = vel + (dt / 6) * (k1_vel + 2 * k2_vel + 2 * k3_vel + k4_vel)

    return pos_new, vel_new


def integrate(integrator, pos0, vel0, n_steps, dt, accel_func, **kwargs):
    """
    Run a full orbit integration for a single particle.

    Parameters
    ----------
    integrator : callable
        One of euler, rk2 or rk4.
    pos0 : array, shape (3,)
        Initial position [x, y, z].
    vel0 : array, shape (3,)
        Initial velocity [vx, vy, vz].
    n_steps : int
        Number of time steps.
    dt : float
        Time step size.
    accel_func : callable
        Acceleration function.
    **kwargs
        Passed to accel_func.

    Returns
    -------
    positions : array, shape (n_steps, 3)
    velocities : array, shape (n_steps, 3)
    """
    positions = np.zeros((n_steps, 3))
    velocities = np.zeros((n_steps, 3))

    positions[0] = pos0
    velocities[0] = vel0

    for i in range(1, n_steps):
        positions[i], velocities[i] = integrator(
            positions[i - 1], velocities[i - 1], dt, accel_func, **kwargs
        )

    return positions, velocities


def integrate_Nparticles(accel_func, pos0, vel0, n_steps, dt, **kwargs):
    """
    RK4 integration for N particles with self-gravity.

    At each sub-step of RK4, the positions of all neighbour particles are
    propagated consistently, matching the original implementation.

    Parameters
    ----------
    accel_func : callable
        With self-gravity: accel_func(x, y, z, x_stars, y_stars, z_stars, **kwargs)
        Without self-gravity: accel_func(x, y, z, **kwargs)
    pos0 : array, shape (N, 3)
        Initial positions [kpc].
    vel0 : array, shape (N, 3)
        Initial velocities [km/s].
    n_steps : int
        Number of time steps.
    dt : float
        Time step size.
    **kwargs
        Extra arguments passed to accel_func (e.g. masses).

    Returns
    -------
    positions : array, shape (N, n_steps, 3)
    velocities : array, shape (N, n_steps, 3)
    """
    N = pos0.shape[0]
    use_selfgravity = "masses" in kwargs

    positions = np.zeros((N, n_steps, 3))
    velocities = np.zeros((N, n_steps, 3))

    positions[:, 0, :] = pos0
    velocities[:, 0, :] = vel0

    for i in range(1, n_steps):
        pos_n = positions[:, i - 1, :]
        vel_n = velocities[:, i - 1, :]

        # k1 — current state
        acc1 = np.zeros((N, 3))
        for j in range(N):
            if use_selfgravity:
                ax, ay, az = accel_func(
                    pos_n[j, 0],
                    pos_n[j, 1],
                    pos_n[j, 2],
                    pos_n[:, 0],
                    pos_n[:, 1],
                    pos_n[:, 2],
                    **kwargs
                )
            else:
                ax, ay, az = accel_func(pos_n[j, 0], pos_n[j, 1], pos_n[j, 2], **kwargs)
            acc1[j] = [ax, ay, az]
        k1_pos = vel_n
        k1_vel = acc1

        # k2 — midpoint; neighbours also propagated to midpoint using velocities at i-1
        pos_2 = pos_n + (dt / 2) * k1_pos
        vel_2 = vel_n + (dt / 2) * k1_vel
        pos_n_mid = pos_n + (dt / 2) * vel_n   # neighbour positions at midpoint
        acc2 = np.zeros((N, 3))
        for j in range(N):
            if use_selfgravity:
                ax, ay, az = accel_func(
                    pos_2[j, 0], pos_2[j, 1], pos_2[j, 2],
                    pos_n_mid[:, 0], pos_n_mid[:, 1], pos_n_mid[:, 2],
                    **kwargs
                )
            else:
                ax, ay, az = accel_func(pos_2[j, 0], pos_2[j, 1], pos_2[j, 2], **kwargs)
            acc2[j] = [ax, ay, az]
        k2_pos = vel_2
        k2_vel = acc2

        # k3 — midpoint using k2; neighbours propagated to midpoint (same as k2)
        pos_3 = pos_n + (dt / 2) * k2_pos
        vel_3 = vel_n + (dt / 2) * k2_vel
        acc3 = np.zeros((N, 3))
        for j in range(N):
            if use_selfgravity:
                ax, ay, az = accel_func(
                    pos_3[j, 0], pos_3[j, 1], pos_3[j, 2],
                    pos_n_mid[:, 0], pos_n_mid[:, 1], pos_n_mid[:, 2],
                    **kwargs
                )
            else:
                ax, ay, az = accel_func(pos_3[j, 0], pos_3[j, 1], pos_3[j, 2], **kwargs)
            acc3[j] = [ax, ay, az]
        k3_pos = vel_3
        k3_vel = acc3

        # k4 — full step; neighbours propagated to full step using velocities at i-1
        pos_4 = pos_n + dt * k3_pos
        vel_4 = vel_n + dt * k3_vel
        pos_n_full = pos_n + dt * vel_n   # neighbour positions at full step
        acc4 = np.zeros((N, 3))
        for j in range(N):
            if use_selfgravity:
                ax, ay, az = accel_func(
                    pos_4[j, 0], pos_4[j, 1], pos_4[j, 2],
                    pos_n_full[:, 0], pos_n_full[:, 1], pos_n_full[:, 2],
                    **kwargs
                )
            else:
                ax, ay, az = accel_func(pos_4[j, 0], pos_4[j, 1], pos_4[j, 2], **kwargs)
            acc4[j] = [ax, ay, az]
        k4_pos = vel_4
        k4_vel = acc4

        positions[:, i, :] = pos_n + (dt / 6) * (
            k1_pos + 2 * k2_pos + 2 * k3_pos + k4_pos
        )
        velocities[:, i, :] = vel_n + (dt / 6) * (
            k1_vel + 2 * k2_vel + 2 * k3_vel + k4_vel
        )

    return positions, velocities
