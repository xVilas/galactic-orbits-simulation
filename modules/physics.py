import numpy as np


# NFW dark matter halo parameters
RHO_0 = 5932371  # central density [M_sun / kpc^3]
R_S = 20  # scale radius [kpc]
G = 4.302e-6  # gravitational constant [kpc (km/s)^2 / M_sun]


def M_enclosed(r, rho_0=RHO_0, R_s=R_S):
    """
    Mass enclosed within radius r for an NFW dark matter halo profile.

    Parameters
    ----------
    r : float or array
        Galactocentric radius [kpc].
    rho_0 : float
        Central density of the halo [M_sun / kpc^3].
    R_s : float
        Scale radius of the halo [kpc].

    Returns
    -------
    float or array
        Enclosed mass [M_sun].
    """
    return 4 * np.pi * rho_0 * R_s**3 * (np.log((R_s + r) / R_s) - r / (R_s + r))


def acceleration(x, y, z, rho_0=RHO_0, R_s=R_S, G=G):
    """
    Gravitational acceleration due to the NFW dark matter halo only.

    Parameters
    ----------
    x, y, z : float
        Position of the particle [kpc].
    rho_0 : float
        Central density of the halo [M_sun / kpc^3].
    R_s : float
        Scale radius of the halo [kpc].
    G : float
        Gravitational constant [kpc (km/s)^2 / M_sun].

    Returns
    -------
    tuple of float
        Acceleration components (ax, ay, az) [(km/s)^2 / kpc].
    """
    r = np.sqrt(x**2 + y**2 + z**2)
    M = M_enclosed(r, rho_0, R_s)
    factor = -G * M / r**3
    return factor * x, factor * y, factor * z


def acceleration_with_selfgravity(
    x, y, z, x_stars, y_stars, z_stars, masses, softening, rho_0=RHO_0, R_s=R_S, G=G
):
    """
    Gravitational acceleration including both the NFW halo and self-gravity
    from the other stellar particles (softened).

    Parameters
    ----------
    x, y, z : float
        Position of the particle being evaluated [kpc].
    x_stars, y_stars, z_stars : array
        Positions of all particles at the current time step [kpc].
    masses : array
        Masses of all particles [M_sun].
    softening : float
        Softening length to avoid singularities at close range [kpc].
    rho_0 : float
        Central density of the halo [M_sun / kpc^3].
    R_s : float
        Scale radius of the halo [kpc].
    G : float
        Gravitational constant [kpc (km/s)^2 / M_sun].

    Returns
    -------
    tuple of float
        Acceleration components (ax, ay, az) [(km/s)^2 / kpc].
    """
    # Halo contribution
    r_center = np.sqrt(x**2 + y**2 + z**2)
    M_halo = M_enclosed(r_center, rho_0, R_s)
    ax_halo = -G * M_halo * x / r_center**3
    ay_halo = -G * M_halo * y / r_center**3
    az_halo = -G * M_halo * z / r_center**3

    # Self-gravity contribution (skip self-interaction)
    ax_stars = 0
    ay_stars = 0
    az_stars = 0
    for j in range(len(x_stars)):
        if (x, y, z) != (x_stars[j], y_stars[j], z_stars[j]):  # Avoid self-interaction
            r_star = np.sqrt(
                (x - x_stars[j]) ** 2
                + (y - y_stars[j]) ** 2
                + (z - z_stars[j]) ** 2
                + softening**2
            )
            ax_stars += -G * masses[j] * (x - x_stars[j]) / r_star**3
            ay_stars += -G * masses[j] * (y - y_stars[j]) / r_star**3
            az_stars += -G * masses[j] * (z - z_stars[j]) / r_star**3

    ax = ax_halo + ax_stars
    ay = ay_halo + ay_stars
    az = az_halo + az_stars

    return ax, ay, az


def acceleration_with_stars(x, y, z, x_star, y_star, z_star, e):
    r_center = np.sqrt(x**2 + y**2 + z**2)
    M_halo = M(rho_0, R_s, r_center)
    ax_halo = -G * M_halo * x / r_center**3
    ay_halo = -G * M_halo * y / r_center**3
    az_halo = -G * M_halo * z / r_center**3  # Acceleration due to the dark matter halo

    # Acceleration due to the attraction between the stars
    ax_stars = 0
    ay_stars = 0
    az_stars = 0
    for j in range(len(x_star)):
        if (x, y, z) != (x_star[j], y_star[j], z_star[j]):  # Avoid self-interaction
            r_star = np.sqrt(
                (x - x_star[j]) ** 2
                + (y - y_star[j]) ** 2
                + (z - z_star[j]) ** 2
                + e**2
            )
            ax_stars += -G * m_star[j] * (x - x_star[j]) / r_star**3
            ay_stars += -G * m_star[j] * (y - y_star[j]) / r_star**3
            az_stars += -G * m_star[j] * (z - z_star[j]) / r_star**3

    # Adding up both of the accelerations
    ax = ax_halo + ax_stars
    ay = ay_halo + ay_stars
    az = az_halo + az_stars

    return ax, ay, az
