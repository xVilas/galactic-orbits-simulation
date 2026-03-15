import numpy as np

# ── Gravitational constant ─────────────────────────────────────────────────────
G = 4.302e-6  # [kpc (km/s)^2 / M_sun]

# ── NFW dark matter halo parameters ───────────────────────────────────────────
RHO_0 = 5932371  # central density [M_sun / kpc^3]
R_S = 20  # scale radius [kpc]
R_V = 250  # virial radius [kpc]
C = 12.5  # concentration parameter

# ── Time integration ──────────────────────────────────────────────────────────
T_INIT = 0  # start time [Gyr]
T_FINAL = 2  # end time [Gyr]
N_STEPS = 1000  # number of time steps
DT = (T_FINAL - T_INIT) / N_STEPS

# ── Sun initial conditions ────────────────────────────────────────────────────
SUN_POS0 = np.array([8.0, 0.0, 0.0])  # [kpc]
SUN_VEL0 = np.array([0.0, 127.0, 0.0])  # [km/s]

# ── Stellar disk data files ───────────────────────────────────────────────────
DATA_DIR = "data"
DISK_FILES = {
    10: f"{DATA_DIR}/disk10.txt",
    100: f"{DATA_DIR}/disk100.txt",
    1000: f"{DATA_DIR}/disk1000.txt",
}

# ── Softening lengths ─────────────────────────────────────────────────────────
SOFTENING_VALUES = [0.045, 0.055, 0.065, 0.115]

# ── Output directories ────────────────────────────────────────────────────────
PLOTS_DIR = "results/plots"
ANIMATIONS_DIR = "results/animations"
