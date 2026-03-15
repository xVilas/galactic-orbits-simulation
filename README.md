# galactic-orbits-simulation

Numerical integration of stellar orbits in a Milky Way-like gravitational potential. The dark matter halo is modelled with an NFW profile, and three integrators — Euler, RK2 and RK4 — are compared in terms of accuracy and energy conservation. Self-gravity between stars is included via a softened pairwise potential.

---

## Physics

### Gravitational potential: NFW profile

The galactic gravitational potential is dominated by the dark matter halo, modelled with the Navarro-Frenk-White (NFW) profile:

```
ρ(r) = ρ₀ / [(r/Rₛ)(1 + r/Rₛ)²]
```

The mass enclosed within radius r is:

```
M(r) = 4π ρ₀ Rₛ³ [ ln((Rₛ + r)/Rₛ) - r/(Rₛ + r) ]
```

The parameters are:

| Symbol | Value | Description |
|--------|-------|-------------|
| ρ₀ | 5.93 × 10⁶ M☉/kpc³ | Central density |
| Rₛ | 20 kpc | Scale radius |
| Rᵥ | 250 kpc | Virial radius |
| C | 12.5 | Concentration parameter (C = Rᵥ/Rₛ) |
| G | 4.302 × 10⁻⁶ kpc (km/s)²/M☉ | Gravitational constant |

All values were taken from the original project.

The gravitational acceleration on a star at position **r** is:

```
a(r) = -G M(r) / r³ · r⃗
```

where r = |**r**| is the galactocentric distance and **r** = (x, y, z) is the position vector.

### Self-gravity with softening

When stellar self-gravity is included, each star feels the combined acceleration from the halo and from all other stars:

```
aᵢ = a_halo(rᵢ) - G Σⱼ≠ᵢ mⱼ (rᵢ - rⱼ) / (|rᵢ - rⱼ|² + ε²)^(3/2)
```

where rᵢ = (xᵢ, yᵢ, zᵢ) are position vectors and |rᵢ - rⱼ| is the interparticle distance.

The softening length ε prevents the force from diverging at close separations, mimicking finite stellar sizes and stabilising the integration. The effect of ε on orbital stability is explored in the results.

---

## Numerical integrators

All three integrators solve the same second-order ODE by splitting it into two coupled first-order equations:

```
dr/dt = v
dv/dt = a(r)
```

### Euler (1st order)

The simplest explicit scheme. Advances position and velocity using only the current state:

```
r_{n+1} = r_n + dt · v_n
v_{n+1} = v_n + dt · a(r_n)
```

Global error scales as O(dt). Energy is not conserved — orbits systematically drift outward because the method always overshoots the true trajectory.

### RK2 — midpoint method (2nd order)

Evaluates the acceleration at the midpoint of the interval before updating:

```
k1 = v_n,              l1 = a(r_n)
k2 = v_n + dt/2 · l1,  l2 = a(r_n + dt/2 · k1)

r_{n+1} = r_n + dt · k2
v_{n+1} = v_n + dt · l2
```

Global error scales as O(dt²). Significantly more accurate than Euler at the same step size, with only one additional force evaluation per step.

### RK4 (4th order)

The standard workhorse for orbital integration. Uses four evaluations per step to achieve O(dt⁴) global error:

```
k1 = v_n                   l1 = a(r_n)
k2 = v_n + dt/2 · l1       l2 = a(r_n + dt/2 · k1)
k3 = v_n + dt/2 · l2       l3 = a(r_n + dt/2 · k2)
k4 = v_n + dt   · l3       l4 = a(r_n + dt   · k3)

r_{n+1} = r_n + dt/6 · (k1 + 2k2 + 2k3 + k4)
v_{n+1} = v_n + dt/6 · (l1 + 2l2 + 2l3 + l4)
```

The O(dt⁴) error means that halving the step size reduces the error by a factor of 16, making RK4 far more efficient than lower-order methods for a given accuracy target. All multi-star simulations use RK4.

---

## Results

### Integrator comparison

With dt = 0.002 Gyr and initial conditions r₀ = 8 kpc, v₀ = 127 km/s:

| Integrator | Radius drift over 2 Gyr |
|------------|------------------------|
| Euler      | 5.61 kpc               |
| RK2        | 0.056 kpc              |
| RK4        | 0.056 kpc              |

Euler produces a visibly spiralling orbit. RK2 and RK4 both remain quasi-circular throughout, with nearly identical drift at this step size — confirming that higher-order methods are essential for reliable orbital integration.

### Stellar disk without self-gravity

10, 100 and 1000 stars drawn from a disk initial condition file, evolved for 2 Gyr under the NFW potential only. Stars maintain their initial orbital plane and trace smooth elliptical paths. Wall time scales approximately linearly with N (O(N) per time step, since each star is independent).

| N stars | Wall time |
|---------|-----------|
| 10      | 0.5 s     |
| 100     | 4.8 s     |
| 1000    | 49.1 s    |

### Stellar disk with self-gravity

Self-gravity introduces star-star interactions that can destabilise orbits, especially at small separations. The softening length ε controls this:

- **Small ε (0.045 kpc):** close encounters are nearly unregularised. Stars are scattered out of the disk plane and orbits become irregular.
- **Large ε (0.115 kpc):** the softened force is so smooth that self-gravity is effectively suppressed. Orbits closely resemble the no-self-gravity case.
- **Intermediate ε (0.055–0.065 kpc):** a balance between physical fidelity and numerical stability. Stars remain near the disk plane with mild perturbations from neighbours.

The optimal softening length depends on the mean interparticle separation and is typically chosen as a fraction of it.

Wall times for the loop-based implementation (per softening value):

| N stars | Wall time per ε |
|---------|----------------|
| 10      | ~5 s           |
| 100     | ~355 s         |

### 1000 stars with self-gravity

The loop-based implementation becomes prohibitively slow at N = 1000 (~6 hours). The acceleration function was therefore vectorized using NumPy, eliminating the inner loop over particles and reducing the wall time to ~15 minutes. The physics and the RK4 scheme are unchanged. Three softening values were explored: ε = 0.55, 0.75 and 0.95 kpc.

---

## Repository structure

```
galactic-orbits-simulation/
├── modules/
│   ├── physics.py       ← NFW mass profile, acceleration, self-gravity
│   ├── integrators.py   ← Euler, RK2, RK4; single-particle and N-particle drivers
│   ├── animation.py     ← FuncAnimation wrapper with subsampling support
│   └── __init__.py
├── data/
│   ├── disk10.txt
│   ├── disk100.txt
│   └── disk1000.txt
├── results/
│   ├── plots/           ← orbit plots generated by main.py
│   ├── animations/      ← GIFs generated by the notebook
│   └── timing.png       ← wall time scaling with N
├── config.py            ← all physical and numerical parameters
├── main.py              ← runs all simulations and saves plots
├── galactic_orbits.ipynb
└── README.md
```

---

## Acknowledgements

This project grew out of the Numerical Simulation Techniques course of the MSc in Astrophysics at the Universidad de La Laguna. The original problem setup, initial conditions and halo parameters were provided by Dr. Chris Brook, whose course material and guidance made this work possible.
