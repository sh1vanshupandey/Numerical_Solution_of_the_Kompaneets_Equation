# Numerical Solution of the Kompaneets Equation: Thermal Comptonization Solver

**Course:** High Energy Particle Astrophysics (PH6710)  
**Author:** Shivanshu Pandey (Roll No: PH25MSCST11028)  
**Full Report:** [report/ph25mscst11028_hepa_report.pdf](report/ph25mscst11028_hepa_report.pdf)

---

## Project Overview

This repository contains the complete theoretical derivations, numerical simulation code, and publication-quality figures for solving the **Kompaneets Fokker-Planck equation** in high-energy astrophysics.

The project models the time-dependent spectral evolution of an initially monoenergetic photon injection ($E_0 = 1.0\text{ keV}$) undergoing repeated non-relativistic Compton scattering in:
1. **A homogeneous thermal electron plasma** ($n_e = 1.0\text{ cm}^{-3}$, $\sigma_{\gamma e} = 10^{-24}\text{ cm}^2$, $T_e = 10^7\text{ K}$).
2. **A multi-component plasma** containing both thermal electrons and a hypothetical cold particle species $X$ ($m_X c^2 = 1.0\text{ MeV}$, $n_X = 1000\text{ cm}^{-3}$, $T_X = 10^6\text{ K}$) evaluated at $\sigma_{\gamma X} = 10^{-30}\text{ cm}^2$ and $10^{-28}\text{ cm}^2$.

---

## Theoretical Framework

The kinetic evolution of the photon occupation number $n(x, y)$ as a function of dimensionless photon energy $x \equiv h\nu / (k_B T_e)$ is governed by the Kompaneets equation:

$$\frac{\partial n}{\partial y} = \frac{1}{x^2} \frac{\partial}{\partial x} \left[ x^4 \left( \frac{\partial n}{\partial x} + n \right) \right]$$

where the dimensionless Compton optical depth $y$ is:

$$y(t) = \int_0^t \left( \frac{k_B T_e}{m_e c^2} \right) n_e \sigma_{\gamma e} c \, dt' = A_e \, t$$

### Physical Terms:
* **Doppler Diffusion ($\partial n / \partial x$):** Thermal motion of electrons imparts random Doppler kicks, causing energy diffusion that broadens the initial monochromatic line.
* **Quantum Recoil ($+ n$):** Energy transferred from photons to electrons during collisions systematically cools the photons.
* **Net Drift:** Net fractional energy change per scattering is $\langle \Delta\nu / \nu \rangle \propto (4 k_B T_e - h\nu)$. Since $E_0 = 1.0\text{ keV} < 4 k_B T_e \approx 3.447\text{ keV}$, **Doppler heating dominates**, causing net Inverse Compton upscattering.
* **Thermal Equilibrium:** For saturated Comptonization ($y \gg 1$), the distribution relaxes to the **Wien spectrum** $n(x) \propto e^{-x}$ with mean photon energy $\langle E \rangle = 3 k_B T_e \approx 2.585\text{ keV}$.

---

## Numerical Method: Chang-Cooper Scheme

Standard explicit and naive finite-difference schemes often suffer from numerical instability, unphysical negative densities, and failure to conserve particle count.

This solver implements the **Chang and Cooper (1970)** scheme:
* **Unconditionally Positivity-Preserving:** Enforces $n(x, t) \ge 0$ everywhere without ad-hoc clipping.
* **Exact Particle Conservation:** Formulated in strict divergence form with zero-flux boundary conditions, preserving total photon count $\int x^2 n(x) dx$ to machine precision ($|\Delta \mathcal{N} / \mathcal{N}_0| < 10^{-14}$).
* **Implicit Time Stepping:** Backward Euler integration using tridiagonal banded solvers (`scipy.linalg.solve_banded`).

---

## Summary of Simulation Moments

| Scenario / Model | Epoch $t$ [yr] | Compton $y$ | Conservation $\mathcal{N}/\mathcal{N}_0$ | Mean Energy $\langle E_\gamma \rangle$ [keV] | Width $\sigma_E$ [keV] | Mean $\langle x \rangle$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Initial Line** | $0$ | $0.0000$ | $1.0000000000$ | $1.0000$ | $0.0345$ | $1.1605$ |
| **Pure Electrons** | $10^7$ | $0.0160$ | $1.0000000000$ | $1.0480$ | $0.1921$ | $1.2162$ |
| **Pure Electrons** | $10^8$ | $0.1595$ | $1.0000000000$ | $1.4569$ | $0.7604$ | $1.6907$ |
| **Pure Electrons** | $10^9$ | $1.5954$ | $1.0000000000$ | $2.5502$ | $1.4899$ | $2.9594$ |
| **With Species $X$ ($10^{-30}\text{ cm}^2$)** | $10^9$ | $1.5954$ | $1.0000000000$ | $2.5491$ | $1.4893$ | $2.9581$ |
| **With Species $X$ ($10^{-28}\text{ cm}^2$)** | $10^9$ | $1.5954$ | $1.0000000000$ | $2.4424$ | $1.4250$ | $2.8343$ |
| **Theoretical Wien Limit** | $\infty$ | $\infty$ | $1.0000000000$ | $2.5852$ | $1.4925$ | $3.0000$ |
| **Effective Wien (Model 2 Analytic)** | $\infty$ | $\infty$ | $1.0000000000$ | $2.4722$ | $1.4273$ | $2.8689$ |

---

## Figure Gallery

All figures are automatically generated and saved into the `fig/` directory:

| Figure 1: Spectral Evolution $dN/dE$ | Figure 2: Occupation Number $n(x)$ |
| :---: | :---: |
| ![Figure 1](fig/fig1_spectral_evolution.png) | ![Figure 2](fig/fig2_occupation_number.png) |
| **Figure 3: SED $x^3 n(x)$ and Wien Peak** | **Figure 4: Species $X$ Comparison & Distortion** |
| ![Figure 3](fig/fig3_sed_evolution.png) | ![Figure 4](fig/fig4_species_X_comparison.png) |
| **Figure 5: Dynamical Moments Evolution** | **Figure 6: Pointwise Convergence Verification** |
| ![Figure 5](fig/fig5_moments_evolution.png) | ![Figure 6](fig/fig6_convergence_test.png) |

---

## Repository Structure

```text
.
├── README.md                      # Complete project documentation
├── requirements.txt               # Python package dependencies
├── .gitignore                     # Git ignore rules
├── LICENSE                        # MIT License
├── run_simulation.py              # Self-contained solver & color plotting script
├── fig/                           # Output directory for 6 figures (PDF & 300 DPI PNG)
│   ├── fig1_spectral_evolution.png
│   ├── fig2_occupation_number.png
│   ├── fig3_sed_evolution.png
│   ├── fig4_species_X_comparison.png
│   ├── fig5_moments_evolution.png
│   └── fig6_convergence_test.png
├── tables/                        # Output directory for result tables
│   ├── simulation_results.csv
│   ├── table1_parameters.tex
│   ├── table2_spectral_moments.tex
│   └── table3_convergence.tex
├── latex/                         # Full LaTeX manuscript source files
│   ├── main.tex
│   └── references.bib
└── report/                        # Compiled PDF research report
    └── ph25mscst11028_hepa_report.pdf
```

---

## Quickstart & Reproduction

### 1. Installation
Clone the repository and install dependencies:
```bash
git clone https://github.com/YOUR_USERNAME/YOUR_REPOSITORY.git
cd YOUR_REPOSITORY
pip install -r requirements.txt
```

### 2. Run Simulation
Execute the solver:
```bash
python run_simulation.py
```
This runs the baseline electron model, both species $X$ models, and resolution convergence checks ($N_x = 150, 300, 600, 1200$). All 6 color figures will be regenerated inside `fig/`.

---

## References
1. **Chang, J. S., & Cooper, G.** (1970). *A practical difference scheme for Fokker-Planck equations.* Journal of Computational Physics, 6(1), 1-16.
2. **Kompaneets, A. S.** (1957). *The establishment of thermal equilibrium between quanta and electrons.* Soviet Physics JETP, 4(5), 730-737.
3. **Longair, M. S.** (2011). *High Energy Astrophysics.* Cambridge University Press, 3rd edition.
4. **Rybicki, G. B., & Lightman, A. P.** (1979). *Radiative Processes in Astrophysics.* John Wiley & Sons.
