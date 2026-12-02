#!/usr/bin/env python3
"""
HEPA Project: Numerical Solution of the Kompaneets Equation
Colorized Plotting and Simulation Engine

Produces 6 publication-quality figures in FULL VIBRANT COLOR
and saves them directly to the './fig' directory:
  - Figure 1: Spectral Evolution of Photon Number Density dN/dE
  - Figure 2: Photon Occupation Number n(x) (Log-Log & Semi-Log)
  - Figure 3: Spectral Energy Distribution (SED) x^3 n(x) & Wien Peak Emergence
  - Figure 4: Impact of Additional Particle Species X on Saturated Spectrum
  - Figure 5: Dynamical Moments Evolution: Mean Energy and RMS Spectral Width
  - Figure 6: Numerical Grid Convergence & Pointwise Relative Error
"""

import numpy as np
import scipy.linalg
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import os

# ==============================================================================
# 1. PHYSICAL CONSTANTS & ASTROPHYSICAL PARAMETERS
# ==============================================================================
kB = 1.380649e-16            # Boltzmann constant [erg / K]
keV_to_erg = 1.602176634e-9  # Energy conversion factor [erg / keV]
c = 2.99792458e10            # Speed of light [cm / s]
yr_to_s = 365.25 * 86400.0   # Astronomical Julian year in seconds [s / yr]
mec2_keV = 510.99895         # Electron rest mass energy [keV]

# Ambient electron plasma parameters
ne = 1.0                     # Electron number density [cm^-3]
sigma_e = 1.0e-24            # Thomson / Compton cross-section [cm^2]
Te = 1.0e7                   # Electron temperature [K]
kTe_keV = (kB * Te) / keV_to_erg # Thermal energy scale ~ 0.861733 keV

# Initial photon injection parameters
E0_keV = 1.0                 # Injected photon energy [1.0 keV]
x0 = E0_keV / kTe_keV        # Dimensionless injected energy x_0 ~ 1.16045

# Timescales and rate factors
Ae_s = (kTe_keV / mec2_keV) * ne * sigma_e * c   # Electron rate prefactor [s^-1]
Ae_yr = Ae_s * yr_to_s                           # Electron rate prefactor [yr^-1]
t_sc_s = 1.0 / (ne * sigma_e * c)               # Mean scattering time [s]
t_sc_yr = t_sc_s / yr_to_s                      # Mean scattering time [yr] (~ 1.057 Myr)
t_comp_yr = (mec2_keV / (4.0 * kTe_keV)) * t_sc_yr # Comptonization timescale (~ 156.7 Myr)

# Particle Species X parameters
mX_keV = 1000.0              # Rest mass energy m_X c^2 = 1.0 MeV = 1000 keV
nX = 1000.0                  # Number density [cm^-3]
TX = 1.0e6                   # Temperature T_X = 10^6 K
kTX_keV = (kB * TX) / keV_to_erg # Thermal energy scale ~ 0.0861733 keV


# ==============================================================================
# 2. CONSERVATIVE CHANG-COOPER DISCRETIZATION SOLVER
# ==============================================================================
def get_flux_coeffs(x_grid, dx, B_coeff, C_coeff):
    """
    Computes cell-interface weighting coefficients for the Chang-Cooper scheme:
      F_{j+1/2} = x_{j+1/2}^4 * [ alpha_j * n_{j+1} - beta_j * n_j ]
    guaranteeing unconditional positivity and exact photon conservation.
    """
    x_mid = 0.5 * (x_grid[:-1] + x_grid[1:])
    w = dx * (B_coeff / C_coeff)
    exp_w = np.exp(np.clip(w, -100, 100))
    
    small_w = np.abs(w) < 1e-5
    alpha = np.zeros_like(w)
    beta = np.zeros_like(w)
    
    # Series expansion for small w to ensure numerical precision
    alpha[small_w] = (C_coeff / dx[small_w]) + 0.5 * B_coeff
    beta[small_w] = (C_coeff / dx[small_w]) - 0.5 * B_coeff
    
    not_small = ~small_w
    alpha[not_small] = B_coeff * exp_w[not_small] / (exp_w[not_small] - 1.0)
    beta[not_small] = B_coeff / (exp_w[not_small] - 1.0)
    
    flux_fac = x_mid**4
    alpha_F = flux_fac * alpha
    beta_F = flux_fac * beta
    return alpha_F, beta_F


def solve_evolution(Nx=600, x_min=0.01, x_max=30.0, sigma_X=0.0, 
                    t_eval=[1e7, 1e8, 1e9], record_trajectory=True):
    """
    Solves the Kompaneets equation using fully implicit backward-Euler time stepping.
    Returns spectral snapshots at t_eval and fine time-trajectories of moments.
    """
    x = np.linspace(x_min, x_max, Nx)
    dx = np.diff(x)
    
    # Cell integration volumes V_j = x_j^2 * dx_bar_j
    dx_bar = np.zeros(Nx)
    dx_bar[0] = 0.5 * dx[0]
    dx_bar[-1] = 0.5 * dx[-1]
    dx_bar[1:-1] = 0.5 * (dx[:-1] + dx[1:])
    V = x**2 * dx_bar
    
    # Effective drift and diffusion coefficients in yr^-1
    if sigma_X > 0:
        AX_yr = (kTX_keV / mX_keV) * nX * sigma_X * c * yr_to_s
        recoil_X_yr = (kTe_keV / mX_keV) * nX * sigma_X * c * yr_to_s
        C_coeff = Ae_yr + AX_yr
        B_coeff = Ae_yr + recoil_X_yr
    else:
        C_coeff = Ae_yr
        B_coeff = Ae_yr
        
    alpha_F, beta_F = get_flux_coeffs(x, dx, B_coeff, C_coeff)
    
    # Initial state: narrow Gaussian injection centered at x0
    sigma_init = 0.04
    n0 = np.exp(-0.5 * ((x - x0) / sigma_init)**2)
    total_N0 = np.sum(V * n0)
    n = n0 / total_N0  # Normalized so \int x^2 n dx = 1.0
    
    snapshots = {}
    trajectory = []
    
    current_time = 0.0
    t_targets = sorted(list(t_eval))
    target_idx = 0
    max_target = t_targets[-1]
    
    # Initial moments at t = 0
    N_tot0 = np.sum(V * n)
    mean_x0 = np.sum(x * V * n) / N_tot0
    var_x0 = np.sum((x - mean_x0)**2 * V * n) / N_tot0
    sigma_x0 = np.sqrt(max(var_x0, 0.0))
    snapshots[0.0] = {
        'x': x.copy(),
        'E_keV': x * kTe_keV,
        'n': n.copy(),
        'N_x': x**2 * n,
        'N_E': (x**2 * n) / kTe_keV,
        'SED': x**3 * n,
        'N_tot': N_tot0,
        'mean_x': mean_x0,
        'mean_E_keV': mean_x0 * kTe_keV,
        'sigma_E_keV': sigma_x0 * kTe_keV
    }
    trajectory.append((0.0, N_tot0, mean_x0 * kTe_keV, sigma_x0 * kTe_keV))
    
    dt = 100.0  # Initial time step in years
    while current_time < max_target:
        next_target = t_targets[target_idx]
        if current_time + dt > next_target:
            dt = next_target - current_time
            
        # Assemble tridiagonal M-matrix: M * n^{m+1} = n^m
        diag = np.ones(Nx)
        lower = np.zeros(Nx - 1)
        upper = np.zeros(Nx - 1)
        
        diag[0] += (dt / V[0]) * beta_F[0]
        diag[1:-1] += (dt / V[1:-1]) * (beta_F[1:] + alpha_F[:-1])
        diag[-1] += (dt / V[-1]) * alpha_F[-1]
        
        lower[:] = -(dt / V[1:]) * beta_F
        upper[:] = -(dt / V[:-1]) * alpha_F
        
        ab = np.zeros((3, Nx))
        ab[0, 1:] = upper
        ab[1, :] = diag
        ab[2, :-1] = lower
        
        n = scipy.linalg.solve_banded((1, 1), ab, n)
        current_time += dt
        
        # Track dynamical moments
        if record_trajectory:
            N_tot = np.sum(V * n)
            mean_x = np.sum(x * V * n) / N_tot
            var_x = np.sum((x - mean_x)**2 * V * n) / N_tot
            sig_x = np.sqrt(max(var_x, 0.0))
            trajectory.append((current_time, N_tot, mean_x * kTe_keV, sig_x * kTe_keV))
            
        if np.isclose(current_time, next_target, atol=1e-5 * next_target):
            N_tot = np.sum(V * n)
            mean_x = np.sum(x * V * n) / N_tot
            var_x = np.sum((x - mean_x)**2 * V * n) / N_tot
            sig_x = np.sqrt(max(var_x, 0.0))
            snapshots[next_target] = {
                'x': x.copy(),
                'E_keV': x * kTe_keV,
                'n': n.copy(),
                'N_x': x**2 * n,
                'N_E': (x**2 * n) / kTe_keV,
                'SED': x**3 * n,
                'N_tot': N_tot,
                'mean_x': mean_x,
                'mean_E_keV': mean_x * kTe_keV,
                'sigma_E_keV': sig_x * kTe_keV
            }
            target_idx += 1
            if target_idx >= len(t_targets):
                break
                
        # Adaptive geometric time step expansion
        dt = min(dt * 1.35, 2.0e6)
        
    return snapshots, trajectory


# ==============================================================================
# 3. COLOR PALETTE DEFINITION & FIGURE GENERATION
# ==============================================================================
def main():
    # Vibrant, high-contrast scientific color palette
    c_init = '#7f8c8d'     # Slate Gray for injected initial line
    c_1e7  = '#00a896'     # Vibrant Teal / Cyan for t = 10^7 yr
    c_1e8  = '#f39c12'     # Warm Amber / Orange for t = 10^8 yr
    c_1e9  = '#e74c3c'     # Crimson Red for t = 10^9 yr
    c_wien = '#8e44ad'     # Royal Purple for Theoretical Wien limit
    c_X30  = '#27ae60'     # Emerald Green for Species X (10^-30 cm^2)
    c_X28  = '#d35400'     # Burnt Orange for Species X (10^-28 cm^2)
    c_weff = '#2980b9'     # Cobalt Blue for Effective Wien equilibrium

    # Global plot style configuration
    plt.rcParams.update({
        'font.family': 'sans-serif',
        'font.size': 11,
        'axes.labelsize': 12,
        'axes.titlesize': 12,
        'xtick.labelsize': 10,
        'ytick.labelsize': 10,
        'legend.fontsize': 10,
        'lines.linewidth': 2.0,
        'grid.linewidth': 0.6,
        'grid.alpha': 0.45,
        'grid.color': '#b0bec5',
        'figure.autolayout': True
    })

    # Output directory set to "fig"
    output_dir = "fig"
    os.makedirs(output_dir, exist_ok=True)
    print(f"Executing Kompaneets simulation engine... Saving figures to '{output_dir}/'")

    # Run simulations
    snaps_e, traj_e = solve_evolution(Nx=600, x_min=0.01, x_max=30.0, sigma_X=0.0)
    snaps_X30, traj_X30 = solve_evolution(Nx=600, x_min=0.01, x_max=30.0, sigma_X=1.0e-30)
    snaps_X28, traj_X28 = solve_evolution(Nx=600, x_min=0.01, x_max=30.0, sigma_X=1.0e-28)

    resolutions = [150, 300, 600, 1200]
    conv_data = {}
    for N in resolutions:
        sn, _ = solve_evolution(Nx=N, x_min=0.01, x_max=30.0, sigma_X=0.0, record_trajectory=False)
        conv_data[N] = sn

    E_arr = snaps_e[1e9]['E_keV']
    x_arr = snaps_e[1e9]['x']

    # --------------------------------------------------------------------------
    # FIGURE 1: Spectral Evolution dN/dE
    # --------------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(7.5, 5.2), dpi=300)
    ax.plot(snaps_e[0.0]['E_keV'], snaps_e[0.0]['N_E'], 
            color=c_init, linestyle=':', linewidth=2.2, label=r'$t = 0$ (Injected 1.0 keV Line)')
    ax.plot(snaps_e[1e7]['E_keV'], snaps_e[1e7]['N_E'], 
            color=c_1e7, linestyle='--', label=r'$t = 10^7\ \mathrm{yr}\ (y = 0.0160)$')
    ax.plot(snaps_e[1e8]['E_keV'], snaps_e[1e8]['N_E'], 
            color=c_1e8, linestyle='-.', label=r'$t = 10^8\ \mathrm{yr}\ (y = 0.1595)$')
    ax.plot(snaps_e[1e9]['E_keV'], snaps_e[1e9]['N_E'], 
            color=c_1e9, linestyle='-', label=r'$t = 10^9\ \mathrm{yr}\ (y = 1.5954)$')
    
    # Asymptotic Wien distribution normalized to total N = 1.0
    wien_N_E = 0.5 * (x_arr**2) * np.exp(-x_arr) / kTe_keV
    ax.plot(E_arr, wien_N_E, color=c_wien, linestyle='--', linewidth=1.8, 
            label=r'Asymptotic Wien ($n \propto e^{-x}$)')

    ax.set_xlim(0.0, 8.0)
    ax.set_ylim(0.0, 1.6)
    ax.set_xlabel(r'Photon Energy $E_\gamma\ [\mathrm{keV}]$')
    ax.set_ylabel(r'Photon Number Spectrum $dN/dE\ [\mathrm{keV}^{-1}]$')
    ax.set_title('Spectral Evolution of Photon Number Density under Comptonization')
    ax.legend(frameon=True, facecolor='#ffffff', edgecolor='#dcdde1', loc='upper right')
    ax.grid(True, linestyle='--')
    fig.savefig(os.path.join(output_dir, "fig1_spectral_evolution.pdf"))
    fig.savefig(os.path.join(output_dir, "fig1_spectral_evolution.png"))
    plt.close(fig)
    print("  ✓ Figure 1 saved to fig/fig1_spectral_evolution.[pdf/png]")

    # --------------------------------------------------------------------------
    # FIGURE 2: Occupation Number n(x) (Log-Log and Semi-Log)
    # --------------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.8), dpi=300)
    
    # Subplot (a): Log-Log Representation
    curve_meta = [
        (0.0, ':', c_init, r'$t = 0$'),
        (1e7, '--', c_1e7, r'$t = 10^7\ \mathrm{yr}$'),
        (1e8, '-.', c_1e8, r'$t = 10^8\ \mathrm{yr}$'),
        (1e9, '-', c_1e9, r'$t = 10^9\ \mathrm{yr}$')
    ]
    for t_val, ls, col, lbl in curve_meta:
        ax1.loglog(snaps_e[t_val]['x'], np.maximum(snaps_e[t_val]['n'], 1e-12),
                   color=col, linestyle=ls, label=lbl)
    ax1.set_xlim(0.05, 20.0)
    ax1.set_ylim(1e-6, 10.0)
    ax1.set_xlabel(r'Dimensionless Energy $x = h\nu / k_B T_e$')
    ax1.set_ylabel(r'Occupation Number $n(x)$')
    ax1.set_title('(a) Log-Log Representation')
    ax1.grid(True, which='both', linestyle='--')
    ax1.legend(frameon=True, facecolor='#ffffff', edgecolor='#dcdde1')

    # Subplot (b): Semi-Log showing exponential Wien tail e^-x
    for t_val, ls, col, lbl in [(1e7, '--', c_1e7, r'$t = 10^7\ \mathrm{yr}$'),
                                (1e8, '-.', c_1e8, r'$t = 10^8\ \mathrm{yr}$'),
                                (1e9, '-', c_1e9, r'$t = 10^9\ \mathrm{yr}$')]:
        ax2.semilogy(snaps_e[t_val]['x'], np.maximum(snaps_e[t_val]['n'], 1e-12),
                     color=col, linestyle=ls, label=lbl)
    wien_n = 0.5 * np.exp(-x_arr)
    ax2.semilogy(x_arr, wien_n, color=c_wien, linestyle='--', linewidth=1.8, 
                 label=r'Wien Tail $\propto e^{-x}$')
    ax2.set_xlim(0.1, 10.0)
    ax2.set_ylim(1e-4, 2.0)
    ax2.set_xlabel(r'Dimensionless Energy $x = h\nu / k_B T_e$')
    ax2.set_ylabel(r'Occupation Number $n(x)$')
    ax2.set_title('(b) Semi-Log Showing Wien Tail ($e^{-x}$)')
    ax2.grid(True, which='both', linestyle='--')
    ax2.legend(frameon=True, facecolor='#ffffff', edgecolor='#dcdde1')
    fig.savefig(os.path.join(output_dir, "fig2_occupation_number.pdf"))
    fig.savefig(os.path.join(output_dir, "fig2_occupation_number.png"))
    plt.close(fig)
    print("  ✓ Figure 2 saved to fig/fig2_occupation_number.[pdf/png]")

    # --------------------------------------------------------------------------
    # FIGURE 3: Spectral Energy Distribution (SED) x^3 n(x)
    # --------------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(7.5, 5.2), dpi=300)
    ax.plot(snaps_e[0.0]['E_keV'], snaps_e[0.0]['SED'], 
            color=c_init, linestyle=':', linewidth=2.0, label=r'$t = 0$')
    ax.plot(snaps_e[1e7]['E_keV'], snaps_e[1e7]['SED'], 
            color=c_1e7, linestyle='--', label=r'$t = 10^7\ \mathrm{yr}$')
    ax.plot(snaps_e[1e8]['E_keV'], snaps_e[1e8]['SED'], 
            color=c_1e8, linestyle='-.', label=r'$t = 10^8\ \mathrm{yr}$')
    ax.plot(snaps_e[1e9]['E_keV'], snaps_e[1e9]['SED'], 
            color=c_1e9, linestyle='-', label=r'$t = 10^9\ \mathrm{yr}$')
    
    # Wien SED ~ x^3 e^-x with characteristic peak at x = 3 (E = 3 k_B Te ~ 2.585 keV)
    wien_sed = 0.5 * (x_arr**3) * np.exp(-x_arr)
    ax.plot(E_arr, wien_sed, color=c_wien, linestyle='--', linewidth=1.8, 
            label=r'Asymptotic Wien SED ($\propto x^3 e^{-x}$)')
    ax.axvline(3.0 * kTe_keV, color=c_wien, linestyle=':', linewidth=1.8, 
               label=r'Wien Peak $E = 3 k_B T_e \approx 2.59\ \mathrm{keV}$')

    ax.set_xlim(0.0, 10.0)
    ax.set_ylim(0.0, 1.2)
    ax.set_xlabel(r'Photon Energy $E_\gamma\ [\mathrm{keV}]$')
    ax.set_ylabel(r'Spectral Energy Distribution $x^3 n(x) \propto E I_E$')
    ax.set_title('Spectral Energy Distribution (SED) and Wien Peak Emergence')
    ax.legend(frameon=True, facecolor='#ffffff', edgecolor='#dcdde1', loc='upper right')
    ax.grid(True, linestyle='--')
    fig.savefig(os.path.join(output_dir, "fig3_sed_evolution.pdf"))
    fig.savefig(os.path.join(output_dir, "fig3_sed_evolution.png"))
    plt.close(fig)
    print("  ✓ Figure 3 saved to fig/fig3_sed_evolution.[pdf/png]")

    # --------------------------------------------------------------------------
    # FIGURE 4: Species X Comparison at t = 10^9 yr
    # --------------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 5.0), dpi=300)
    
    # Subplot (a): Absolute Spectra at t = 10^9 yr
    ax1.plot(snaps_e[1e9]['E_keV'], snaps_e[1e9]['N_E'], 
             color=c_1e9, linestyle='-', label='Electrons Only')
    ax1.plot(snaps_X30[1e9]['E_keV'], snaps_X30[1e9]['N_E'], 
             color=c_X30, linestyle='--', label=r'With $X\ (\sigma_X = 10^{-30}\ \mathrm{cm}^2)$')
    ax1.plot(snaps_X28[1e9]['E_keV'], snaps_X28[1e9]['N_E'], 
             color=c_X28, linestyle='-.', label=r'With $X\ (\sigma_X = 10^{-28}\ \mathrm{cm}^2)$')
    ax1.set_xlim(0.0, 8.0)
    ax1.set_ylim(0.0, 0.4)
    ax1.set_xlabel(r'Photon Energy $E_\gamma\ [\mathrm{keV}]$')
    ax1.set_ylabel(r'Photon Number Spectrum $dN/dE\ [\mathrm{keV}^{-1}]$')
    ax1.set_title(r'(a) Saturated Spectrum at $t = 10^9\ \mathrm{yr}$')
    ax1.legend(frameon=True, facecolor='#ffffff', edgecolor='#dcdde1')
    ax1.grid(True, linestyle='--')

    # Subplot (b): Differential Spectral Distortion relative to pure electrons
    delta_30 = snaps_X30[1e9]['N_E'] - snaps_e[1e9]['N_E']
    delta_28 = snaps_X28[1e9]['N_E'] - snaps_e[1e9]['N_E']
    ax2.plot(snaps_e[1e9]['E_keV'], delta_30 * 100.0, 
             color=c_X30, linestyle='--', label=r'$\Delta (dN/dE) \times 10^2\ (\sigma_X = 10^{-30}\ \mathrm{cm}^2)$')
    ax2.plot(snaps_e[1e9]['E_keV'], delta_28, 
             color=c_X28, linestyle='-', label=r'$\Delta (dN/dE)\ (\sigma_X = 10^{-28}\ \mathrm{cm}^2)$')
    ax2.axhline(0.0, color='#95a5a6', linestyle=':', linewidth=1.2)
    ax2.set_xlim(0.0, 8.0)
    ax2.set_xlabel(r'Photon Energy $E_\gamma\ [\mathrm{keV}]$')
    ax2.set_ylabel(r'Spectral Distortion $\Delta (dN/dE)\ [\mathrm{keV}^{-1}]$')
    ax2.set_title(r'(b) Differential Distortion from Species $X$')
    ax2.legend(frameon=True, facecolor='#ffffff', edgecolor='#dcdde1')
    ax2.grid(True, linestyle='--')
    fig.savefig(os.path.join(output_dir, "fig4_species_X_comparison.pdf"))
    fig.savefig(os.path.join(output_dir, "fig4_species_X_comparison.png"))
    plt.close(fig)
    print("  ✓ Figure 4 saved to fig/fig4_species_X_comparison.[pdf/png]")

    # --------------------------------------------------------------------------
    # FIGURE 5: Dynamical Moments Evolution: Mean Energy and Line Width
    # --------------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.8), dpi=300)
    
    t_e, _, E_e, sig_e = zip(*traj_e)
    t_X30, _, E_X30, sig_X30 = zip(*traj_X30)
    t_X28, _, E_X28, sig_X28 = zip(*traj_X28)
    
    t_plot = np.array(t_e[1:])
    E_e_plot = np.array(E_e[1:])
    E_X30_plot = np.array(E_X30[1:])
    E_X28_plot = np.array(E_X28[1:])
    
    sig_e_plot = np.array(sig_e[1:])
    sig_X30_plot = np.array(sig_X30[1:])
    sig_X28_plot = np.array(sig_X28[1:])
    
    # Subplot (a): Mean Photon Energy Evolution
    ax1.semilogx(t_plot, E_e_plot, color=c_1e9, linestyle='-', label='Electrons Only')
    ax1.semilogx(t_plot, E_X30_plot, color=c_X30, linestyle='--', label=r'With $X\ (10^{-30}\ \mathrm{cm}^2)$')
    ax1.semilogx(t_plot, E_X28_plot, color=c_X28, linestyle='-.', label=r'With $X\ (10^{-28}\ \mathrm{cm}^2)$')
    ax1.axhline(3.0 * kTe_keV, color=c_wien, linestyle=':', linewidth=1.8, 
                label=r'Pure Wien $3 k_B T_e \approx 2.585\ \mathrm{keV}$')
    
    # Analytical effective Wien equilibrium for Model 2
    T_eff_X28 = Te * (1.0 + 0.00511) / (1.0 + 0.0511)
    k_Teff_keV = (kB * T_eff_X28) / keV_to_erg
    ax1.axhline(3.0 * k_Teff_keV, color=c_weff, linestyle='--', linewidth=1.6, 
                label=r'Effective Wien $3 k_B T_{\mathrm{eff}} \approx 2.472\ \mathrm{keV}$')
    
    ax1.set_xlim(1e5, 1e9)
    ax1.set_ylim(0.9, 2.7)
    ax1.set_xlabel(r'Evolution Time $t\ [\mathrm{yr}]$')
    ax1.set_ylabel(r'Mean Photon Energy $\langle E_\gamma \rangle\ [\mathrm{keV}]$')
    ax1.set_title(r'(a) Mean Photon Energy $\langle E_\gamma \rangle(t)$')
    ax1.legend(frameon=True, facecolor='#ffffff', edgecolor='#dcdde1', fontsize=8.5)
    ax1.grid(True, which='both', linestyle='--')

    # Subplot (b): Spectral Width (Line Broadening) Evolution
    ax2.semilogx(t_plot, sig_e_plot, color=c_1e9, linestyle='-', label='Electrons Only')
    ax2.semilogx(t_plot, sig_X30_plot, color=c_X30, linestyle='--', label=r'With $X\ (10^{-30}\ \mathrm{cm}^2)$')
    ax2.semilogx(t_plot, sig_X28_plot, color=c_X28, linestyle='-.', label=r'With $X\ (10^{-28}\ \mathrm{cm}^2)$')
    ax2.axhline(np.sqrt(3.0) * kTe_keV, color=c_wien, linestyle=':', linewidth=1.8, 
                label=r'Wien Width $\sqrt{3} k_B T_e \approx 1.493\ \mathrm{keV}$')
    
    ax2.set_xlim(1e5, 1e9)
    ax2.set_ylim(0.0, 1.6)
    ax2.set_xlabel(r'Evolution Time $t\ [\mathrm{yr}]$')
    ax2.set_ylabel(r'Root-Mean-Square Width $\sigma_E\ [\mathrm{keV}]$')
    ax2.set_title(r'(b) Spectral Width $\sigma_E(t)$ (Broadening)')
    ax2.legend(frameon=True, facecolor='#ffffff', edgecolor='#dcdde1', fontsize=8.5)
    ax2.grid(True, which='both', linestyle='--')
    fig.savefig(os.path.join(output_dir, "fig5_moments_evolution.pdf"))
    fig.savefig(os.path.join(output_dir, "fig5_moments_evolution.png"))
    plt.close(fig)
    print("  ✓ Figure 5 saved to fig/fig5_moments_evolution.[pdf/png]")

    # --------------------------------------------------------------------------
    # FIGURE 6: Grid Convergence & Numerical Precision
    # --------------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.8), dpi=300)
    
    colors_conv = {150: '#9b59b6', 300: '#3498db', 600: '#e67e22', 1200: '#2ecc71'}
    styles_conv = {150: ':', 300: '--', 600: '-.', 1200: '-'}
    
    for N in resolutions:
        ax1.plot(conv_data[N][1e8]['E_keV'], conv_data[N][1e8]['N_E'],
                 color=colors_conv[N], linestyle=styles_conv[N], label=f'$N_x = {N}$')
    ax1.set_xlim(0.0, 6.0)
    ax1.set_ylim(0.0, 0.9)
    ax1.set_xlabel(r'Photon Energy $E_\gamma\ [\mathrm{keV}]$')
    ax1.set_ylabel(r'Photon Number Spectrum $dN/dE\ [\mathrm{keV}^{-1}]$')
    ax1.set_title(r'(a) Spectral Convergence at $t = 10^8\ \mathrm{yr}$')
    ax1.legend(frameon=True, facecolor='#ffffff', edgecolor='#dcdde1')
    ax1.grid(True, linestyle='--')

    # Pointwise relative error with respect to finest resolution N_x = 1200
    ref_x = conv_data[1200][1e8]['E_keV']
    ref_N = conv_data[1200][1e8]['N_E']
    for N in [150, 300, 600]:
        interp_N = np.interp(ref_x, conv_data[N][1e8]['E_keV'], conv_data[N][1e8]['N_E'])
        diff = np.abs(interp_N - ref_N) / np.max(ref_N)
        ax2.semilogy(ref_x, np.maximum(diff, 1e-7), 
                     color=colors_conv[N], linestyle=styles_conv[N], label=f'$N_x = {N}$ vs $1200$')
        
    ax2.set_xlim(0.2, 5.0)
    ax2.set_ylim(1e-6, 1e-1)
    ax2.set_xlabel(r'Photon Energy $E_\gamma\ [\mathrm{keV}]$')
    ax2.set_ylabel(r'Relative Error $|\Delta (dN/dE)| / \max(dN/dE)$')
    ax2.set_title(r'(b) Pointwise Relative Error')
    ax2.legend(frameon=True, facecolor='#ffffff', edgecolor='#dcdde1')
    ax2.grid(True, which='both', linestyle='--')
    fig.savefig(os.path.join(output_dir, "fig6_convergence_test.pdf"))
    fig.savefig(os.path.join(output_dir, "fig6_convergence_test.png"))
    plt.close(fig)
    print("  ✓ Figure 6 saved to fig/fig6_convergence_test.[pdf/png]")

    print("\nAll 6 figures in full color successfully generated and saved to ./fig/!")


if __name__ == '__main__':
    main()
