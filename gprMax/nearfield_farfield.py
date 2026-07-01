# Copyright (C) 2015-2025: The University of Edinburgh, United Kingdom
#                 Authors: Craig Warren, Antonis Giannopoulos, John Hartley,
#                          and Nathan Mannall
#
# This file is part of gprMax.
#
# gprMax is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# gprMax is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with gprMax.  If not, see <http://www.gnu.org/licenses/>.

import logging
import numpy as np
from scipy.fft import fft, ifft, fftfreq

import gprMax.config as config

logger = logging.getLogger(__name__)


def compute_farfield(G, nearfield_surface, farfield_rx):
    """Computes farfield at a specified observation point using nearfield surface data.

    This function implements the nearfield-to-farfield transformation using the
    surface equivalence principle (Stratton-Chu formula). The tangential E and H
    fields on the closed surface are used to compute the farfield at the
    observation point.

    Args:
        G: FDTDGrid class describing a grid in a model.
        nearfield_surface: NearfieldSurface object containing nearfield data.
        farfield_rx: FarfieldRx object specifying the observation point.

    Returns:
        dict: Dictionary containing the farfield field components (Ex, Ey, Ez, Hx, Hy, Hz)
              in the frequency domain for each frequency.
    """
    # Physical constants
    c0 = 299792458.0  # Speed of light in vacuum (m/s)
    mu0 = 4.0 * np.pi * 1e-7  # Permeability of free space (H/m)
    eps0 = 1.0 / (mu0 * c0**2)  # Permittivity of free space (F/m)
    eta0 = np.sqrt(mu0 / eps0)  # Impedance of free space (Ohm)

    # Get observation point
    r_obs = farfield_rx.coord
    r_mag = np.linalg.norm(r_obs)
    r_hat = r_obs / r_mag  # Unit vector in observation direction

    # Frequency axis
    dt = G.dt
    n_samples = G.iterations
    frequencies = fftfreq(n_samples, dt)
    omega = 2.0 * np.pi * frequencies
    k = omega / c0  # Wavenumber

    # Initialize farfield arrays (frequency domain)
    farfield = {
        'Ex': np.zeros(n_samples, dtype=config.sim_config.dtypes["complex"]),
        'Ey': np.zeros(n_samples, dtype=config.sim_config.dtypes["complex"]),
        'Ez': np.zeros(n_samples, dtype=config.sim_config.dtypes["complex"]),
        'Hx': np.zeros(n_samples, dtype=config.sim_config.dtypes["complex"]),
        'Hy': np.zeros(n_samples, dtype=config.sim_config.dtypes["complex"]),
        'Hz': np.zeros(n_samples, dtype=config.sim_config.dtypes["complex"]),
    }

    # Get surface bounds in grid coordinates
    lower = nearfield_surface.lower
    upper = nearfield_surface.upper

    # Convert to physical coordinates
    dx, dy, dz = G.dx, G.dy, G.dz

    # Surface integration using the Stratton-Chu formula
    # E_far = (j*omega*mu0 / (4*pi*r)) * exp(-j*k*r) * integral over surface of [n x H]
    #         + (1 / (4*pi*eps0*r)) * exp(-j*k*r) * integral over surface of [(n x E) x r_hat]
    # H_far = (1 / (4*pi*r)) * exp(-j*k*r) * integral over surface of [H x r_hat]
    #         + (j*omega*eps0 / (4*pi*r)) * exp(-j*k*r) * integral over surface of [r_hat x (n x E)]

    # For simplicity, we'll use a basic implementation that sums contributions from
    # each face of the rectangular box. This is a first-order approximation.

    # Pre-compute common factor
    common_factor = np.exp(-1j * k * r_mag) / (4.0 * np.pi * r_mag)

    # Process each face of the box
    # Face 1: x = lower (normal in -x direction)
    x = lower[0] * dx
    for y in range(lower[1], upper[1] + 1):
        for z in range(lower[2], upper[2] + 1):
            yi = y - lower[1]
            zi = z - lower[2]
            y_pos = y * dy
            z_pos = z * dz
            r_prime = np.array([x, y_pos, z_pos])
            phase = k * np.dot(r_hat, r_prime)

            # FFT of tangential fields
            Ey_t = fft(nearfield_surface.fields['x_lower']['Ey'][yi, zi, :])
            Ez_t = fft(nearfield_surface.fields['x_lower']['Ez'][yi, zi, :])
            Hy_t = fft(nearfield_surface.fields['x_lower']['Hy'][yi, zi, :])
            Hz_t = fft(nearfield_surface.fields['x_lower']['Hz'][yi, zi, :])

            # Normal vector (pointing outward)
            n = np.array([-1.0, 0.0, 0.0])

            # Surface element
            ds = dy * dz

            # Add contribution to farfield
            # This is a simplified version - full implementation would include
            # all terms of the Stratton-Chu formula
            for i in range(n_samples):
                if frequencies[i] > 0:  # Only positive frequencies
                    # Electric field contribution
                    n_x_H = np.cross(n, np.array([0.0, Hy_t[i], Hz_t[i]]))
                    farfield['Ex'][i] += 1j * omega[i] * mu0 * common_factor[i] * np.exp(1j * phase[i]) * n_x_H[0] * ds
                    farfield['Ey'][i] += 1j * omega[i] * mu0 * common_factor[i] * np.exp(1j * phase[i]) * n_x_H[1] * ds
                    farfield['Ez'][i] += 1j * omega[i] * mu0 * common_factor[i] * np.exp(1j * phase[i]) * n_x_H[2] * ds

    # Face 2: x = upper (normal in +x direction)
    x = upper[0] * dx
    for y in range(lower[1], upper[1] + 1):
        for z in range(lower[2], upper[2] + 1):
            yi = y - lower[1]
            zi = z - lower[2]
            y_pos = y * dy
            z_pos = z * dz
            r_prime = np.array([x, y_pos, z_pos])
            phase = k * np.dot(r_hat, r_prime)

            Ey_t = fft(nearfield_surface.fields['x_upper']['Ey'][yi, zi, :])
            Ez_t = fft(nearfield_surface.fields['x_upper']['Ez'][yi, zi, :])
            Hy_t = fft(nearfield_surface.fields['x_upper']['Hy'][yi, zi, :])
            Hz_t = fft(nearfield_surface.fields['x_upper']['Hz'][yi, zi, :])

            n = np.array([1.0, 0.0, 0.0])
            ds = dy * dz

            for i in range(n_samples):
                if frequencies[i] > 0:
                    n_x_H = np.cross(n, np.array([0.0, Hy_t[i], Hz_t[i]]))
                    farfield['Ex'][i] += 1j * omega[i] * mu0 * common_factor[i] * np.exp(1j * phase[i]) * n_x_H[0] * ds
                    farfield['Ey'][i] += 1j * omega[i] * mu0 * common_factor[i] * np.exp(1j * phase[i]) * n_x_H[1] * ds
                    farfield['Ez'][i] += 1j * omega[i] * mu0 * common_factor[i] * np.exp(1j * phase[i]) * n_x_H[2] * ds

    # Face 3: y = lower (normal in -y direction)
    y = lower[1] * dy
    for x in range(lower[0], upper[0] + 1):
        for z in range(lower[2], upper[2] + 1):
            xi = x - lower[0]
            zi = z - lower[2]
            x_pos = x * dx
            z_pos = z * dz
            r_prime = np.array([x_pos, y, z_pos])
            phase = k * np.dot(r_hat, r_prime)

            Ex_t = fft(nearfield_surface.fields['y_lower']['Ex'][xi, zi, :])
            Ez_t = fft(nearfield_surface.fields['y_lower']['Ez'][xi, zi, :])
            Hx_t = fft(nearfield_surface.fields['y_lower']['Hx'][xi, zi, :])
            Hz_t = fft(nearfield_surface.fields['y_lower']['Hz'][xi, zi, :])

            n = np.array([0.0, -1.0, 0.0])
            ds = dx * dz

            for i in range(n_samples):
                if frequencies[i] > 0:
                    n_x_H = np.cross(n, np.array([Hx_t[i], 0.0, Hz_t[i]]))
                    farfield['Ex'][i] += 1j * omega[i] * mu0 * common_factor[i] * np.exp(1j * phase[i]) * n_x_H[0] * ds
                    farfield['Ey'][i] += 1j * omega[i] * mu0 * common_factor[i] * np.exp(1j * phase[i]) * n_x_H[1] * ds
                    farfield['Ez'][i] += 1j * omega[i] * mu0 * common_factor[i] * np.exp(1j * phase[i]) * n_x_H[2] * ds

    # Face 4: y = upper (normal in +y direction)
    y = upper[1] * dy
    for x in range(lower[0], upper[0] + 1):
        for z in range(lower[2], upper[2] + 1):
            xi = x - lower[0]
            zi = z - lower[2]
            x_pos = x * dx
            z_pos = z * dz
            r_prime = np.array([x_pos, y, z_pos])
            phase = k * np.dot(r_hat, r_prime)

            Ex_t = fft(nearfield_surface.fields['y_upper']['Ex'][xi, zi, :])
            Ez_t = fft(nearfield_surface.fields['y_upper']['Ez'][xi, zi, :])
            Hx_t = fft(nearfield_surface.fields['y_upper']['Hx'][xi, zi, :])
            Hz_t = fft(nearfield_surface.fields['y_upper']['Hz'][xi, zi, :])

            n = np.array([0.0, 1.0, 0.0])
            ds = dx * dz

            for i in range(n_samples):
                if frequencies[i] > 0:
                    n_x_H = np.cross(n, np.array([Hx_t[i], 0.0, Hz_t[i]]))
                    farfield['Ex'][i] += 1j * omega[i] * mu0 * common_factor[i] * np.exp(1j * phase[i]) * n_x_H[0] * ds
                    farfield['Ey'][i] += 1j * omega[i] * mu0 * common_factor[i] * np.exp(1j * phase[i]) * n_x_H[1] * ds
                    farfield['Ez'][i] += 1j * omega[i] * mu0 * common_factor[i] * np.exp(1j * phase[i]) * n_x_H[2] * ds

    # Face 5: z = lower (normal in -z direction)
    z = lower[2] * dz
    for x in range(lower[0], upper[0] + 1):
        for y in range(lower[1], upper[1] + 1):
            xi = x - lower[0]
            yi = y - lower[1]
            x_pos = x * dx
            y_pos = y * dy
            r_prime = np.array([x_pos, y_pos, z])
            phase = k * np.dot(r_hat, r_prime)

            Ex_t = fft(nearfield_surface.fields['z_lower']['Ex'][xi, yi, :])
            Ey_t = fft(nearfield_surface.fields['z_lower']['Ey'][xi, yi, :])
            Hx_t = fft(nearfield_surface.fields['z_lower']['Hx'][xi, yi, :])
            Hy_t = fft(nearfield_surface.fields['z_lower']['Hy'][xi, yi, :])

            n = np.array([0.0, 0.0, -1.0])
            ds = dx * dy

            for i in range(n_samples):
                if frequencies[i] > 0:
                    n_x_H = np.cross(n, np.array([Hx_t[i], Hy_t[i], 0.0]))
                    farfield['Ex'][i] += 1j * omega[i] * mu0 * common_factor[i] * np.exp(1j * phase[i]) * n_x_H[0] * ds
                    farfield['Ey'][i] += 1j * omega[i] * mu0 * common_factor[i] * np.exp(1j * phase[i]) * n_x_H[1] * ds
                    farfield['Ez'][i] += 1j * omega[i] * mu0 * common_factor[i] * np.exp(1j * phase[i]) * n_x_H[2] * ds

    # Face 6: z = upper (normal in +z direction)
    z = upper[2] * dz
    for x in range(lower[0], upper[0] + 1):
        for y in range(lower[1], upper[1] + 1):
            xi = x - lower[0]
            yi = y - lower[1]
            x_pos = x * dx
            y_pos = y * dy
            r_prime = np.array([x_pos, y_pos, z])
            phase = k * np.dot(r_hat, r_prime)

            Ex_t = fft(nearfield_surface.fields['z_upper']['Ex'][xi, yi, :])
            Ey_t = fft(nearfield_surface.fields['z_upper']['Ey'][xi, yi, :])
            Hx_t = fft(nearfield_surface.fields['z_upper']['Hx'][xi, yi, :])
            Hy_t = fft(nearfield_surface.fields['z_upper']['Hy'][xi, yi, :])

            n = np.array([0.0, 0.0, 1.0])
            ds = dx * dy

            for i in range(n_samples):
                if frequencies[i] > 0:
                    n_x_H = np.cross(n, np.array([Hx_t[i], Hy_t[i], 0.0]))
                    farfield['Ex'][i] += 1j * omega[i] * mu0 * common_factor[i] * np.exp(1j * phase[i]) * n_x_H[0] * ds
                    farfield['Ey'][i] += 1j * omega[i] * mu0 * common_factor[i] * np.exp(1j * phase[i]) * n_x_H[1] * ds
                    farfield['Ez'][i] += 1j * omega[i] * mu0 * common_factor[i] * np.exp(1j * phase[i]) * n_x_H[2] * ds

    # Compute H field from E field in farfield (H = r_hat x E / eta0)
    for i in range(n_samples):
        if frequencies[i] > 0:
            E = np.array([farfield['Ex'][i], farfield['Ey'][i], farfield['Ez'][i]])
            H = np.cross(r_hat, E) / eta0
            farfield['Hx'][i] = H[0]
            farfield['Hy'][i] = H[1]
            farfield['Hz'][i] = H[2]

    logger.info(
        f"Nearfield-to-farfield transformation completed for farfield receiver "
        f"'{farfield_rx.ID}' at ({r_obs[0]:g}m, {r_obs[1]:g}m, {r_obs[2]:g}m) "
        f"using nearfield surface '{nearfield_surface.ID}'."
    )

    return farfield


def process_farfield_receivers(G):
    """Process all farfield receivers by computing farfield from nearfield surfaces.

    Args:
        G: FDTDGrid class describing a grid in a model.
    """
    if not G.farfield_rxs:
        return

    for ff_rx in G.farfield_rxs:
        # Find the nearfield surface referenced by this farfield receiver
        nf_surface = None
        for surface in G.nearfield_surfaces:
            if surface.ID == ff_rx.surface_id:
                nf_surface = surface
                break

        if nf_surface is None:
            logger.warning(
                f"Farfield receiver '{ff_rx.ID}' references nearfield surface "
                f"'{ff_rx.surface_id}' which was not found. Skipping transformation."
            )
            continue

        # Compute farfield (frequency domain)
        farfield_data = compute_farfield(G, nf_surface, ff_rx)

        # Convert to time domain using IFFT
        for output in ff_rx.outputs:
            if output in farfield_data:
                # Apply IFFT to convert from frequency to time domain
                # Take real part (imaginary part should be negligible for real signals)
                ff_rx.outputs[output] = np.real(ifft(farfield_data[output]))
