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
from pathlib import Path

import h5py

from gprMax.grid.fdtd_grid import FDTDGrid

from ._version import __version__

logger = logging.getLogger(__name__)


def store_outputs(G: FDTDGrid, iteration: int):
    """Stores field component values for every receiver and transmission line.

    Args:
        G: FDTDGrid class describing a grid in a model.
    """

    # Assign iteration and fields to local variables
    Ex, Ey, Ez, Hx, Hy, Hz = G.Ex, G.Ey, G.Ez, G.Hx, G.Hy, G.Hz

    for rx in G.rxs:
        for output in rx.outputs:
            # Store electric or magnetic field components
            if "I" not in output:
                field = locals()[output]
                rx.outputs[output][iteration] = field[rx.xcoord, rx.ycoord, rx.zcoord]
            # Store current component
            else:
                func = globals()[output]
                rx.outputs[output][iteration] = func(rx.xcoord, rx.ycoord, rx.zcoord, Hx, Hy, Hz, G)

    for tl in G.transmissionlines:
        tl.Vtotal[iteration] = tl.voltage[tl.antpos]
        tl.Itotal[iteration] = tl.current[tl.antpos]

    # Store nearfield surface data
    store_nearfield_surfaces(G, iteration)


def store_nearfield_surfaces(G: FDTDGrid, iteration: int):
    """Stores tangential E and H fields on nearfield surfaces.

    Args:
        G: FDTDGrid class describing a grid in a model.
        iteration: Current time step iteration.
    """
    if not G.nearfield_surfaces:
        return

    Ex, Ey, Ez, Hx, Hy, Hz = G.Ex, G.Ey, G.Ez, G.Hx, G.Hy, G.Hz

    for nf_surface in G.nearfield_surfaces:
        lower = nf_surface.lower
        upper = nf_surface.upper

        # Face at x = lower (normal in -x direction)
        # Tangential components: Ey, Ez, Hy, Hz
        x = lower[0]
        for y in range(lower[1], upper[1] + 1):
            for z in range(lower[2], upper[2] + 1):
                yi = y - lower[1]
                zi = z - lower[2]
                nf_surface.fields['x_lower']['Ey'][yi, zi, iteration] = Ey[x, y, z]
                nf_surface.fields['x_lower']['Ez'][yi, zi, iteration] = Ez[x, y, z]
                nf_surface.fields['x_lower']['Hy'][yi, zi, iteration] = Hy[x, y, z]
                nf_surface.fields['x_lower']['Hz'][yi, zi, iteration] = Hz[x, y, z]

        # Face at x = upper (normal in +x direction)
        x = upper[0]
        for y in range(lower[1], upper[1] + 1):
            for z in range(lower[2], upper[2] + 1):
                yi = y - lower[1]
                zi = z - lower[2]
                nf_surface.fields['x_upper']['Ey'][yi, zi, iteration] = Ey[x, y, z]
                nf_surface.fields['x_upper']['Ez'][yi, zi, iteration] = Ez[x, y, z]
                nf_surface.fields['x_upper']['Hy'][yi, zi, iteration] = Hy[x, y, z]
                nf_surface.fields['x_upper']['Hz'][yi, zi, iteration] = Hz[x, y, z]

        # Face at y = lower (normal in -y direction)
        # Tangential components: Ex, Ez, Hx, Hz
        y = lower[1]
        for x in range(lower[0], upper[0] + 1):
            for z in range(lower[2], upper[2] + 1):
                xi = x - lower[0]
                zi = z - lower[2]
                nf_surface.fields['y_lower']['Ex'][xi, zi, iteration] = Ex[x, y, z]
                nf_surface.fields['y_lower']['Ez'][xi, zi, iteration] = Ez[x, y, z]
                nf_surface.fields['y_lower']['Hx'][xi, zi, iteration] = Hx[x, y, z]
                nf_surface.fields['y_lower']['Hz'][xi, zi, iteration] = Hz[x, y, z]

        # Face at y = upper (normal in +y direction)
        y = upper[1]
        for x in range(lower[0], upper[0] + 1):
            for z in range(lower[2], upper[2] + 1):
                xi = x - lower[0]
                zi = z - lower[2]
                nf_surface.fields['y_upper']['Ex'][xi, zi, iteration] = Ex[x, y, z]
                nf_surface.fields['y_upper']['Ez'][xi, zi, iteration] = Ez[x, y, z]
                nf_surface.fields['y_upper']['Hx'][xi, zi, iteration] = Hx[x, y, z]
                nf_surface.fields['y_upper']['Hz'][xi, zi, iteration] = Hz[x, y, z]

        # Face at z = lower (normal in -z direction)
        # Tangential components: Ex, Ey, Hx, Hy
        z = lower[2]
        for x in range(lower[0], upper[0] + 1):
            for y in range(lower[1], upper[1] + 1):
                xi = x - lower[0]
                yi = y - lower[1]
                nf_surface.fields['z_lower']['Ex'][xi, yi, iteration] = Ex[x, y, z]
                nf_surface.fields['z_lower']['Ey'][xi, yi, iteration] = Ey[x, y, z]
                nf_surface.fields['z_lower']['Hx'][xi, yi, iteration] = Hx[x, y, z]
                nf_surface.fields['z_lower']['Hy'][xi, yi, iteration] = Hy[x, y, z]

        # Face at z = upper (normal in +z direction)
        z = upper[2]
        for x in range(lower[0], upper[0] + 1):
            for y in range(lower[1], upper[1] + 1):
                xi = x - lower[0]
                yi = y - lower[1]
                nf_surface.fields['z_upper']['Ex'][xi, yi, iteration] = Ex[x, y, z]
                nf_surface.fields['z_upper']['Ey'][xi, yi, iteration] = Ey[x, y, z]
                nf_surface.fields['z_upper']['Hx'][xi, yi, iteration] = Hx[x, y, z]
                nf_surface.fields['z_upper']['Hy'][xi, yi, iteration] = Hy[x, y, z]


# TODO: Add type information for grid (without a circular dependency)
def write_hdf5_outputfile(outputfile: Path, title: str, model):
    """Writes an output file in HDF5 (.h5) format.

    Args:
        outputfile: string of the name of the output file.
        G: FDTDGrid class describing a grid in a model.
    """
    # Create output file and write top-level meta data, meta data for main grid,
    # and any outputs in the main grid
    f = h5py.File(outputfile, "w")
    f.attrs["gprMax"] = __version__
    f.attrs["Title"] = title
    f.attrs["Iterations"] = model.iterations
    f.attrs["srcsteps"] = model.srcsteps
    f.attrs["rxsteps"] = model.rxsteps
    write_hd5_data(f, model.G)

    # Write meta data and data for any subgrids
    sg_rxs = [True for sg in model.subgrids if sg.rxs]
    sg_tls = [True for sg in model.subgrids if sg.transmissionlines]
    if sg_rxs or sg_tls:
        for sg in model.subgrids:
            grp = f.create_group(f"/subgrids/{sg.name}")
            write_hd5_data(grp, sg, is_subgrid=True)

    logger.basic("")
    logger.basic(f"Written output file: {outputfile.name}\n")


def write_hd5_data(basegrp, grid, is_subgrid=False):
    """Writes grid meta data and data to HDF5 group.

    Args:
        basegrp: dict of HDF5 group.
        grid: FDTDGrid class describing a grid in a model.
        is_subgrid: boolean for grid instance the main grid or a subgrid.
    """

    # Write meta data for grid
    basegrp.attrs["nx_ny_nz"] = (grid.nx, grid.ny, grid.nz)
    basegrp.attrs["dx_dy_dz"] = (grid.dx, grid.dy, grid.dz)
    basegrp.attrs["dt"] = grid.dt
    nsrc = len(
        grid.voltagesources + grid.hertziandipoles + grid.magneticdipoles + grid.transmissionlines
    )
    basegrp.attrs["nsrc"] = nsrc
    basegrp.attrs["nrx"] = len(grid.rxs)

    if is_subgrid:
        # Write additional meta data about subgrid
        basegrp.attrs["Iterations"] = grid.iterations
        basegrp.attrs["srcsteps"] = grid.srcsteps
        basegrp.attrs["rxsteps"] = grid.rxsteps
        basegrp.attrs["is_os_sep"] = grid.is_os_sep
        basegrp.attrs["pml_separation"] = grid.pml_separation
        basegrp.attrs["subgrid_pml_thickness"] = grid.pmls["thickness"]["x0"]
        basegrp.attrs["filter"] = grid.filter
        basegrp.attrs["ratio"] = grid.ratio
        basegrp.attrs["interpolation"] = grid.interpolation

    # Create group for sources (except transmission lines); add type and positional data attributes
    srclist = grid.voltagesources + grid.hertziandipoles + grid.magneticdipoles
    for srcindex, src in enumerate(srclist):
        grp = basegrp.create_group(f"srcs/src{str(srcindex + 1)}")
        grp.attrs["Type"] = type(src).__name__
        grp.attrs["Position"] = (
            src.xcoord * grid.dx,
            src.ycoord * grid.dy,
            src.zcoord * grid.dz,
        )

    # Create group for transmission lines; add positional data, line resistance and
    # line discretisation attributes; write arrays for line voltages and currents
    for tlindex, tl in enumerate(grid.transmissionlines):
        grp = basegrp.create_group("tls/tl" + str(tlindex + 1))
        grp.attrs["Position"] = (
            tl.xcoord * grid.dx,
            tl.ycoord * grid.dy,
            tl.zcoord * grid.dz,
        )
        grp.attrs["Resistance"] = tl.resistance
        grp.attrs["dl"] = tl.dl
        # Save incident voltage and current
        grp["Vinc"] = tl.Vinc
        grp["Iinc"] = tl.Iinc
        # Save total voltage and current
        basegrp["tls/tl" + str(tlindex + 1) + "/Vtotal"] = tl.Vtotal
        basegrp["tls/tl" + str(tlindex + 1) + "/Itotal"] = tl.Itotal

    # Ensure the order of receivers is always consistent (Needed for
    # consistancy when using MPI with multiple receivers)
    grid.rxs.sort(key=lambda rx: rx.ID)

    # Create group, add positional data and write field component arrays for receivers
    for rxindex, rx in enumerate(grid.rxs):
        grp = basegrp.create_group("rxs/rx" + str(rxindex + 1))
        if rx.ID:
            grp.attrs["Name"] = rx.ID
        grp.attrs["Position"] = (
            rx.xcoord * grid.dx,
            rx.ycoord * grid.dy,
            rx.zcoord * grid.dz,
        )

        for output in rx.outputs:
            basegrp["rxs/rx" + str(rxindex + 1) + "/" + output] = rx.outputs[output]

    # Write farfield receivers
    if grid.farfield_rxs:
        # Ensure consistent ordering
        grid.farfield_rxs.sort(key=lambda ff: ff.ID)

        for ffindex, ff in enumerate(grid.farfield_rxs):
            grp = basegrp.create_group("farfield_rxs/frx" + str(ffindex + 1))
            if ff.ID:
                grp.attrs["Name"] = ff.ID
            grp.attrs["Position"] = (
                ff.coord[0],
                ff.coord[1],
                ff.coord[2],
            )
            grp.attrs["SurfaceID"] = ff.surface_id

            for output in ff.outputs:
                if ff.outputs[output] is not None:
                    # Store time-domain data (real-valued)
                    basegrp["farfield_rxs/frx" + str(ffindex + 1) + "/" + output] = ff.outputs[output]


def Ix(x, y, z, Hx, Hy, Hz, G):
    """Calculates the x-component of current at a grid position.

    Args:
        x, y, z: floats for coordinates of position in grid.
        Hx, Hy, Hz: numpy array of magnetic field values.
        G: FDTDGrid class describing a grid in a model.
    """

    if y == 0 or z == 0:
        Ix = 0
    else:
        Ix = G.dy * (Hy[x, y, z - 1] - Hy[x, y, z]) + G.dz * (Hz[x, y, z] - Hz[x, y - 1, z])

    return Ix


def Iy(x, y, z, Hx, Hy, Hz, G):
    """Calculates the y-component of current at a grid position.

    Args:
        x, y, z: floats for coordinates of position in grid.
        Hx, Hy, Hz: numpy array of magnetic field values.
        G: FDTDGrid class describing a grid in a model.
    """

    if x == 0 or z == 0:
        Iy = 0
    else:
        Iy = G.dx * (Hx[x, y, z] - Hx[x, y, z - 1]) + G.dz * (Hz[x - 1, y, z] - Hz[x, y, z])

    return Iy


def Iz(x, y, z, Hx, Hy, Hz, G):
    """Calculates the z-component of current at a grid position.

    Args:
        x, y, z: floats for coordinates of position in grid.
        Hx, Hy, Hz: numpy array of magnetic field values.
        G: FDTDGrid class describing a grid in a model.
    """

    if x == 0 or y == 0:
        Iz = 0
    else:
        Iz = G.dx * (Hx[x, y - 1, z] - Hx[x, y, z]) + G.dy * (Hy[x, y, z] - Hy[x - 1, y, z])

    return Iz
