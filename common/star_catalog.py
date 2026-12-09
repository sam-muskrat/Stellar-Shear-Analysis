"""Reader for the TXPipe DP2 star catalog (HDF5 written by TXPipe's star-catalog ingest).

Layout: one group per band, ``/stars/<band>/<column>``, one 1-D dataset per column
(coord_ra/coord_dec in degrees, psfMag, extendedness, tract, objectId, calib_psf_reserved,
calib_psf_used, hsm_moments*, ...). Needs h5py (present in the desc-stack image).
"""

import os
import pathlib

import numpy as np
from astropy.table import Table

DEFAULT_COLUMNS = ("objectId", "tract", "coord_ra", "coord_dec", "psfMag", "extendedness")


def default_star_catalog_path():
    """$SCRATCH/txpipe-outputs/dp2/star_catalog/output/dp2_star_catalog.hdf5."""
    return (pathlib.Path(os.environ.get("SCRATCH", "."))
            / "txpipe-outputs" / "dp2" / "star_catalog" / "output" / "dp2_star_catalog.hdf5")


def load_star_catalog(path=None, band="r", columns=DEFAULT_COLUMNS, tracts=None,
                      mag_range=None, require_extendedness_zero=False, reserved_only=True):
    """Read ``/stars/<band>`` into an astropy Table, applying the selections in order.

    tracts                    -- keep only rows whose ``tract`` is in this iterable (None = all)
    mag_range                 -- (min, max): keep min < psfMag < max (NaN psfMag is dropped)
    require_extendedness_zero -- keep only extendedness == 0
    reserved_only             -- keep only calib_psf_reserved == True (stars held out of PSF
                                 modeling); False keeps whatever the ingest wrote, e.g. also
                                 PSF-used stars if the ingest filter is changed later
    """
    import h5py

    path = pathlib.Path(path) if path is not None else default_star_catalog_path()
    with h5py.File(path, "r") as f:
        grp = f[f"stars/{band}"]
        keep = np.ones(grp["tract"].shape[0], dtype=bool)
        if tracts is not None:
            keep &= np.isin(grp["tract"][:], np.asarray(list(tracts), dtype=np.int64))
        if mag_range is not None:
            mag = grp["psfMag"][:]
            keep &= (mag > mag_range[0]) & (mag < mag_range[1])
        if require_extendedness_zero:
            keep &= grp["extendedness"][:] == 0
        if reserved_only:
            keep &= grp["calib_psf_reserved"][:].astype(bool)
        return Table({col: grp[col][:][keep] for col in columns})


def split_by_tract(table):
    """{tract: sub-Table} for a star table with a ``tract`` column."""
    tract = np.asarray(table["tract"])
    order = np.argsort(tract, kind="stable")
    uniq, start = np.unique(tract[order], return_index=True)
    bounds = list(start[1:]) + [len(order)]
    return {int(t): table[order[s:e]] for t, s, e in zip(uniq, start, bounds)}
