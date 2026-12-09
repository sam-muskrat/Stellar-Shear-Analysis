"""Matching and response helpers shared by the ShearObject analysis notebooks.

Pure numpy/scipy/astropy -- no LSST stack needed.
"""

import numpy as np
from astropy.table import Table
from scipy.spatial import KDTree

META_STEPS = ["ns", "1p", "1m", "2p", "2m"]
SHEARED_STEPS = ["1p", "1m", "2p", "2m"]


def sky_to_deg_xy(ra, dec):
    """(ra, dec) in degrees -> locally flat (ra*cos(dec), dec) coordinates for KD-tree matching."""
    ra = np.asarray(ra, dtype=float)
    dec = np.asarray(dec, dtype=float)
    return np.column_stack([ra * np.cos(np.radians(dec)), dec])


def match_positions(query_xy, cand_xy, max_dist, k=5):
    """One-to-one nearest-neighbor match with next-neighbor promotion on collision (same
    algorithm as ShearObject_sizeMagPlot-RSP.ipynb Section 7.1).

    Returns (dist, ind): for each query, the distance to and index of its matched candidate;
    unmatched queries get dist=inf and ind=len(cand_xy).
    """
    n_cand = len(cand_xy)
    tree = KDTree(cand_xy)
    dist, ind = tree.query(query_xy, k=k, distance_upper_bound=max_dist)

    dist_final = np.full(len(query_xy), np.inf)
    ind_final = np.full(len(query_xy), n_cand)

    for layer in range(k):
        empty = np.isinf(dist_final)
        dist_final[empty] = dist[empty, layer]
        ind_final[empty] = ind[empty, layer]

        claimed, counts = np.unique(ind_final[ind_final < n_cand], return_counts=True)
        for c in claimed[counts > 1]:
            claimants = np.where(ind_final == c)[0]
            winner = claimants[np.argmin(dist_final[claimants])]
            losers = claimants[claimants != winner]
            dist_final[losers] = np.inf
            ind_final[losers] = n_cand

    return dist_final, ind_final


def tract_response(cut, dgamma=0.01):
    """Mean g1/g2 per metaStep -> (n_ns, R11, R12, R21, R22), for one tract's already-cut rows."""
    step_arr = np.asarray(cut["metaStep"]).astype(str)  # guard against bytes from parquet
    g1_arr = np.asarray(cut["gauss_g1"], dtype=float)
    g2_arr = np.asarray(cut["gauss_g2"], dtype=float)

    mean_g1, mean_g2, n = {}, {}, {}
    for step in META_STEPS:
        smask = step_arr == step
        n[step] = int(smask.sum())
        mean_g1[step] = float(np.mean(g1_arr[smask])) if n[step] else np.nan
        mean_g2[step] = float(np.mean(g2_arr[smask])) if n[step] else np.nan

    if all(n[s] > 0 for s in SHEARED_STEPS):
        R11 = (mean_g1["1p"] - mean_g1["1m"]) / (2 * dgamma)
        R12 = (mean_g1["2p"] - mean_g1["2m"]) / (2 * dgamma)
        R21 = (mean_g2["1p"] - mean_g2["1m"]) / (2 * dgamma)
        R22 = (mean_g2["2p"] - mean_g2["2m"]) / (2 * dgamma)
    else:
        R11 = R12 = R21 = R22 = np.nan
    return n["ns"], R11, R12, R21, R22


def circular_mean_ra(ra):
    """Mean RA in degrees (0-360), averaging on the circle so tracts straddling 0 work."""
    ra_rad = np.radians(np.asarray(ra, dtype=float))
    return float(np.degrees(np.arctan2(np.mean(np.sin(ra_rad)), np.mean(np.cos(ra_rad)))) % 360)


def tract_center(path):
    """Cheap tract center from a per-tract parquet file: circular mean ra, plain mean dec,
    reading just the ra/dec columns."""
    tab = Table.read(path, include_names=["ra", "dec"])
    return circular_mean_ra(tab["ra"]), float(np.mean(tab["dec"]))
