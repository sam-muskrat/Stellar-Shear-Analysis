"""Read DP2 ShearObject / Object rows from either the Butler (NERSC) or TAP (Rubin Science Platform).

The analysis notebooks only need three things from the data release:

* ``list_tracts(region)``            -- tract ids with ShearObject data overlapping an RA/Dec box
* ``get_shear_objects(tract, ...)``  -- one tract of ``dp2.ShearObject`` (all metaSteps), cut
* ``get_objects(tracts, ...)``       -- ``dp2.Object`` rows for some tracts, cut, keyed by tract

``DP2Client`` provides those on two backends with the same call signatures and the same results:

* ``"tap"``    -- ADQL queries through ``lsst.rsp`` (only works on the RSP). Cuts run server-side.
* ``"butler"`` -- ``lsst.daf.butler`` reads of the per-tract parquet datasets ``object_shear_all``
  (= ``dp2.ShearObject``) and ``object`` (= ``dp2.Object``). Column names are identical to TAP,
  except that the Object parquet has no ``*Mag`` columns: those are derived here from ``*Flux``
  exactly as TAP does. Only the requested columns are read from disk; cuts are then applied in
  numpy with SQL semantics (a null value never passes a cut).

Cuts are written once, backend-independently, as ``(column, op, value)`` tuples, e.g.
``[("is_primary", "==", 1), ("mfrac", "<", 0.1)]``, with ``op`` one of ``== != < <= > >=``.

Butler at NERSC needs the DESC stack environment (the ``desc-stack`` Jupyter kernel) and DESC's
DP2 database credentials in ``~/.lsst/db-auth.yaml`` (see DESC's DP2 data-access instructions).
"""

import operator
import os
import pathlib

import numpy as np
import astropy.units as u
from astropy.table import MaskedColumn, Table

NERSC_REPO_INDEX = "/global/cfs/cdirs/lsst/production/gen3/shared/data-repos.yaml"
SHEAR_DATASET = "object_shear_all"   # Butler dataset behind the dp2.ShearObject TAP table
OBJECT_DATASET = "object"            # Butler dataset behind the dp2.Object TAP table
SKYMAP = "lsst_cells_v2"

_NUMPY_OPS = {"==": operator.eq, "!=": operator.ne, "<": operator.lt,
              "<=": operator.le, ">": operator.gt, ">=": operator.ge}
_ADQL_OPS = {"==": "=", "!=": "<>", "<": "<", "<=": "<=", ">": ">", ">=": ">="}


# --------------------------------------------------------------------------------------------
# Environment defaults
# --------------------------------------------------------------------------------------------

def default_backend():
    """'butler' at NERSC, 'tap' anywhere else (i.e. on the RSP)."""
    return "butler" if os.environ.get("NERSC_HOST") else "tap"


def default_data_dir():
    """Where per-tract ShearObject parquet files live.

    $SCRATCH/stellar-shear-analysis/shear_objects at NERSC (home quota is too small for these),
    otherwise ./shear_objects next to the notebook, as on the RSP.
    """
    scratch = os.environ.get("SCRATCH")
    if scratch:
        return pathlib.Path(scratch) / "stellar-shear-analysis" / "shear_objects"
    return pathlib.Path("shear_objects")


def mag_to_flux(mag):
    """AB magnitude -> flux in nJy."""
    return (mag * u.ABmag).to(u.nJy).value


# --------------------------------------------------------------------------------------------
# Cuts
# --------------------------------------------------------------------------------------------

def _check_op(op):
    if op not in _NUMPY_OPS:
        raise ValueError(f"unsupported cut operator {op!r}; use one of {sorted(_NUMPY_OPS)}")


def _adql_value(value):
    if isinstance(value, (bool, np.bool_)):
        return str(int(value))
    if isinstance(value, str):
        return "'" + value.replace("'", "''") + "'"
    return f"{value}"


def cuts_to_adql(cuts):
    """[(col, op, value), ...] -> list of ADQL predicates (to be AND-ed)."""
    out = []
    for col, op, value in cuts:
        _check_op(op)
        out.append(f"{col} {_ADQL_OPS[op]} {_adql_value(value)}")
    return out


def apply_cuts(table, cuts):
    """Boolean mask of rows passing every cut. Masked (null) values fail, as in SQL."""
    keep = np.ones(len(table), dtype=bool)
    for col, op, value in cuts:
        _check_op(op)
        passed = _NUMPY_OPS[op](np.ma.asarray(table[col]), value)
        keep &= np.ma.filled(passed, False)
    return keep


def _unique(seq):
    return list(dict.fromkeys(seq))


def _add_magnitudes(table, mag_to_flux_cols):
    """Add `<name>Mag` columns computed from nJy `<name>Flux` columns, in place.

    Matches the TAP/HATS dp2.Object magnitudes (scisql_nanojanskyToAbMag): AB magnitude, and
    null (masked) where the flux is null or not positive.
    """
    for mag_col, flux_col in mag_to_flux_cols.items():
        flux = np.ma.asarray(table[flux_col], dtype=float)
        bad = np.ma.getmaskarray(flux) | ~(np.ma.filled(flux, 0.0) > 0)
        mag = np.full(len(flux), np.nan)
        mag[~bad] = (np.ma.filled(flux, 1.0)[~bad] * u.nJy).to(u.ABmag).value
        table[mag_col] = MaskedColumn(mag, mask=bad)


# --------------------------------------------------------------------------------------------
# Sky regions: {"ra": (lo, hi), "dec": (lo, hi)} in degrees, or None for the whole sky.
# RA bounds may be negative or exceed 360 -- they are wrapped into the 0-360 convention.
# --------------------------------------------------------------------------------------------

def ra_predicate(ra_range, col="ra"):
    """ADQL predicate for an RA range, handling the wrap through 0/360.

    ra is 0-360, so a range like (-60, 30) must become (ra >= 300 OR ra < 30). Writing
    `ra BETWEEN -60 AND 30` instead returns nothing at all, silently.
    """
    if ra_range is None:
        return None
    lo, hi = ra_range
    if (hi - lo) >= 360.0:
        return None                                  # full circle, no cut
    lo, hi = lo % 360.0, hi % 360.0
    if np.isclose(lo, hi):
        print("WARNING: RA range has zero width after wrapping; no RA cut applied")
        return None
    if lo < hi:
        return f"{col} >= {lo} AND {col} < {hi}"
    return f"({col} >= {lo} OR {col} < {hi})"        # wraps through 0


def dec_predicate(dec_range, col="dec"):
    if dec_range is None:
        return None
    lo, hi = max(dec_range[0], -90.0), min(dec_range[1], 90.0)
    if lo >= hi:
        raise ValueError(f"empty declination range: {dec_range}")
    return f"{col} >= {lo} AND {col} < {hi}"


def region_tag(region):
    if not region:
        return "allsky"
    parts = []
    if region.get("ra"):
        parts.append("ra{:+.0f}{:+.0f}".format(*region["ra"]))
    if region.get("dec"):
        parts.append("dec{:+.0f}{:+.0f}".format(*region["dec"]))
    return "_".join(parts) or "allsky"


def in_region(ra, dec, region):
    """Client-side RA/Dec box membership check (same semantics as the ADQL predicates)."""
    ra = np.atleast_1d(np.asarray(ra, dtype=float)) % 360.0
    keep = np.ones(len(ra), dtype=bool)
    if not region:
        return keep
    if region.get("ra") is not None and (region["ra"][1] - region["ra"][0]) < 360.0:
        lo, hi = region["ra"][0] % 360.0, region["ra"][1] % 360.0
        keep &= (ra >= lo) & (ra < hi) if lo < hi else ((ra >= lo) | (ra < hi))
    if region.get("dec") is not None:
        dec = np.atleast_1d(np.asarray(dec, dtype=float))
        keep &= (dec >= region["dec"][0]) & (dec < region["dec"][1])
    return keep


def center_in_region(ra, dec, region):
    """Scalar version of in_region, for a single (e.g. tract-center) position."""
    return bool(in_region(ra, dec, region)[0])


def region_to_sphgeom(region):
    """RA/Dec box -> lsst.sphgeom.Box (handles the RA wrap). Needs the LSST stack."""
    from lsst import sphgeom

    ra_range = region.get("ra") if region else None
    dec_range = region.get("dec") if region else None
    if ra_range is None or (ra_range[1] - ra_range[0]) >= 360.0:
        lon = sphgeom.NormalizedAngleInterval.full()
    else:
        # a > b gives an interval that wraps through 0
        lon = sphgeom.NormalizedAngleInterval.fromDegrees(ra_range[0] % 360.0, ra_range[1] % 360.0)
    if dec_range is None:
        lat = sphgeom.AngleInterval.fromDegrees(-90.0, 90.0)
    else:
        lat = sphgeom.AngleInterval.fromDegrees(max(dec_range[0], -90.0), min(dec_range[1], 90.0))
    return sphgeom.Box(lon, lat)


# --------------------------------------------------------------------------------------------
# Client
# --------------------------------------------------------------------------------------------

class DP2Client:
    """Backend-independent access to the DP2 ShearObject and Object catalogs.

    Parameters
    ----------
    backend : "butler", "tap", or None to pick automatically (see `default_backend`).
    repo, collections : Butler repository label/path and collection(s).
    skymap : skymap name used for Butler tract data IDs.
    """

    def __init__(self, backend=None, repo="dp2", collections="dp2", skymap=SKYMAP):
        self.backend = backend or default_backend()
        if self.backend not in ("butler", "tap"):
            raise ValueError(f"unknown backend {self.backend!r}; use 'butler' or 'tap'")
        self.repo = repo
        self.collections = collections
        self.skymap_name = skymap
        self._butler = None
        self._tap = None
        self._skymap = None
        self._tracts_with = {}

    def __repr__(self):
        if self.backend == "butler":
            return f"DP2Client(backend='butler', repo={self.repo!r}, collections={self.collections!r})"
        return "DP2Client(backend='tap')"

    # ---- lazy connections ------------------------------------------------------------------

    @property
    def butler(self):
        if self._butler is None:
            if os.environ.get("NERSC_HOST") and os.path.exists(NERSC_REPO_INDEX):
                os.environ.setdefault("DAF_BUTLER_REPOSITORY_INDEX", NERSC_REPO_INDEX)
            from lsst.daf.butler import Butler
            self._butler = Butler(self.repo, collections=self.collections)
        return self._butler

    @property
    def tap(self):
        if self._tap is None:
            from lsst.rsp import RSPDiscovery
            self._tap = RSPDiscovery("dp2").get_tap_client()
            if self._tap is None:
                raise RuntimeError("could not get a TAP client -- the 'tap' backend only works on the RSP")
        return self._tap

    @property
    def skymap(self):
        if self._skymap is None:
            self._skymap = self.butler.get("skyMap", skymap=self.skymap_name)
        return self._skymap

    # ---- TAP helper ------------------------------------------------------------------------

    def run_tap(self, query, maxrec=None):
        """Submit an ADQL query, wait for it, return an astropy Table, and clean up the job."""
        kw = {} if maxrec is None else {"maxrec": maxrec}
        job = self.tap.submit_job(query, **kw)
        job.run()
        job.wait(phases=["COMPLETED", "ERROR", "ABORTED"])
        if job.phase != "COMPLETED":
            job.raise_if_error()
            raise RuntimeError(f"job phase {job.phase}")
        t = job.fetch_result().to_table()
        job.delete()
        return t

    # ---- Butler helpers --------------------------------------------------------------------

    def tracts_with(self, dataset_type):
        """Set of tract ids that have `dataset_type` in the collection (cached)."""
        if dataset_type not in self._tracts_with:
            refs = self.butler.query_datasets(dataset_type, skymap=self.skymap_name, limit=None)
            self._tracts_with[dataset_type] = {int(ref.dataId["tract"]) for ref in refs}
        return self._tracts_with[dataset_type]

    def _butler_read(self, dataset_type, tract, columns):
        """One tract of a parquet-backed table, only `columns`; None if the tract has no data.

        For the Object table, `<name>Mag` columns are derived from `<name>Flux` (see
        `_add_magnitudes`), because the Butler parquet stores only fluxes.
        """
        if tract not in self.tracts_with(dataset_type):
            return None
        derived = {}
        if dataset_type == OBJECT_DATASET:
            derived = {c: c[:-len("Mag")] + "Flux" for c in columns if c.endswith("Mag")}
        load = _unique(derived.get(c, c) for c in columns)
        tab = self.butler.get(dataset_type, tract=tract, skymap=self.skymap_name,
                              parameters={"columns": load}, storageClass="ArrowAstropy")
        _add_magnitudes(tab, derived)
        return tab

    # ---- public API ------------------------------------------------------------------------

    def list_tracts(self, region=None):
        """Sorted tract ids with ShearObject data overlapping `region`.

        TAP: exactly the tracts with at least one ShearObject row inside the box.
        Butler: tracts whose sky polygon overlaps the box -- a superset of the TAP answer at the
        box edges. Pass the same `region` to `get_shear_objects` to drop the extras, which makes
        the end result identical to TAP.
        """
        if self.backend == "tap":
            where = [p for p in (ra_predicate(region.get("ra") if region else None),
                                 dec_predicate(region.get("dec") if region else None)) if p]
            query = "SELECT DISTINCT tract\nFROM dp2.ShearObject"
            if where:
                query += "\nWHERE " + "\n  AND ".join(where)
            tab = self.run_tap(query, maxrec=100_000)
            return sorted(int(t) for t in np.unique(tab["tract"]))

        from lsst import sphgeom

        have = self.tracts_with(SHEAR_DATASET)
        if not region:
            return sorted(have)
        box = region_to_sphgeom(region)
        overlapping = {int(t.tract_id) for t in self.skymap
                       if not (box.relate(t.outer_sky_polygon) & sphgeom.DISJOINT)}
        return sorted(have & overlapping)

    def get_shear_objects(self, tract, columns, cuts=(), region=None, maxrec=None):
        """One tract of dp2.ShearObject (every metaStep), rows passing `cuts`, only `columns`.

        region : Butler only -- return None if no row of the tract (before cuts) lies inside the
            box, mirroring the TAP `list_tracts` definition. Ignored by TAP, whose `list_tracts`
            is already exact.
        maxrec : TAP only -- row limit for the query.

        Returns an astropy Table, or None if the tract has no data (or is outside `region`).
        """
        columns = list(columns)
        if self.backend == "tap":
            where = cuts_to_adql(cuts) + [f"tract = {int(tract)}"]
            query = (f"SELECT {', '.join(columns)}\nFROM dp2.ShearObject\nWHERE "
                     + "\n  AND ".join(where))
            return self.run_tap(query, maxrec=maxrec)

        load = _unique(columns + [c for c, _, _ in cuts] + (["ra", "dec"] if region else []))
        tab = self._butler_read(SHEAR_DATASET, tract, load)
        if tab is None:
            return None
        if region and not in_region(tab["ra"], tab["dec"], region).any():
            return None
        return tab[apply_cuts(tab, cuts)][columns]

    def get_objects(self, tracts, columns, cuts=(), batch_size=50, maxrec=None, verbose=True):
        """dp2.Object rows for `tracts`, passing `cuts`, as {tract: Table}.

        A `tract` column is always included (it is needed to split TAP batches). Tracts with no
        Object data are left out of the dict.

        batch_size, maxrec : TAP only -- tracts per `tract IN (...)` query, and its row limit.
        Butler reads one tract at a time.
        """
        tracts = [int(t) for t in tracts]
        columns = _unique(["tract"] + list(columns))
        by_tract = {}

        if self.backend == "tap":
            for start in range(0, len(tracts), batch_size):
                batch = tracts[start:start + batch_size]
                where = [f"tract IN ({', '.join(str(t) for t in batch)})"] + cuts_to_adql(cuts)
                query = (f"SELECT {', '.join(columns)} FROM dp2.Object WHERE "
                         + " AND ".join(where))
                result = self.run_tap(query, maxrec=maxrec)
                result_tract = np.asarray(result["tract"])
                for t in batch:
                    by_tract[t] = result[result_tract == t]
                if verbose:
                    done = min(start + batch_size, len(tracts))
                    print(f"  {100.0 * done / len(tracts):5.1f}% -- tracts {batch[0]}..{batch[-1]} "
                          f"({len(result):,} Object rows)")
            return by_tract

        load = _unique(columns + [c for c, _, _ in cuts])
        for i, t in enumerate(tracts, start=1):
            tab = self._butler_read(OBJECT_DATASET, t, load)
            if tab is None:
                if verbose:
                    print(f"  tract {t}: no Object data, skipping")
                continue
            by_tract[t] = tab[apply_cuts(tab, cuts)][columns]
            if verbose:
                print(f"  {100.0 * i / len(tracts):5.1f}% -- tract {t} ({len(by_tract[t]):,} Object rows)")
        return by_tract
