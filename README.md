# Stellar Shear Analysis

Analysis code for relation between stellar shear response and PSF error.

| Folder | Platform | Contents |
|---|---|---|
| `simulation/` | Laptop, Stanford Sherlock | Star-grid catalog generation, shear-response (R) calculation, bootstrap fits, plotting |
| `nersc/` | NERSC (and the RSP) | ShearObject notebooks that read DP2 through `common/dp2_access.py`, NERSC scripts and Slurm job files |
| `rsp/` | Rubin Science Platform | RSP-only notebooks (`*-RSP.ipynb`: TAP queries, Firefly image display) |
| `common/` | Mixed | Shared helper code used across platforms: `dp2_access.py` (DP2 ShearObject/Object via Butler or TAP), `shear_tools.py` (matching and response helpers), `star_catalog.py` (TXPipe DP2 star-catalog HDF5 reader) |

## Running the ShearObject notebooks at NERSC

- Use the `desc-stack` Jupyter kernel (install the DESC kernels once with
  `bash /global/common/software/lsst/common/miniconda/kernels/setup.sh`).
- The DP2 Butler registry needs DESC's DP2 database credentials in `~/.lsst/db-auth.yaml`
  (permissions 600); see DESC's DP2 data-access instructions.
- `DP2Client()` picks the Butler at NERSC and TAP on the RSP. Per-tract parquet files go to
  `$SCRATCH/stellar-shear-analysis/shear_objects` at NERSC (`./shear_objects` elsewhere).
- Run `ShearObject_regionExtract.ipynb` first; the response notebooks read its output.

