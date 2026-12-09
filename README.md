# Stellar Shear Analysis

Analysis code for stellar shear / PSF-error studies, organized by where it runs.

| Folder | Runs on | Contents |
|---|---|---|
| `simulation/` | Laptop, Stanford Sherlock | Star-grid catalog generation, shear-response (R) calculation, bootstrap fits, plotting |
| `nersc/` | NERSC | NERSC scripts and Slurm job files |
| `rsp/` | Rubin Science Platform | RSP notebooks and scripts (LSST Science Pipelines / Butler) |
| `common/` | Anywhere | Shared helper code used by more than one platform (only when needed) |

## Notes

- Plotting scripts save PNGs to the directory you run them from; `*.png` is git-ignored.
- Avoid copying a script into multiple platform folders. Pass platform-specific paths
  as command-line arguments instead, and move shared functions into `common/`.
- Clear notebook outputs before committing `.ipynb` files.
