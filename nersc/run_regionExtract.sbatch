#!/bin/bash
#SBATCH --job-name=regionExtract
#SBATCH --account=m1727
#SBATCH --constraint=cpu
#SBATCH --qos=shared
#SBATCH --cpus-per-task=8
#SBATCH --time=03:00:00
#SBATCH --output=slurm-%j.out
#
# Run nersc/ShearObject_regionExtract.ipynb as a batch job (about 10 s per tract via the Butler;
# a ~525-tract region takes ~1.5 h). The notebook is converted to a script at job start, so
# the job always uses the notebook's current parameters (REGION, magnitude/S/N cuts, ...).
# Tracts already written are skipped, so a job that stops part way can simply be resubmitted.
#
# Submit from the repository root or from nersc/:
#     sbatch nersc/run_regionExtract.sbatch
# Optionally override the notebook's REGION without editing it:
#     REGION='{"ra": (-30.0, -20.0), "dec": (-20.0, -10.0)}' sbatch nersc/run_regionExtract.sbatch
# (sbatch passes your environment, including REGION, to the job.)
#
# Needs ~/.lsst/db-auth.yaml (DP2 Butler credentials, permissions 600).

set -euo pipefail

IMAGE=lsstdesc/stack-jupyter:prod

# Find the notebook relative to where the job was submitted (Slurm runs a copy of this script).
SUBMIT_DIR=${SLURM_SUBMIT_DIR:-$PWD}
if [[ -f "$SUBMIT_DIR/nersc/ShearObject_regionExtract.ipynb" ]]; then
    NB_DIR="$SUBMIT_DIR/nersc"
elif [[ -f "$SUBMIT_DIR/ShearObject_regionExtract.ipynb" ]]; then
    NB_DIR="$SUBMIT_DIR"
else
    echo "ERROR: submit from the repository root or nersc/ (no ShearObject_regionExtract.ipynb found from $SUBMIT_DIR)" >&2
    exit 1
fi

if [[ ! -f "$HOME/.lsst/db-auth.yaml" ]]; then
    echo "ERROR: ~/.lsst/db-auth.yaml not found -- the DP2 Butler needs it" >&2
    exit 1
fi

WORK_DIR="$SCRATCH/stellar-shear-analysis/jobs/${SLURM_JOB_ID:-local-$$}"
mkdir -p "$WORK_DIR"
SCRIPT="$WORK_DIR/ShearObject_regionExtract.py"

export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1}
export PYTHONUNBUFFERED=1   # progress lines show up in the log as they happen
export DAF_BUTLER_REPOSITORY_INDEX=/global/cfs/cdirs/lsst/production/gen3/shared/data-repos.yaml

echo "job ${SLURM_JOB_ID:-local} on $(hostname) at $(date)"
echo "notebook: $NB_DIR/ShearObject_regionExtract.ipynb"
echo "script:   $SCRIPT"
[[ -n "${REGION:-}" ]] && echo "REGION override: $REGION"

# Run the notebook's code cells, in order, as one Python script inside the DESC stack image.
# cd into nersc/ so the notebook finds common/ the same way it does in Jupyter.
cd "$NB_DIR"
shifter --image="$IMAGE" bash -c '
    source /opt/lsst/software/stack/loadLSST.bash "" > /dev/null
    setup lsst_distrib
    python - "$0" "$1" <<'"'"'EOF'"'"'
import json, os, re, sys
notebook, script = sys.argv[1], sys.argv[2]
cells = ["".join(c["source"]) for c in json.load(open(notebook))["cells"] if c["cell_type"] == "code"]
code = "\n\n".join(cells)
region = os.environ.get("REGION")
if region:
    code, n = re.subn(r"^REGION = .*$", lambda m: "REGION = " + region, code, flags=re.M)
    assert n == 1, f"expected one REGION line in the notebook, found {n}"
open(script, "w").write(code + "\n")
EOF
    python "$1"
' "$NB_DIR/ShearObject_regionExtract.ipynb" "$SCRIPT"

echo "finished at $(date)"
