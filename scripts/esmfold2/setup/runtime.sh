# Source from an ESMFold2 entry point with PROJECT_ROOT set.
esmfold2_project_root="$PROJECT_ROOT"
source "$esmfold2_project_root/scripts/configuration/env.sh"
PROJECT_ROOT="$esmfold2_project_root"
unset PYTHONHOME PYTHONPATH
export PYTHONNOUSERSITE=1
ESMFOLD2_PREFIX="$CONDA_ROOT/envs/$ESMFOLD2_ENV"
ESMFOLD2_PYTHON="$ESMFOLD2_PREFIX/bin/python"
export LD_LIBRARY_PATH="$ESMFOLD2_PREFIX/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
if [[ ! -x "$ESMFOLD2_PYTHON" ]]; then
    printf 'ESMFold2 Conda interpreter is missing or not executable: %s\n' "$ESMFOLD2_PYTHON" >&2
    exit 1
fi
