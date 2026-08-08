#!/usr/bin/env bash
#SBATCH --get-user-env
#SBATCH --clusters=biohpc_gen
#SBATCH --partition=biohpc_gen_normal
#SBATCH --cpus-per-task=1
#SBATCH --time=01:00:00
#SBATCH --mail-type=NONE
#SBATCH --mem-per-cpu=4096mb
#SBATCH -J mat_fasta_rename

set -euo pipefail
source "src/configuration/env.sh"
conda activate base

# User-editable paths and options.
PYTHON_SCRIPT="${PROJECT_ROOT}/src/preprocessing/01_rename/mating_type_fasta_renamer.py"
LOOKUP_TABLE="${PROJECT_ROOT}/data/raw/hd_genes_predicted/Strain_namesample_accession_lookup_table"
OUTPUT_DIR="${PROJECT_ROOT}/data/preprocessing/01_renamed_hd_genes"
FASTA_LIST=""
LOG_DIR="${PROJECT_ROOT}/data/preprocessing/01_renamed_hd_genes"
OVERWRITE=false

# To pass paths directly instead of FASTA_LIST, clear FASTA_LIST and edit this array.
INPUT_FASTAS=("${PROJECT_ROOT}/data/raw/hd_genes_predicted/mat_Aa.faa" "${PROJECT_ROOT}/data/raw/hd_genes_predicted/mat_Ab.faa")

mkdir -p "${OUTPUT_DIR}" "${LOG_DIR}"
timestamp="$(date +%Y%m%d_%H%M%S)"
log_file="${LOG_DIR}/mating_type_fasta_renamer_${timestamp}.log"

command=(python3 "${PYTHON_SCRIPT}" --lookup-table "${LOOKUP_TABLE}" \
  --output-dir "${OUTPUT_DIR}" --write-report)
if [[ "${OVERWRITE}" == "true" ]]; then
  command+=(--overwrite)
fi
if [[ -n "${FASTA_LIST}" ]]; then
  command+=(--fasta-list "${FASTA_LIST}")
else
  for fasta in "${INPUT_FASTAS[@]}"; do
    command+=(--input-fasta "${fasta}")
  done
fi

printf 'Running:'
printf ' %q' "${command[@]}"
printf '\nLog: %s\n' "${log_file}"

# Run directly: bash src/preprocessing/renaming/run_mating_type_fasta_renamer.sh
# Submit to Slurm: sbatch src/preprocessing/renaming/run_mating_type_fasta_renamer.sh
set +e
"${command[@]}" > >(tee "${log_file}") 2>&1
status=$?
set -e
exit "${status}"
