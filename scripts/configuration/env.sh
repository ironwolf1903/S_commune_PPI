#!/usr/bin/env bash

# Shared project and Conda configuration for pipeline wrappers.

export PROJECT_ROOT="/dss/dsslegfs01/pr53da/pr53da-dss-0030/schizophyllum/demir/S_commune_PPI"
export CONDA_ROOT="/dss/dsshome1/04/ra28fib/miniconda3"

export MINIPROT_ENV="miniprot"
export AUGUSTUS_ENV="augustus_env"
export HMMER_ENV="hmmer_env"
export EMBEDDINGS_ENV="embeddings_env"
export EMBEDDINGS_ANALYSIS_ENV="embeddings-analysis"
export TREE_ENV="hd-tree"
export ESMFOLD2_ENV="esmfold2"
export HD_ANNOTATION_ENV="ScPPIenv"
export HD_GENE_PREDICTION_ENV="ScPPIenv"
export HD_REFERENCE_EXPANSION_ENV="hd-reference-expansion-v2"
export ScPPIenv="ScPPIenv"
export AUGUSTUS_CONFIG_PATH="${CONDA_ROOT}/envs/${AUGUSTUS_ENV}/config"

# shellcheck source=/dev/null
source "${CONDA_ROOT}/etc/profile.d/conda.sh"
