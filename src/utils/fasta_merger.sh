#!/bin/bash

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(dirname "$(dirname "$SCRIPT_DIR")")"

LIST_FILE="$REPO_ROOT/data/hmms/custom_HMMs/Schizophyllumcommune_HMM_1/seqs/fasta_list.txt"
OUTPUT="$REPO_ROOT/data/hmms/custom_HMMs/Schizophyllumcommune_HMM_1/seqs/HMM_input_seqs.fasta"

mkdir -p "$(dirname "$OUTPUT")"
> "$OUTPUT"

while IFS= read -r fasta || [[ -n "$fasta" ]]; do
    fasta="${fasta//$'\r'/}"

    [[ -z "$fasta" || "$fasta" =~ ^# ]] && continue

    if [[ "$fasta" = /* ]]; then
        FILE="$fasta"
    else
        FILE="$REPO_ROOT/$fasta"
    fi

    if [[ -f "$FILE" ]]; then
        cat "$FILE" >> "$OUTPUT"
        echo "" >> "$OUTPUT"
        echo "Added: $FILE"
    else
        echo "Warning: $FILE not found" >&2
    fi
done < "$LIST_FILE"

echo "Merged FASTA written to $OUTPUT"