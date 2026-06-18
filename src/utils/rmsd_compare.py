from pymol import cmd
import os

# CHANGE THIS
cif_dir = "data/alpha_fold_comparison/Y1"

# Get all CIF files
cif_files = sorted([
    f for f in os.listdir(cif_dir)
    if f.endswith(".cif")
])

if len(cif_files) < 2:
    raise ValueError("Need at least two CIF files.")

# Load files
models = []
for cif in cif_files:
    obj_name = os.path.splitext(cif)[0]
    cmd.load(os.path.join(cif_dir, cif), obj_name)
    models.append(obj_name)

print(f"Loaded {len(models)} models.")

# Align everything to the first model
reference = models[0]

for model in models[1:]:
    cmd.super(model, reference)

print(f"Aligned all models to {reference}")

# RMSD matrix
print("\nRMSD Matrix (Å)\n")

print("\t" + "\t".join(models))

for m1 in models:
    row = [m1]
    for m2 in models:
        rms = cmd.rms_cur(m1, m2)
        row.append(f"{rms:.2f}")
    print("\t".join(row))