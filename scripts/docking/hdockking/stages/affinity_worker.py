"""Execute HADDOCK3's prodigyprotein module on an explicitly selected ensemble.

The subprocess boundary isolates HADDOCK's process pools and working-directory changes.
"""
import argparse
import gzip
import importlib.metadata
import shutil
from pathlib import Path

from ..core.common import read_json, write_json


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("request")
    args = parser.parse_args()
    request = read_json(args.request)
    from haddock.libs.libontology import PDBFile
    from haddock.modules.scoring.prodigyprotein import HaddockModule
    out = Path(request["output_dir"])
    inputs, module_dir = out / "inputs", out / "0_prodigyprotein"
    inputs.mkdir(parents=True, exist_ok=True)
    module_dir.mkdir(parents=True, exist_ok=True)
    module = HaddockModule(order=0, path=module_dir)
    mapping = {}
    for i, row in enumerate(request["models"]):
        source = Path(row["model_path"])
        dest = inputs / f"model_{i + 1:05d}.pdb"
        if source.suffix == ".gz":
            with gzip.open(source, "rb") as handle, dest.open("wb") as target:
                shutil.copyfileobj(handle, target)
        else:
            shutil.copyfile(source, dest)
        model = PDBFile(dest.name, path=inputs)
        model.ori_name = source.name
        module.previous_io.add(model, "o")
        mapping[dest.name] = row["model_path"]
    params = dict(request["params"])
    # Store deltaG directly; derive physical pKd consistently in the collector.
    params.update(to_pkd=False, mode="local", ncores=request["ncores"], max_cpus=True, clean=False)
    module.run(**params)
    write_json(out / "model_mapping.json", mapping)
    write_json(out / "versions.json", {name: importlib.metadata.version(name) for name in ["haddock3", "prodigy-prot"]})


if __name__ == "__main__":
    main()
