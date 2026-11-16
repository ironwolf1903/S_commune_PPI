"""Run the official vcMSA CLI with cached embeddings on CPU or GPU FAISS.

The published vcMSA CLI accepts ``--cpu_only`` but, at commit
bef34fe085dad28ea5d8743baf02773e0a15f0af, still constructs
``faiss.StandardGpuResources`` unconditionally and ignores the flag when
deciding whether to transfer its index to a GPU.  CPU-only FAISS therefore
fails before alignment begins.  This narrow compatibility launcher preserves
the official CLI and algorithm while making that documented option effective.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import random
import runpy
import sys


def main() -> None:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--vcmsa-entrypoint", required=True)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--gpu-check-only", action="store_true")
    options, vcmsa_arguments = parser.parse_known_args()
    if options.threads < 1:
        parser.error("--threads must be positive")
    entrypoint = Path(options.vcmsa_entrypoint).resolve()
    if not entrypoint.is_file():
        raise FileNotFoundError(f"vcMSA entrypoint does not exist: {entrypoint}")

    os.environ["OMP_NUM_THREADS"] = str(options.threads)
    import faiss
    import numpy as np
    import torch
    import igraph
    faiss.omp_set_num_threads(options.threads)
    torch.set_num_threads(options.threads)
    random.seed(options.seed)
    np.random.seed(options.seed)
    torch.manual_seed(options.seed)
    igraph.set_random_number_generator(random.Random(options.seed))

    # Upstream otherwise sizes its pools from the entire node's CPU count.
    # These graph-processing pools run after FAISS's parallel search phase.
    import vcmsa.vcmsa_utils as utils

    class BudgetedThreadPoolExecutor(ThreadPoolExecutor):
        def __init__(self, max_workers=None, *args, **kwargs):
            super().__init__(min(max_workers or options.threads, options.threads), *args, **kwargs)

    utils.ThreadPoolExecutor = BudgetedThreadPoolExecutor
    print(f"vcMSA CPU budget: FAISS/Torch threads={options.threads}; Python pools <= {options.threads}; seed={options.seed}", flush=True)

    if "--cpu_only" in vcmsa_arguments:
        torch.cuda.is_available = lambda: False
        if not hasattr(faiss, "StandardGpuResources"):
            faiss.StandardGpuResources = lambda: None
    else:
        # Cached alignment needs GPU FAISS, not GPU PyTorch. The upstream CLI
        # incorrectly gates its FAISS transfer on Torch's CUDA build. Bridge
        # only this cached-only process, after a real GPU-index search succeeds.
        if "--emb" not in vcmsa_arguments or "cached-residue-embeddings" not in vcmsa_arguments:
            raise RuntimeError("GPU launcher supports cached embeddings only")
        if not hasattr(faiss, "StandardGpuResources") or faiss.get_num_gpus() < 1:
            raise RuntimeError("GPU requested but GPU FAISS/CUDA device is unavailable; no silent CPU fallback")
        import numpy as np
        resources = faiss.StandardGpuResources()
        resources.setTempMemory(256 * 1024 * 1024)
        index = faiss.index_cpu_to_gpu(resources, 0, faiss.IndexFlatIP(4))
        fixture = np.eye(4, dtype=np.float32)
        index.add(fixture)
        scores, neighbors = index.search(fixture, 1)
        if not np.array_equal(neighbors[:, 0], np.arange(4)) or not np.allclose(scores[:, 0], 1):
            raise RuntimeError("FAISS GPU search failed validation")
        del index
        # Share one bounded scratch allocator across upstream alignment groups.
        faiss.StandardGpuResources = lambda: resources
        torch.cuda.is_available = lambda: True
        print("vcMSA GPU FAISS search verified on visible device 0; scratch <=256 MiB. "
              "Cached arrays only; CPU PyTorch is sufficient.", flush=True)
        if options.gpu_check_only:
            return

    sys.argv = [str(entrypoint), *vcmsa_arguments]
    runpy.run_path(str(entrypoint), run_name="__main__")


if __name__ == "__main__":
    main()
