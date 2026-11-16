"""Small real-GPU kernel checks; never fold proteins on the login node."""
import json
import os
from pathlib import Path
import torch


def identity_rotary_tables(q):
    """FlashAttention requires trig tables to match the input dtype/device."""
    shape = (q.shape[1], q.shape[-1] // 2)
    return (torch.ones(shape, device=q.device, dtype=q.dtype),
            torch.zeros(shape, device=q.device, dtype=q.dtype))


def main():
    assert torch.cuda.is_available(), 'GPU preflight requires CUDA'
    assert torch.cuda.get_device_capability()[0] >= 8
    import xformers.ops as xops
    from flash_attn import flash_attn_func
    from flash_attn.ops.triton.rotary import apply_rotary
    from esm.models.esmc import kernels
    from esm.models.esmfold2.kernels import FusedLNLinearSwiGLU
    assert all((kernels.XFORMERS_INSTALLED,
                kernels.FLASH_ATTN_INSTALLED, kernels.FLASH_ATTN_ROTARY_INSTALLED))
    torch.manual_seed(42)
    with torch.inference_mode():
        q = torch.randn(1, 32, 4, 32, device='cuda', dtype=torch.bfloat16)
        flash = flash_attn_func(q, q, q)
        xformers = xops.memory_efficient_attention(q, q, q)
        torch.testing.assert_close(flash, xformers, atol=.03, rtol=.03)
        cos, sin = identity_rotary_tables(q)
        rotated = apply_rotary(q.clone(), cos, sin)
        torch.testing.assert_close(rotated, q)
        fused = FusedLNLinearSwiGLU(128, 256, device='cuda', dtype=torch.bfloat16).eval()
        assert torch.isfinite(fused(torch.randn(64, 128, device='cuda', dtype=torch.bfloat16))).all()
    torch.cuda.synchronize()
    data = {'status': 'passed', 'gpu': torch.cuda.get_device_name(), 'torch': torch.__version__,
            'checks': ['xformers', 'flash_attention', 'flash_rotary', 'fused_triton'],
            'slurm_job_id': os.environ.get('SLURM_JOB_ID')}
    path = Path(__file__).resolve().parents[2] / 'data/esmfold2/model/optimization_gpu_check.json'
    path.write_text(json.dumps(data, indent=2) + '\n')
    print(json.dumps(data, indent=2))


if __name__ == '__main__':
    main()
