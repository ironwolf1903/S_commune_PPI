"""CPU regression checks for the GPU-preflight input preparation."""
import importlib.util
from pathlib import Path
import pytest
import torch

SPEC = importlib.util.spec_from_file_location('optimization_check',
    Path(__file__).resolve().parents[1] / 'scripts/esmfold2/setup/check_optimizations.py')
CHECK = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(CHECK)


@pytest.mark.parametrize('dtype', [torch.bfloat16, torch.float16, torch.float32])
def test_rotary_tables_match_attention_input(dtype):
    q = torch.empty(1, 32, 4, 32, dtype=dtype)
    cos, sin = CHECK.identity_rotary_tables(q)
    assert cos.shape == sin.shape == (32, 16)
    assert cos.dtype == sin.dtype == q.dtype
    assert cos.device == sin.device == q.device
    assert torch.all(cos == 1) and torch.all(sin == 0)
