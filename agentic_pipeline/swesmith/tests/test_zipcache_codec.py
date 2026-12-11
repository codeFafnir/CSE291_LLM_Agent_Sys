import importlib.util
from pathlib import Path

import torch

MODULE_PATH = (
    Path(__file__).resolve().parents[3]
    / "third_party"
    / "vllm"
    / "vllm"
    / "v1"
    / "core"
    / "sched"
    / "zipcache_codec.py"
)


def load():
    spec = importlib.util.spec_from_file_location("zipcache_codec", MODULE_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


CODEC = load()


def test_roundtrip_stays_inside_quant_error() -> None:
    block = torch.randn(1, 8, 16, 128)
    packed = CODEC.pack(block)
    restored = CODEC.unpack(packed)
    error = (restored - block).abs().max().item()
    bound = float(packed.step_unimportant.max() * packed.channel_scale.max())
    assert error <= bound


def test_constant_row_does_not_raise() -> None:
    block = torch.ones(1, 1, 16, 128)
    restored = CODEC.unpack(CODEC.pack(block))
    assert restored.shape == block.shape
    bound = float(CODEC.pack(block).step_unimportant.max() * CODEC.pack(block).channel_scale.max())
    assert (restored - block).abs().max().item() <= bound


def test_zero_token_roundtrips() -> None:
    block = torch.randn(1, 1, 16, 128)
    block[:, :, 0, :] = 0
    restored = CODEC.unpack(CODEC.pack(block))
    assert restored[:, :, 0, :].abs().max().item() == 0


def test_quantize_gpu_page_skips_a_short_row() -> None:
    row = torch.zeros(10, dtype=torch.int8)
    before = row.clone()
    assert CODEC.quantize_gpu_page(row) is False
    assert torch.equal(row, before)


def test_fp8_regions_leave_the_scale_bytes() -> None:
    page = torch.randint(0, 255, (1, 2, 4, 264), dtype=torch.uint8)
    scales = page[..., 128:132].clone()
    value_scales = page[..., 260:264].clone()
    regions = CODEC.fp8_token_regions(page, 0)
    assert len(regions) == 2
    assert regions[0].shape[-1] == 128
    for region in regions:
        CODEC.quantize_gpu_page(region)
    assert torch.equal(page[..., 128:132], scales)
    assert torch.equal(page[..., 260:264], value_scales)


def test_bad_shape_names_the_shape() -> None:
    try:
        CODEC.pack(torch.randn(2, 3, 4))
    except CODEC.ZipCacheError as exc:
        assert "(2, 3, 4)" in str(exc)
        return
    raise AssertionError("expected ZipCacheError")
