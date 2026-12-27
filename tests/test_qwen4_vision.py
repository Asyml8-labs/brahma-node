# SPDX-License-Identifier: AGPL-3.0-only
"""qwen4_exp's vision tower in the Rust engine (vision.rs) and images in a prompt (M-RoPE positions,
image rows in place of token embeddings), checked against transformers on a tiny random-weight
multimodal model; the engine's preprocessing (image.rs: Engine.image_patches, expand_images) against
the Qwen2-VL image processor. Image chats end to end (markers, the front's token loop, the prefix
cache) are native/dataplane/tests/chatvision.rs."""
import json
import math

import numpy as np
import pytest
import torch

transformers = pytest.importorskip("transformers")
if not hasattr(transformers, "Qwen4ExpConfig"):
    pytest.skip("this transformers has no qwen4_exp (5.27 or later)", allow_module_level=True)
PIL = pytest.importorskip("PIL.Image")

from brahma import kernels  # noqa: E402
from brahma.hfmoe import local_executor  # noqa: E402
pytest.importorskip("brahma_convert")      # the private converter (Asyml8-labs/converter) builds these models
from brahma_convert.hfexport import export_model  # noqa: E402

if kernels.native() is None or not hasattr(kernels.native(), "Engine"):
    pytest.skip("Brahma's Rust kernels are not built", allow_module_level=True)

from brahma.rustforward import RustForward  # noqa: E402
from brahma_convert import hfexport  # noqa: E402

from test_qwen4_exp import _deterministic_reference, _perturb, text_config  # noqa: E402,F401

IMG, VID, VS, VE = 90, 91, 92, 93
TOL = dict(atol=2e-4, rtol=2e-4)
SIZE = {"shortest_edge": 8 * 8, "longest_edge": 48 * 48}


def config(**text):
    return transformers.Qwen4ExpConfig(
        text_config=text_config(**text),
        vision_config=dict(depth=2, hidden_size=32, intermediate_size=48, num_heads=2, out_hidden_size=64,
                           patch_size=4, temporal_patch_size=2, spatial_merge_size=2, num_position_embeddings=16),
        image_token_id=IMG, video_token_id=VID, vision_start_token_id=VS, vision_end_token_id=VE)


@pytest.fixture(scope="module")
def mm():
    cfg = config(rope_parameters={"rope_type": "default", "rope_theta": 10000.0, "partial_rotary_factor": 0.25,
                                  "mrope_section": [2, 1, 1]})
    torch.manual_seed(5)
    model = _perturb(transformers.Qwen4ExpForConditionalGeneration(cfg).eval())
    with torch.no_grad():                                    # random positions matter more than zeros
        model.model.visual.pos_embed.weight.normal_(0, 0.5)
    arch = hfexport.arch_from_config(cfg)
    dense, experts = export_model(model, arch)
    fwd = RustForward(arch, dense, "fp32", threads=2)
    return model, cfg, arch, fwd, local_executor(experts), Proc(fwd)


class Proc:
    """The engine's image preprocessing for the test model (preprocessor_config.json's size)."""

    def __init__(self, fwd):
        self.eng, self.config = fwd.eng, json.dumps({"size": SIZE})

    def image(self, im):
        """A PIL image -> (patches [n, patch_dim] FP32, (t, h, w) patch grid, merged grid)."""
        im = im.convert("RGB")
        raw, grid, cells = self.eng.image_patches(im.tobytes(), im.width, im.height, self.config)
        return np.frombuffer(raw, dtype=np.float32).reshape(math.prod(grid), -1), grid, cells

    def expand(self, ids, cells):
        return self.eng.expand_images(ids, cells)


def prompt_images(fwd, proc, ids, images):
    """Token ids with one placeholder per image -> (expanded ids, forward's images: (row, merged
    grid, embeddings)), the tower run once over all the images (chat/node.rs, Job::images)."""
    pix, grids, cells = zip(*(proc.image(im) for im in images))
    out, rows = proc.expand(ids, list(cells))
    emb = fwd.encode_images(np.concatenate(pix), list(grids))
    parts, i = [], 0
    for r, c in zip(rows, cells):
        n = math.prod(c)
        parts.append((r, c, emb[i:i + n]))
        i += n
    return out, parts


def image(w, h, seed):
    rng = np.random.default_rng(seed)
    return PIL.fromarray(rng.integers(0, 256, (h, w, 3), dtype=np.uint8))


def hf_inputs(proc, ids, images):
    ref = transformers.Qwen2VLImageProcessorPil(patch_size=4, temporal_patch_size=2, merge_size=2, size=SIZE)
    px = ref(images=images, return_tensors="pt")
    cells = [(t, h // 2, w // 2) for t, h, w in px["image_grid_thw"].tolist()]
    full, _ = proc.expand(ids, cells)
    t = torch.tensor([full])
    return dict(input_ids=t, pixel_values=px["pixel_values"], image_grid_thw=px["image_grid_thw"],
                mm_token_type_ids=(t == IMG).int()), px


def test_arch_records_the_tower(mm):
    _, _, arch, fwd, _, _ = mm
    v = arch.vision
    assert (v["depth"], v["hidden"], v["patch"], v["merge"], v["image_token"]) == (2, 32, 4, 2, IMG)
    assert arch.mrope_section == [2, 1, 1] and "vision" in arch.record()


def test_preprocessing_matches_the_qwen2_vl_processor(mm):
    *_, proc = mm
    for w, h, seed in [(40, 24, 0), (17, 33, 1), (200, 120, 2)]:          # kept, rounded, shrunk to the bound
        im = image(w, h, seed)
        got, grid, cells = proc.image(im)
        ref = transformers.Qwen2VLImageProcessorPil(patch_size=4, temporal_patch_size=2, merge_size=2, size=SIZE)
        want = ref(images=[im], return_tensors="pt")
        assert tuple(want["image_grid_thw"][0].tolist()) == grid and cells == (1, grid[1] // 2, grid[2] // 2)
        assert np.allclose(got, want["pixel_values"].numpy(), atol=1e-5)


def test_vision_tower_matches_transformers(mm):
    model, _, _, fwd, _, proc = mm
    ims = [image(40, 24, 3), image(24, 48, 4)]
    pix, grids, _ = zip(*(proc.image(im) for im in ims))
    pix = np.concatenate(pix)
    with torch.no_grad():
        want = model.model.visual(torch.from_numpy(pix), grid_thw=torch.tensor(grids)).pooler_output
    got = fwd.encode_images(pix, list(grids))
    assert got.shape == want.shape and torch.allclose(got, want, **TOL), (got - want).abs().max()


def _ref_steps(model, inputs, steps):
    with torch.no_grad():
        out = model(**inputs, use_cache=True)
        pkv, rows = out.past_key_values, [out.logits[0, -1]]
        for t in steps:
            out = model(input_ids=torch.tensor([[t]]), past_key_values=pkv, use_cache=True)
            pkv = out.past_key_values
            rows.append(out.logits[0, -1])
    return rows


PROMPT = [3, 17, VS, IMG, VE, 42, 8, 91 % 89, 5, 60, 12, 7, 33]
TWO = [3, VS, IMG, VE, 11, 4, VS, IMG, VE, 8, 15, 22]
STEPS = [33, 70, 2, 18, 44]


async def test_image_prompt_and_decode_match_transformers(mm):
    model, _, _, fwd, ex, proc = mm
    ims = [image(40, 24, 7)]
    inputs, _ = hf_inputs(proc, PROMPT, ims)
    ref = _ref_steps(model, inputs, STEPS)
    ids, imgs = prompt_images(fwd, proc, PROMPT, ims)
    assert ids == inputs["input_ids"][0].tolist()
    cache = fwd.new_cache()
    got = [await fwd.forward(ids, cache, ex, images=imgs)]
    for t in STEPS:                                    # decode positions continue past the image's largest
        got.append(await fwd.forward([t], cache, ex))
    for i, (g, r) in enumerate(zip(got, ref)):
        assert torch.allclose(g, r, **TOL), (i, (g - r).abs().max())
    # without the image's positions and rows the answer differs: the test sees them
    plain = await fwd.forward(ids, fwd.new_cache(), ex)
    assert not torch.allclose(plain, ref[0], **TOL)


async def test_two_images_staggered_and_truncated(mm):
    model, _, _, fwd, ex, proc = mm
    ims = [image(16, 24, 8), image(32, 16, 9)]
    inputs, _ = hf_inputs(proc, TWO, ims)
    ref = _ref_steps(model, inputs, STEPS[:2])
    ids, imgs = prompt_images(fwd, proc, TWO, ims)
    cache = fwd.new_cache()
    got = await fwd.forward_staggered(ids, cache, ex, chunk=5, images=imgs)   # cuts never split an image
    assert torch.allclose(got, ref[0], **TOL), (got - ref[0]).abs().max()
    rows = await fwd.decode_rows(STEPS[:2], cache, ex)          # speculation-style pass, then rewind it
    for i in range(2):
        assert torch.allclose(rows[i], ref[i + 1], **TOL), (i, (rows[i] - ref[i + 1]).abs().max())
    cache.truncate(len(ids))                           # positions rewind with the keys and states
    again = await fwd.forward([STEPS[0]], cache, ex)
    assert torch.allclose(again, rows[0], atol=1e-5)


async def test_engine_refuses_bad_images(mm):
    _, _, _, fwd, ex, proc = mm
    ids, imgs = prompt_images(fwd, proc, PROMPT, [image(40, 24, 7)])
    r, g, e = imgs[0]
    with pytest.raises(ValueError, match="image"):
        await fwd.forward(ids, fwd.new_cache(), ex, images=[(r - 1, g, e)])     # rows not image tokens
    with pytest.raises(ValueError, match="fit"):
        await fwd.forward(ids, fwd.new_cache(), ex, images=[(r, g, e[:-1])])    # embeddings short
    with pytest.raises(ValueError, match="placeholder"):
        proc.expand(PROMPT, [])


async def test_streaming_export_writes_the_tower(mm, tmp_path):
    model, cfg, arch, fwd, ex, proc = mm
    from brahma_convert.stream_export import stream_export
    src, out = tmp_path / "src", tmp_path / "out"
    model.save_pretrained(src)
    stream_export(str(src), cfg, hfexport.arch_from_config(cfg), str(out), log=lambda m: None)
    assert (out / "vision.safetensors").exists()
    other = RustForward(hfexport.arch_from_config(cfg), source=str(out), threads=2)
    ims = [image(40, 24, 3)]
    pix, grid, _ = proc.image(ims[0])
    want = fwd.encode_images(pix, [grid])
    got = other.encode_images(pix, [grid])
    assert torch.allclose(got, want, atol=5e-3, rtol=5e-3)     # the file keeps the tower in FP16
