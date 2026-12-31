# SPDX-License-Identifier: AGPL-3.0-only
"""What the requirements lock files promise (CONTRIBUTING.md)."""
import json
import re
from pathlib import Path
from urllib.parse import unquote

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _lock_entries(name):
    text = (ROOT / name).read_text()
    return text, {m.group(1): (m.group(2), m.group(3) or "") for m in
                  re.finditer(r"^([a-z0-9_.-]+)==([^\s;]+)(?: ; ([^\\\n]+))?", text, re.M)}


def test_lock_files_keep_gpu_wheels_out():
    for name in ("requirements.lock", "requirements-ci.lock", "requirements-voice.lock"):
        text, e = _lock_entries(name)
        assert "whl/cpu" in text.splitlines()[1], f"{name}: compiled against the PyTorch CPU index"
        assert not [k for k in e if k.startswith(("nvidia-", "cuda-", "triton"))], f"{name}: no CUDA wheels"
        assert re.search(r"^torch==[\d.]+\+cpu ; [^\n]*sys_platform != 'darwin'", text, re.M), f"{name}: CPU torch on Linux"
        for k in ("tokenizers", "pillow", "numpy"):
            assert k in e, (name, k)
    main, voice = _lock_entries("requirements.lock")[1], _lock_entries("requirements-voice.lock")[1]
    assert "espeakng-loader" in voice and "onnxruntime" in voice and "espeakng-loader" not in main, \
        "speech packages are an optional, hash-checked extra"
    assert all(voice[k][0] == v[0] for k, v in main.items() if k in voice), "the voice lock keeps the main lock's versions"


def test_no_lock_brings_back_what_generation_in_python_needed():
    for name in ("requirements.lock", "requirements-ci.lock", "requirements-voice.lock", "requirements-intel-mac.lock",
                 "requirements-intel-mac-voice.lock"):
        back = {"diffusers", "peft", "accelerate", "mlx", "mlx-metal"} & _lock_entries(name)[1].keys()
        assert not back, (name, back)


@pytest.mark.parametrize("name", ["requirements-intel-mac.lock", "requirements-intel-mac-voice.lock"])
def test_intel_mac_locks_take_the_torch_brahma_packs(name):
    """PyPI's last torch for Intel Macs, 2.2.2, has known vulnerabilities (fixed in 2.13 and before)."""
    text, e = _lock_entries(name)
    version = json.loads((ROOT / "scripts" / "intel_mac_torch.json").read_text())["version"]
    torch = re.search(r"^torch @ https://dl\.mybrahma\.com/wheels/torch-(\S+)-cp312-cp312-macosx_12_0_x86_64\.whl \\\n"
                      r"    --hash=sha256:[0-9a-f]{64}\n", text, re.M)
    assert torch and unquote(torch.group(1)) == version and "torch" not in e
    assert tuple(map(int, version.split("+")[0].split("."))) >= (2, 13)
    assert '"torch>=2.13",' in (ROOT / "pyproject.toml").read_text(), "one torch requirement, for every computer"
    assert "setuptools" in e, "install.sh builds Brahma with the lock's setuptools (--no-build-isolation)"
    assert "--only-binary :all:" in text.splitlines()[1]
    assert len(e) == len(re.findall(r"^[a-z0-9_.-]+==\S+ \\\n    --hash=sha256:[0-9a-f]{64}", text, re.M)), "every package is hash-checked"
    sh = (ROOT / "install.sh").read_text()
    assert '= darwin-x86_64 ] && LOCK="$SRC/requirements-intel-mac-voice.lock"' in sh and "platform.machine()" in sh


def test_intel_macs_get_the_voice_and_the_enterprise_build_does_not():
    main, voice = _lock_entries("requirements-intel-mac.lock")[1], _lock_entries("requirements-intel-mac-voice.lock")[1]
    assert voice["onnxruntime"][0] == "1.23.2", "the last one with an Intel Mac wheel"
    assert voice.keys() - main.keys() == {"espeakng-loader", "onnx", "ml-dtypes"}
    assert all(voice[k] == v for k, v in main.items()), "the voice lock keeps the main one's versions"
