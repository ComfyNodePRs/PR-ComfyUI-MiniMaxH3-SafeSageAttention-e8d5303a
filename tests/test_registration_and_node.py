import importlib.util
from pathlib import Path
import subprocess
import sys
from types import ModuleType, SimpleNamespace
import unittest
from unittest import mock

from safe_sageattention import (
    KJ_NODE_ID,
    NODE_ID,
    MiniMaxH3SafeSageAttentionPatch,
    _resolve_kjnodes_runtime,
)


ROOT = Path(__file__).resolve().parents[1]


def load_package():
    spec = importlib.util.spec_from_file_location(
        "minimax_h3_sage_safe_test_package",
        ROOT / "__init__.py",
        submodule_search_locations=[str(ROOT)],
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    try:
        spec.loader.exec_module(module)
    finally:
        sys.modules.pop(spec.name, None)
        sys.modules.pop(f"{spec.name}.safe_sageattention", None)
    return module


class FakeDiffusion:
    def __init__(self, count=3):
        self.blocks = [SimpleNamespace(attn=SimpleNamespace()) for _ in range(count)]


class FakeModel:
    def __init__(self, diffusion=None, *, original=None):
        self.diffusion = diffusion or FakeDiffusion()
        self.patches = {"existing.patch": object()}
        self.original = original

    def clone(self):
        clone = FakeModel(self.diffusion, original=self)
        clone.patches = dict(self.patches)
        return clone

    def get_model_object(self, name):
        if name != "diffusion_model":
            raise KeyError(name)
        return self.diffusion

    def add_object_patch(self, name, value):
        self.patches[name] = value


def fake_kj_module(name="fake_kjnodes_ltxv", archs=None):
    module = ModuleType(name)
    module.torch = object()
    module.mm = object()
    module._ck = object()
    module._MiniMaxH3Model = FakeDiffusion
    module._cuda_archs = ["sm89"] if archs is None else archs
    module.HAS_TRITON = True
    module._per_thread_int8_i64 = lambda *_args, **_kwargs: None
    module.per_channel_fp8 = lambda *_args, **_kwargs: None
    module._qattn_sm89 = object()
    module.sageplus_sm89_available = False
    return module


def fake_nodes_module(kj_module):
    class OriginalKJNode:
        pass

    OriginalKJNode.__module__ = kj_module.__name__
    module = ModuleType("nodes")
    module.NODE_CLASS_MAPPINGS = {KJ_NODE_ID: OriginalKJNode}
    return module, OriginalKJNode


class RegistrationAndNodeTests(unittest.TestCase):
    def test_package_import_registers_only_unique_node_id(self):
        package = load_package()
        self.assertEqual(set(package.NODE_CLASS_MAPPINGS), {NODE_ID})
        self.assertNotEqual(NODE_ID, KJ_NODE_ID)

    def test_package_import_does_not_import_torch(self):
        code = f"""
import importlib.util, pathlib, sys
root = pathlib.Path({str(ROOT)!r})
spec = importlib.util.spec_from_file_location('probe_package', root / '__init__.py', submodule_search_locations=[str(root)])
module = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = module
spec.loader.exec_module(module)
assert 'torch' not in sys.modules
"""
        result = subprocess.run(
            [sys.executable, "-S", "-c", code],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_missing_kjnodes_fails_at_execute_not_import(self):
        nodes_module = ModuleType("nodes")
        nodes_module.NODE_CLASS_MAPPINGS = {}
        with mock.patch.dict(sys.modules, {"nodes": nodes_module}):
            with self.assertRaisesRegex(RuntimeError, "requires ComfyUI-KJNodes"):
                _resolve_kjnodes_runtime()

    def test_non_sm89_is_rejected(self):
        kj = fake_kj_module(archs=["sm86"])
        nodes_module, _ = fake_nodes_module(kj)
        with mock.patch.dict(sys.modules, {"nodes": nodes_module, kj.__name__: kj}):
            with self.assertRaisesRegex(RuntimeError, "supports only.*SM89"):
                _resolve_kjnodes_runtime()

    def test_missing_triton_is_rejected_clearly(self):
        kj = fake_kj_module()
        kj.HAS_TRITON = False
        nodes_module, _ = fake_nodes_module(kj)
        with mock.patch.dict(sys.modules, {"nodes": nodes_module, kj.__name__: kj}):
            with self.assertRaisesRegex(RuntimeError, "HAS_TRITON=False"):
                _resolve_kjnodes_runtime()

    def test_node_patches_only_the_clone_and_preserves_kj_mapping(self):
        kj = fake_kj_module()
        nodes_module, original_kj_class = fake_nodes_module(kj)
        original_mapping = dict(nodes_module.NODE_CLASS_MAPPINGS)
        model = FakeModel()

        with mock.patch.dict(sys.modules, {"nodes": nodes_module, kj.__name__: kj}):
            patched_model = MiniMaxH3SafeSageAttentionPatch().patch(model)[0]

        self.assertIs(patched_model.original, model)
        self.assertEqual(model.patches.keys(), {"existing.patch"})
        expected = {
            "existing.patch",
            "diffusion_model.blocks.0.attn.forward",
            "diffusion_model.blocks.1.attn.forward",
            "diffusion_model.blocks.2.attn.forward",
        }
        self.assertEqual(set(patched_model.patches), expected)
        self.assertEqual(nodes_module.NODE_CLASS_MAPPINGS, original_mapping)
        self.assertIs(nodes_module.NODE_CLASS_MAPPINGS[KJ_NODE_ID], original_kj_class)


if __name__ == "__main__":
    unittest.main()
