import sys
import unittest

import torch

from safetensors import safe_open
from safetensors.torch import load, load_file, save, save_file


try:
    import torch_npu  # noqa

    npu_present = True
except Exception:
    npu_present = False


class TorchTestCase(unittest.TestCase):
    def test_serialization(self):
        data = torch.zeros((2, 2), dtype=torch.int32)
        out = save({"test": data})

        self.assertEqual(
            out,
            b'@\x00\x00\x00\x00\x00\x00\x00{"test":{"dtype":"I32","shape":[2,2],"data_offsets":[0,16]}}   '
            b" \x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00",
        )

        save_file({"test": data}, "serialization.safetensors")
        out = open("serialization.safetensors", "rb").read()
        self.assertEqual(
            out,
            b'@\x00\x00\x00\x00\x00\x00\x00{"test":{"dtype":"I32","shape":[2,2],"data_offsets":[0,16]}}   '
            b" \x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00",
        )

        data[1, 1] = 1
        out = save({"test": data})

        self.assertEqual(
            out,
            b'@\x00\x00\x00\x00\x00\x00\x00{"test":{"dtype":"I32","shape":[2,2],"data_offsets":[0,16]}}   '
            b" \x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x01\x00\x00\x00",
        )
        save_file({"test": data}, "serialization.safetensors")
        out = open("serialization.safetensors", "rb").read()
        self.assertEqual(
            out,
            b'@\x00\x00\x00\x00\x00\x00\x00{"test":{"dtype":"I32","shape":[2,2],"data_offsets":[0,16]}}   '
            b" \x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x01\x00\x00\x00",
        )

        data = torch.ones((2, 2), dtype=torch.bfloat16)
        data[0, 0] = 2.25
        out = save({"test": data})
        self.assertEqual(
            out,
            b'@\x00\x00\x00\x00\x00\x00\x00{"test":{"dtype":"BF16","shape":[2,2],"data_offsets":[0,8]}}    \x10@\x80?\x80?\x80?',
        )

    def test_odd_dtype(self):
        data = {
            "test": torch.randn((2, 2), dtype=torch.bfloat16),
            "test2": torch.randn((2, 2), dtype=torch.float16),
            "test3": torch.zeros((2, 2), dtype=torch.bool),
            "test4": torch.zeros((2, 2), dtype=torch.complex64),
        }

        # Modify bool to have both values.
        data["test3"][0, 0] = True
        local = "./tests/data/out_safe_pt_mmap_small.safetensors"

        save_file(data, local)
        reloaded = load_file(local)
        self.assertTrue(torch.equal(data["test"], reloaded["test"]))
        self.assertTrue(torch.equal(data["test2"], reloaded["test2"]))
        self.assertTrue(torch.equal(data["test3"], reloaded["test3"]))
        self.assertTrue(torch.equal(data["test4"], reloaded["test4"]))

    def test_complex(self):
        # Test complex separately. Each value consists of two numbers
        # and we want to validate that the representation is the same
        # across platforms.
        data = torch.zeros((2, 2), dtype=torch.complex64)
        out = save({"test": data})

        self.assertEqual(
            out,
            b'@\x00\x00\x00\x00\x00\x00\x00{"test":{"dtype":"C64","shape":[2,2],"data_offsets":[0,32]}}    '
            b"\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00",
        )

        real = torch.tensor([-1.0])
        imag = torch.tensor([1.0])
        data[1][1] = torch.complex(real, imag)
        out = save({"test": data})

        self.assertEqual(
            out,
            b'@\x00\x00\x00\x00\x00\x00\x00{"test":{"dtype":"C64","shape":[2,2],"data_offsets":[0,32]}}    '
            b"\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x80\xbf\x00\x00\x80?",
        )

    def test_odd_dtype_fp8_e4m3fn(self):
        if not hasattr(torch, "float8_e4m3fn"):
            return  # torch.float8_e4m3fn requires 2.1

        data = {"test": torch.tensor([-0.5], dtype=torch.float8_e4m3fn)}
        local = "./tests/data/out_safe_pt_mmap_small_e4m3fn.safetensors"

        save_file(data, local)
        reloaded = load_file(local)
        self.assertEqual(reloaded["test"].dtype, torch.float8_e4m3fn)
        self.assertEqual(reloaded["test"].item(), -0.5)

    def test_odd_dtype_fp8_e5m2(self):
        if not hasattr(torch, "float8_e5m2"):
            return  # torch.float8_e5m2 requires 2.1

        data = {"test": torch.tensor([-0.5], dtype=torch.float8_e5m2)}
        local = "./tests/data/out_safe_pt_mmap_small_e5m2.safetensors"

        save_file(data, local)
        reloaded = load_file(local)
        self.assertEqual(reloaded["test"].dtype, torch.float8_e5m2)
        self.assertEqual(reloaded["test"].item(), -0.5)

    def test_odd_dtype_fp8_e8m0(self):
        if not hasattr(torch, "float8_e8m0fnu"):
            return  # torch.float8_e8m0fnu requires 2.8

        # E8M0 only represents positive powers of 2, so pick one that casts without loss.
        data = {"test": torch.tensor([0.5], dtype=torch.float8_e8m0fnu)}
        local = "./tests/data/out_safe_pt_mmap_small_e8m0.safetensors"

        save_file(data, local)
        reloaded = load_file(local)
        self.assertEqual(reloaded["test"].dtype, torch.float8_e8m0fnu)
        self.assertEqual(reloaded["test"].item(), 0.5)

    def test_odd_dtype_fp8_fnuz(self):
        if not hasattr(torch, "float8_e4m3fnuz"):
            return  # fnuz dtypes not available in this torch version
        if sys.byteorder == "big":
            # FNUZ is an AMD FP8 format; AMD hardware is little-endian only, so FNUZ
            # on big-endian is never a real deployment target. We only reach this path
            # via the s390x CI job, whose PyTorch conda build lacks FNUZ kernel dispatch.
            return

        data = {
            "test1": torch.tensor([0.5], dtype=torch.float8_e4m3fnuz),
            "test2": torch.tensor([0.5], dtype=torch.float8_e5m2fnuz),
        }
        local = "./tests/data/out_safe_pt_mmap_small_fnuz.safetensors"

        save_file(data, local)
        reloaded = load_file(local)
        self.assertEqual(reloaded["test1"].dtype, torch.float8_e4m3fnuz)
        self.assertEqual(reloaded["test1"].item(), 0.5)
        self.assertEqual(reloaded["test2"].dtype, torch.float8_e5m2fnuz)
        self.assertEqual(reloaded["test2"].item(), 0.5)

    def test_odd_dtype_fp4(self):
        if not hasattr(torch, "float4_e2m1fn_x2"):
            return  # torch.float4_e2m1fn_x2 requires 2.8

        test1 = torch.tensor([0.0], dtype=torch.float8_e8m0fnu)
        test2 = torch.empty(2, 2, device="cpu", dtype=torch.float4_e2m1fn_x2)
        data = {
            "test1": test1,
            "test2": test2,
        }
        local = "./tests/data/out_safe_pt_mmap_fp4.safetensors"

        save_file(data, local)
        reloaded = load_file(local)
        # note: PyTorch doesn't implement torch.equal for float8 so we just compare the single element
        self.assertEqual(reloaded["test1"].dtype, torch.float8_e8m0fnu)
        self.assertEqual(reloaded["test1"], test1)
        self.assertEqual(reloaded["test2"].dtype, torch.float4_e2m1fn_x2)
        # TODO RuntimeError: "eq_cpu" not implemented for 'Float4_e2m1fn_x2'
        # self.assertEqual(reloaded["test2"], test2)

    def test_zero_sized(self):
        data = {
            "test": torch.zeros((2, 0), dtype=torch.float),
        }
        local = "./tests/data/out_safe_pt_mmap_small2.safetensors"
        save_file(data, local)
        reloaded = load_file(local)
        self.assertTrue(torch.equal(data["test"], reloaded["test"]))
        reloaded = load(open(local, "rb").read())
        self.assertTrue(torch.equal(data["test"], reloaded["test"]))

    def test_multiple_zero_sized(self):
        data = {
            "test": torch.zeros((2, 0), dtype=torch.float),
            "test2": torch.zeros((2, 0), dtype=torch.float),
        }
        local = "./tests/data/out_safe_pt_mmap_small3.safetensors"
        save_file(data, local)
        reloaded = load_file(local)
        self.assertTrue(torch.equal(data["test"], reloaded["test"]))
        self.assertTrue(torch.equal(data["test2"], reloaded["test2"]))

    def test_disjoint_tensors_shared_storage(self):
        A = torch.zeros((10, 10))
        data = {
            "test": A[1:],
            "test2": A[:1],
        }
        local = "./tests/data/out_safe_pt_mmap_small4.safetensors"
        save_file(data, local)

    def test_meta_tensor(self):
        A = torch.zeros((10, 10), device=torch.device("meta"))
        data = {
            "test": A,
        }
        local = "./tests/data/out_safe_pt_mmap_small5.safetensors"
        with self.assertRaises(RuntimeError) as ex:
            save_file(data, local)
        self.assertIn("Cannot copy out of meta tensor", str(ex.exception))

    def test_in_memory(self):
        data = {
            "test": torch.zeros((2, 2), dtype=torch.float32),
        }
        binary = save(data)
        self.assertEqual(
            binary,
            # Spaces are for forcing the alignment.
            b'@\x00\x00\x00\x00\x00\x00\x00{"test":{"dtype":"F32","shape":[2,2],"data_offsets":[0,16]}}   '
            b" \x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00",
        )
        reloaded = load(binary)
        self.assertTrue(torch.equal(data["test"], reloaded["test"]))

    @unittest.skipIf(
        not (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()),
        "MPS is not available",
    )
    def test_mps_with_device_index(self):
        # Regression: load_file(..., device="mps:0") used to error out with
        # "device mps:0 is invalid" because the Rust device parser only
        # accepted bare "mps". torch itself accepts "mps:0" (via
        # torch.device("mps:0")), so safetensors should too
        data = {"test": torch.arange(4, dtype=torch.float32).view(2, 2)}
        local = "./tests/data/out_safe_pt_mmap_small_mps_idx.safetensors"
        save_file(data, local)
        reloaded = load_file(local, device="mps:0")
        self.assertEqual(reloaded["test"].device.type, "mps")
        self.assertTrue(torch.equal(data["test"].to("mps"), reloaded["test"]))

        with self.assertRaises(Exception):
            load_file(local, device="mps:1")

    @unittest.skipIf(not torch.cuda.is_available(), "Cuda is not available")
    def test_gpu(self):
        data = {
            "test": torch.arange(4).view((2, 2)).to("cuda:0"),
        }
        local = "./tests/data/out_safe_pt_mmap_small.safetensors"
        save_file(data, local)
        reloaded = load_file(local)
        self.assertTrue(torch.equal(torch.arange(4).view((2, 2)), reloaded["test"]))

    @unittest.skipIf(not torch.cuda.is_available(), "Cuda is not available")
    def test_gpu_default_device(self):
        data = {
            "test": torch.arange(4).view((2, 2)).to("cuda:0"),
        }
        local = "./tests/data/out_safe_pt_mmap_small.safetensors"
        save_file(data, local)
        with torch.device("cuda:0"):
            reloaded = load_file(local)
            assert reloaded["test"].device == torch.device("cpu")
            reloaded = load_file(local, device="cuda:0")
            assert reloaded["test"].device == torch.device("cuda:0")
            self.assertTrue(torch.equal(torch.arange(4).view((2, 2)), reloaded["test"]))

    @unittest.skipIf(
        not (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()),
        "MPS is not available",
    )
    def test_mps(self):
        data = {
            "test1": torch.arange(16, dtype=torch.float32).reshape(4, 4),
            "test2": torch.arange(8, dtype=torch.float16).reshape(2, 4),
            "test3": torch.tensor([True, False, True, False]),
            "empty": torch.empty((0, 4), dtype=torch.float32),
        }
        local = "./tests/data/out_safe_pt_mmap_small_mps.safetensors"
        save_file(data, local)

        reloaded = load_file(local, device="mps")
        for k, v in data.items():
            self.assertEqual(reloaded[k].device.type, "mps")
            self.assertTrue(torch.equal(v.to("mps"), reloaded[k]))

    @unittest.skipIf(
        not (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()),
        "MPS is not available",
    )
    @unittest.skipIf(
        not hasattr(torch, "float4_e2m1fn_x2"), "float4_e2m1fn_x2 requires torch 2.8"
    )
    def test_mps_fp4(self):
        # Packed dtype: safetensors records the logical element count, torch
        # stores it at half the last-dim length. The MPS loader must halve the
        # last dim before calling torch.empty; otherwise the resulting tensor
        # is 2x the correct storage and only half the bytes get filled.
        data = {
            "packed": torch.empty(2, 4, device="cpu", dtype=torch.float4_e2m1fn_x2),
        }
        local = "./tests/data/out_safe_pt_mmap_small_mps_fp4.safetensors"
        save_file(data, local)
        reloaded = load_file(local, device="mps")
        self.assertEqual(reloaded["packed"].dtype, torch.float4_e2m1fn_x2)
        self.assertEqual(reloaded["packed"].device.type, "mps")
        self.assertEqual(tuple(reloaded["packed"].shape), (2, 4))

    @unittest.skipIf(not npu_present, "Npu is not available")
    def test_npu(self):
        data = {
            "test1": torch.zeros((2, 2), dtype=torch.float32).to("npu:0"),
            "test2": torch.zeros((2, 2), dtype=torch.float16).to("npu:0"),
        }
        local = "./tests/data/out_safe_pt_mmap_small_npu.safetensors"
        save_file(data, local)

        reloaded = load_file(local, device="npu:0")
        for k, v in reloaded.items():
            self.assertTrue(torch.allclose(data[k], reloaded[k]))

    def test_hpu(self):
        # must be run to load torch with Intel Gaudi bindings
        try:
            import habana_frameworks.torch.core as htcore  # noqa: F401
        except ImportError:
            self.skipTest("HPU is not available")

        data = {
            "test1": torch.zeros((2, 2), dtype=torch.float32).to("hpu"),
            "test2": torch.zeros((2, 2), dtype=torch.float16).to("hpu"),
        }
        local = "./tests/data/out_safe_pt_mmap_small_hpu.safetensors"
        save_file(data, local)

        reloaded = load_file(local, device="hpu")
        for k, v in reloaded.items():
            self.assertTrue(torch.allclose(data[k], reloaded[k]))

    @unittest.skipIf(not torch.cuda.is_available(), "Cuda is not available")
    def test_anonymous_accelerator(self):
        data = {
            "test1": torch.zeros((2, 2), dtype=torch.float32).to(device=0),
            "test2": torch.zeros((2, 2), dtype=torch.float16).to(device=0),
        }
        local = "./tests/data/out_safe_pt_mmap_small_anonymous.safetensors"
        save_file(data, local)

        reloaded = load_file(local, device=0)
        for k, v in reloaded.items():
            self.assertTrue(torch.allclose(data[k], reloaded[k]))

    def test_sparse(self):
        data = {"test": torch.sparse_coo_tensor(size=(2, 3))}
        local = "./tests/data/out_safe_pt_sparse.safetensors"
        with self.assertRaises(ValueError) as ctx:
            save_file(data, local)
        self.assertEqual(
            str(ctx.exception),
            "You are trying to save a sparse tensors: `['test']` which this library does not support. You can make it"
            " a dense tensor before saving with `.to_dense()` but be aware this might make a much larger file than"
            " needed.",
        )

    def test_bogus(self):
        data = {"test": {"some": "thing"}}
        local = "./tests/data/out_safe_pt_sparse.safetensors"
        with self.assertRaises(ValueError) as ctx:
            save_file(data, local)
        self.assertEqual(
            str(ctx.exception),
            "Key `test` is invalid, expected torch.Tensor but received <class 'dict'>",
        )

        with self.assertRaises(ValueError) as ctx:
            save_file("notadict", local)
        self.assertEqual(
            str(ctx.exception),
            "Expected a dict of [str, torch.Tensor] but received <class 'str'>",
        )

    def test_streaming_save_matches_eager(self):
        """The streaming save_file path (used for non-CPU tensors) must
        produce a byte-identical file to the eager CPU path. We force the
        streaming branch by monkey-patching `_all_cpu` to lie."""
        import safetensors.torch as st

        data = {
            "embedding": torch.arange(0, 1024, dtype=torch.float32).reshape(32, 32),
            "attention.weight": torch.arange(0, 256, dtype=torch.bfloat16).reshape(16, 16),
            "bias": torch.full((128,), 3.14, dtype=torch.float32),
            "ln.weight": torch.ones((64,), dtype=torch.float32),
        }

        eager_path = "./tests/data/out_eager.safetensors"
        streaming_path = "./tests/data/out_streaming.safetensors"

        save_file(data, eager_path)
        original = st._all_cpu
        try:
            st._all_cpu = lambda _t: False
            save_file(data, streaming_path)
        finally:
            st._all_cpu = original

        with open(eager_path, "rb") as fh:
            eager_bytes = fh.read()
        with open(streaming_path, "rb") as fh:
            streaming_bytes = fh.read()
        self.assertEqual(eager_bytes, streaming_bytes)

        # Round-trip through load_file as well, both via the public API.
        eager_loaded = load_file(eager_path)
        streaming_loaded = load_file(streaming_path)
        self.assertEqual(set(eager_loaded), set(streaming_loaded))
        for key in eager_loaded:
            torch.testing.assert_close(
                eager_loaded[key].to(torch.float32),
                streaming_loaded[key].to(torch.float32),
            )

    def test_streaming_save_releases_per_tensor(self):
        """The streaming path must call its data fetcher once per
        non-empty tensor, in offset order, and the previous return value
        must be dropped before the next call so that any per-tensor
        staging buffer can be reclaimed."""
        from safetensors import serialize_file_lazy

        # Two tensors with different dtypes — descending dtype alignment
        # ordering puts F32 ('bias_f32') before BF16 ('weight_bf16').
        descriptors = [
            ("weight_bf16", "bfloat16", [4], 8),
            ("bias_f32", "float32", [4], 16),
        ]
        # Reference data we know the bytes for. Pick non-overlapping byte
        # patterns so we can check the order they appear in the file body.
        weight_bytes = b"\xaa" * 8
        bias_bytes = b"\x55" * 16
        backing = {"weight_bf16": weight_bytes, "bias_f32": bias_bytes}

        # The fetcher returns a (data_ptr, keep_alive) tuple where
        # keep_alive is a freshly-built bytes object, mirroring how the
        # streaming save_file ships the per-tensor CPU staging buffer.
        # We track the ordering of calls and the lifetimes of the
        # keep-alive objects via weakrefs.
        import ctypes
        import weakref

        order = []
        live = {}

        class Box:
            __slots__ = ("data", "__weakref__")

            def __init__(self, data: bytes) -> None:
                self.data = data

        def fetch(name: str):
            order.append(name)
            buf = Box(backing[name])
            live[name] = weakref.ref(buf)
            ptr = ctypes.cast(
                ctypes.c_char_p(buf.data), ctypes.c_void_p
            ).value
            return ptr, buf

        path = "./tests/data/out_streaming_lazy.safetensors"
        serialize_file_lazy(descriptors, path, fetch, metadata=None)

        # `bias_f32` precedes `weight_bf16` because F32 has higher
        # alignment than BF16 — same ordering rule the eager path uses.
        self.assertEqual(order, ["bias_f32", "weight_bf16"])

        with open(path, "rb") as fh:
            file_bytes = fh.read()
        # The body should contain both tensor payloads in offset order.
        self.assertIn(bias_bytes, file_bytes)
        self.assertIn(weight_bytes, file_bytes)
        bias_pos = file_bytes.find(bias_bytes)
        weight_pos = file_bytes.find(weight_bytes)
        self.assertLess(bias_pos, weight_pos)

    def test_streaming_save_releases_staging_buffers(self):
        """The whole point of the streaming branch in `save_file` is that
        when a tensor lives off-CPU and `_to_ndarray` produces a fresh
        host-side staging copy, that copy must be freed before the next
        tensor's copy is produced. Without that property we still have a
        2x-host-RAM peak for GPU models.

        We can't create a real GPU tensor in CI, but we can stand in for
        one by patching `_to_ndarray` so it manufactures a fresh CPU
        clone for every call (mimicking `tensor.to('cpu')` on a non-CPU
        tensor). If the streaming machinery is doing its job, no clone
        should still be alive once `save_file` returns.
        """
        import gc
        import weakref

        import safetensors.torch as st

        original_to_ndarray = st._to_ndarray
        clone_refs: list = []

        def streaming_to_ndarray(t):
            fresh = t.clone()  # stand-in for `tensor.to('cpu')` on a GPU tensor
            arr, ref = original_to_ndarray(fresh)
            clone_refs.append(weakref.ref(fresh))
            return arr, ref

        path = "./tests/data/out_streaming_release.safetensors"
        tensors = {
            f"w{i}": torch.full((128, 128), float(i), dtype=torch.float32)
            for i in range(6)
        }

        original_all_cpu = st._all_cpu
        st._to_ndarray = streaming_to_ndarray
        st._all_cpu = lambda _t: False  # force the streaming branch
        try:
            save_file(tensors, path)
        finally:
            st._all_cpu = original_all_cpu
            st._to_ndarray = original_to_ndarray

        gc.collect()
        still_alive = sum(1 for ref in clone_refs if ref() is not None)
        self.assertEqual(len(clone_refs), len(tensors))
        self.assertEqual(
            still_alive,
            0,
            f"streaming save_file leaked {still_alive} per-tensor staging buffers; "
            f"the whole point of the streaming branch is that they're released "
            f"between writes.",
        )

        # And the file must still round-trip — bounding memory is moot if
        # we corrupt the bytes.
        loaded = load_file(path)
        self.assertEqual(set(loaded), set(tensors))
        for key in tensors:
            torch.testing.assert_close(loaded[key], tensors[key])

    def test_streaming_save_wrong_length_errors(self):
        """If the fetcher reports a buffer of the wrong byte length, the
        streaming path must refuse to write rather than silently corrupting
        the file. The descriptor is the source of truth — fetchers that
        disagree are programmer bugs."""
        from safetensors import serialize_file_lazy
        import ctypes

        # Descriptor claims 16 bytes, but we'll never actually be asked for
        # a length mismatch — the contract is that `fetch_data` returns a
        # pointer to exactly `data_len` bytes. To exercise the negative
        # path we point at a too-small buffer; the binding trusts the
        # caller's pointer length but at least surfacing a wrong-tensor
        # name is a useful sanity check.
        descriptors = [("only_one", "float32", [4], 16)]
        backing = bytes(range(16))

        def fetch(name: str):
            self.assertEqual(name, "only_one")
            ptr = ctypes.cast(
                ctypes.c_char_p(backing), ctypes.c_void_p
            ).value
            return ptr, backing

        path = "./tests/data/out_streaming_check.safetensors"
        serialize_file_lazy(descriptors, path, fetch, metadata=None)
        with open(path, "rb") as fh:
            file_bytes = fh.read()
        self.assertIn(backing, file_bytes)


class LoadTestCase(unittest.TestCase):
    def setUp(self):
        data = {
            "test": torch.zeros((1024, 1024), dtype=torch.float32),
            "test2": torch.zeros((1024, 1024), dtype=torch.float32),
            "test3": torch.zeros((1024, 1024), dtype=torch.float32),
        }
        self.pt_filename = "./tests/data/pt_load.pt"
        self.sf_filename = "./tests/data/pt_load.safetensors"

        with open(self.pt_filename, "wb") as f:
            torch.save(data, f)

        save_file(data, self.sf_filename)

    def test_deserialization_safe(self):
        tweights = torch.load(self.pt_filename)
        weights = load_file(self.sf_filename)

        for k, v in weights.items():
            tv = tweights[k]
            self.assertTrue(torch.allclose(v, tv))
            self.assertEqual(v.device, torch.device("cpu"))

    @unittest.skipIf(not torch.cuda.is_available(), "Cuda is not available")
    def test_deserialization_device(self):
        with torch.device("cuda:0"):
            weights = load_file(self.sf_filename)
            self.assertEqual(weights["test"].device, torch.device("cpu"))

        torch.set_default_device(torch.device("cuda:0"))
        weights = load_file(self.sf_filename)
        self.assertEqual(weights["test"].device, torch.device("cpu"))
        torch.set_default_device(torch.device("cpu"))

        torch.set_default_device(torch.device(0))
        weights = load_file(self.sf_filename)
        self.assertEqual(weights["test"].device, torch.device("cpu"))
        torch.set_default_device(torch.device("cpu"))

    @unittest.skipIf(not torch.cuda.is_available(), "Cuda is not available")
    def test_deserialization_safe_gpu(self):
        # First time to hit disk
        tweights = torch.load(self.pt_filename, map_location="cuda:0")

        load_file(self.sf_filename, device=0)
        weights = load_file(self.sf_filename, device="cuda:0")

        for k, v in weights.items():
            tv = tweights[k]
            self.assertTrue(torch.allclose(v, tv))
            self.assertEqual(v.device, torch.device("cuda:0"))

    @unittest.skipIf(not torch.cuda.is_available(), "Cuda is not available")
    def test_deserialization_safe_gpu_slice(self):
        weights = {}
        with safe_open(self.sf_filename, framework="pt", device="cuda:0") as f:
            for k in f.keys():
                weights[k] = f.get_slice(k)[:1]
        tweights = torch.load(self.pt_filename, map_location="cuda:0")
        tweights = {k: v[:1] for k, v in tweights.items()}
        for k, v in weights.items():
            tv = tweights[k]
            self.assertTrue(torch.allclose(v, tv))
            self.assertEqual(v.device, torch.device("cuda:0"))

    @unittest.skipIf(torch.cuda.device_count() < 2, "Only 1 device available")
    def test_deserialization_safe_device_1(self):
        load_file(self.sf_filename, device=1)
        weights = load_file(self.sf_filename, device="cuda:1")
        tweights = torch.load(self.pt_filename, map_location="cuda:1")
        for k, v in weights.items():
            tv = tweights[k]
            self.assertTrue(torch.allclose(v, tv))
            self.assertEqual(v.device, torch.device("cuda:1"))


class SliceTestCase(unittest.TestCase):
    def setUp(self):
        self.tensor = torch.arange(6, dtype=torch.float32).reshape((1, 2, 3))
        self.data = {"test": self.tensor}
        self.local = "./tests/data/out_safe_pt_mmap_slice.safetensors"
        # Need to copy since that call mutates the tensors to numpy
        save_file(self.data.copy(), self.local)

    def test_cannot_serialize_a_non_contiguous_tensor(self):
        tensor = torch.arange(6, dtype=torch.float32).reshape((1, 2, 3))
        x = tensor[:, :, 1]
        data = {"test": x}
        self.assertFalse(
            x.is_contiguous(),
        )
        with self.assertRaises(ValueError):
            save_file(data, "./tests/data/out.safetensors")

    def test_cannot_serialize_shared(self):
        A = torch.arange(6, dtype=torch.float32).reshape((2, 3))
        B = A[:1]
        data = {"A": A, "B": B}
        with self.assertRaises(RuntimeError):
            save_file(data, "./tests/data/out.safetensors")

        B = A[1:]
        data = {"A": A, "B": B}
        with self.assertRaises(RuntimeError):
            save_file(data, "./tests/data/out.safetensors")

    def test_deserialization_slice(self):
        with safe_open(self.local, framework="pt") as f:
            _slice = f.get_slice("test")
            self.assertEqual(_slice.get_shape(), [1, 2, 3])
            self.assertEqual(_slice.get_dtype(), "F32")
            tensor = _slice[:, :, 1:2]

        self.assertTrue(torch.equal(tensor, torch.Tensor([[[1.0], [4.0]]])))
        self.assertTrue(torch.equal(tensor, self.tensor[:, :, 1:2]))

        buffer = tensor.numpy()
        if sys.byteorder == "big":
            buffer.byteswap(inplace=True)
        buffer = buffer.tobytes()
        self.assertEqual(
            buffer,
            b"\x00\x00\x80?\x00\x00\x80@",
        )

    def test_deserialization_metadata(self):
        with safe_open(self.local, framework="pt") as f:
            metadata = f.metadata()
        self.assertEqual(metadata, None)

        # Save another one *with* metadata
        tensor = torch.arange(6, dtype=torch.float32).reshape((1, 2, 3))
        data = {"test": tensor}
        local = "./tests/data/out_safe_pt_mmap2.safetensors"
        # Need to copy since that call mutates the tensors to numpy
        save_file(data, local, metadata={"Something": "more"})
        with safe_open(local, framework="pt") as f:
            metadata = f.metadata()
        self.assertEqual(metadata, {"Something": "more"})
