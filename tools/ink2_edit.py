#!/usr/bin/env python3
"""Convert OpenUncensored's Inkling 2 edit.pt into the safetensors that METALMOE_ABLATE reads for inkling2 models.

edit.pt (a PyTorch zip) holds Q [n_embd, k] and per-layer strengths s_attn [n_layer] for W' = W - s Q Q^T W on each
attention output projection, and s_mlp (must be all zero: expert edits are not supported). Output keys, F32:
layers.<il>.attn_output.B [n_embd, k] and layers.<il>.attn_output.s [1], for the layers with s_attn != 0.
The pickle is read with a restricted unpickler that builds only tensors, so the file cannot run code.
No dependencies. usage: ink2_edit.py edit.pt out.safetensors
"""
import array, json, pickle, struct, sys, zipfile


def load(path):
    z = zipfile.ZipFile(path)
    pkl = next(n for n in z.namelist() if n.endswith("/data.pkl"))
    root = pkl[: -len("data.pkl")]

    class U(pickle.Unpickler):
        def find_class(self, mod, name):
            if (mod, name) == ("torch._utils", "_rebuild_tensor_v2"):
                return lambda st, off, size, stride, *a: (st, off, tuple(size), tuple(stride))
            if (mod, name) == ("collections", "OrderedDict"):
                return dict
            if mod == "torch" and name == "FloatStorage":
                return name
            raise pickle.UnpicklingError(f"refused {mod}.{name}")

        def persistent_load(self, pid):  # ('storage', type, key, location, numel)
            if pid[1] != "FloatStorage":
                raise pickle.UnpicklingError("only float32 tensors")
            return pid[2]

    obj = U(z.open(pkl)).load()

    def tensor(k):
        key, off, size, stride = obj[k]
        a = array.array("f")
        a.frombytes(z.read(root + "data/" + key))
        n = 1
        for d in size:
            n *= d
        if len(size) == 2 and stride != (size[1], 1):
            raise SystemExit(f"{k}: not row-major")
        if sys.byteorder != "little":
            a.byteswap()
        return a[off : off + n], size

    return tensor("Q"), tensor("s_attn"), tensor("s_mlp")


def main():
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    (q, qs), (sa, _), (sm, _) = load(sys.argv[1])
    if len(qs) != 2 or qs[1] > 8:
        raise SystemExit("Q must be [n_embd, k <= 8]")
    if any(x != 0 for x in sm):
        raise SystemExit("s_mlp is not zero: expert edits are not supported")
    hdr, blobs, off = {}, [], 0
    for il, s in enumerate(sa):
        if s == 0:
            continue
        for name, data, shape in (("B", q.tobytes(), list(qs)), ("s", struct.pack("<f", s), [1])):
            hdr[f"layers.{il}.attn_output.{name}"] = {"dtype": "F32", "shape": shape, "data_offsets": [off, off + len(data)]}
            blobs.append(data)
            off += len(data)
    hdr["__metadata__"] = {"description": "inkling2 attention-output ablation: W' = W - s B B^T W"}
    h = json.dumps(hdr, separators=(",", ":")).encode()
    h += b" " * (-len(h) % 8)
    with open(sys.argv[2], "wb") as f:
        f.write(struct.pack("<Q", len(h)) + h + b"".join(blobs))
    print(f"{sum(1 for s in sa if s)} layers, rank {qs[1]}, strengths {sorted(set(x for x in sa if x))}")


if __name__ == "__main__":
    main()
