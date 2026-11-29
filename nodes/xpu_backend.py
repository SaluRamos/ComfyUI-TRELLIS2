"""Intel XPU implementations of the sparse operations used by TRELLIS2."""
import itertools

import torch
import torch.nn.functional as F
import comfy.model_management as mm
from comfy.ops import cast_bias_weight, uncast_bias_weight
from comfy.ops_sparse import disable_weight_init as base_ops, manual_cast as base_cast


def accelerator():
    return torch.xpu if mm.get_torch_device().type == 'xpu' else torch.cuda


def coordinate_index(coords, dimensions):
    coords = coords.long()
    codes = coords[:, 0]
    for axis, size in enumerate(dimensions):
        codes = codes * size + coords[:, axis + 1]
    return codes


def lookup(coords, dimensions, keys, order):
    codes = coordinate_index(coords, dimensions)
    indices = torch.searchsorted(keys, codes).clamp_max(keys.numel() - 1)
    valid = keys[indices] == codes
    for axis, size in enumerate(dimensions):
        valid &= (coords[:, axis + 1] >= 0) & (coords[:, axis + 1] < size)
    return order[indices], valid


class SparseConv3d(torch.nn.Module):
    comfy_cast_weights = False
    weight_function = []
    bias_function = []

    def __init__(self, in_channels, out_channels, kernel_size, stride=1,
                 dilation=1, padding=None, bias=True, indice_key=None,
                 dtype=None, device=None):
        super().__init__()
        if stride != 1 or padding is not None:
            raise ValueError('TRELLIS2 XPU convolutions require submanifold stride=1, padding=None')
        self.kernel_size = (kernel_size,) * 3 if isinstance(kernel_size, int) else tuple(kernel_size)
        self.dilation = (dilation,) * 3 if isinstance(dilation, int) else tuple(dilation)
        # Preserve the flex_gemm checkpoint layout: [Co, Kd, Kh, Kw, Ci].
        self.weight = torch.nn.Parameter(torch.empty(
            (out_channels, *self.kernel_size, in_channels), dtype=dtype, device=device))
        self.bias = torch.nn.Parameter(torch.empty(out_channels, dtype=dtype, device=device)) if bias else None

    def forward(self, x):
        if x.feats.shape[0] == 0:
            return x.replace(x.feats.new_empty((0, self.weight.shape[0])))
        weight, bias, offload = cast_bias_weight(self, x.feats, offloadable=True)
        dimensions = tuple(int(v) for v in x.spatial_shape)
        coords_cpu = x.coords.cpu()
        cache = x.get_spatial_cache('xpu_coordinate_index')
        if cache is None:
            keys, order = coordinate_index(coords_cpu, dimensions).sort()
            cache = (keys, order)
            x.register_spatial_cache('xpu_coordinate_index', cache)
        keys, order = cache
        result = x.feats.new_zeros((x.feats.shape[0], weight.shape[0]))
        # flex_gemm enumerates x/y/z offsets using Kw/Kh/Kd in this order.
        kd, kh, kw = self.kernel_size
        offsets = itertools.product(
            range(-(kw // 2), kw // 2 + 1),
            range(-(kh // 2), kh // 2 + 1),
            range(-(kd // 2), kd // 2 + 1))
        flat_weight = weight.reshape(weight.shape[0], -1, weight.shape[-1])
        for kernel_index, offset in enumerate(offsets):
            delta = coords_cpu.new_tensor([0, *[o * d for o, d in zip(offset, self.dilation)]])
            for start in range(0, len(x.coords), 65536):
                end = min(start + 65536, len(x.coords))
                neighbor, valid = lookup(coords_cpu[start:end] + delta, dimensions, keys, order)
                neighbor, valid = neighbor.to(x.device), valid.to(x.device)
                feats = x.feats[neighbor] * valid.unsqueeze(1)
                result[start:end].add_(F.linear(feats, flat_weight[:, kernel_index]))
        if bias is not None:
            result.add_(bias)
        uncast_bias_weight(self, weight, bias, offload)
        return x.replace(result)


class disable_weight_init(base_ops):
    SparseConv3d = SparseConv3d


class manual_cast(base_cast):
    class SparseConv3d(SparseConv3d):
        comfy_cast_weights = True


def grid_sample_3d(attrs, coords, shape, grid, mode='trilinear'):
    """Sample a sparse voxel grid without allocating a dense 1024 cubed volume."""
    if mode not in ('trilinear', 'nearest'):
        raise ValueError(f'Unsupported sparse sampling mode: {mode}')
    dimensions = tuple(int(v) for v in shape[-3:])
    output = attrs.new_zeros((*grid.shape[:-1], attrs.shape[-1]))
    if coords.shape[0] == 0:
        return output
    keys, order = coordinate_index(coords, dimensions).sort()
    for batch in range(grid.shape[0]):
        for start in range(0, grid.shape[1], 65536):
            points = grid[batch, start:start + 65536]
            base = (points - 0.5).floor().long() if mode == 'trilinear' else points.floor().long()
            fraction = points - 0.5 - base
            chunk = attrs.new_zeros((len(points), attrs.shape[-1]))
            total_weight = attrs.new_zeros((len(points), 1))
            offsets = itertools.product((0, 1), repeat=3) if mode == 'trilinear' else [(0, 0, 0)]
            for offset in offsets:
                xyz = base + base.new_tensor(offset)
                query = torch.cat((xyz.new_full((len(xyz), 1), batch), xyz), dim=1)
                neighbor, valid = lookup(query, dimensions, keys, order)
                coefficient = valid.to(attrs.dtype)
                if mode == 'trilinear':
                    for axis, value in enumerate(offset):
                        coefficient = coefficient * (fraction[:, axis] if value else 1 - fraction[:, axis])
                chunk.add_(attrs[neighbor] * coefficient.unsqueeze(1))
                total_weight.add_(coefficient.unsqueeze(1))
            output[batch, start:start + len(points)] = chunk / total_weight.clamp_min(1e-12)
    return output


def math_attention(q, k, v):
    # The fused XPU SDPA kernel stalls with this model on the B70.
    # Bound the math backend's attention matrix to 32M elements per chunk.
    chunk_size = max(1, min(1024, 32_000_000 // (q.shape[0] * q.shape[1] * max(k.shape[2], 1))))
    output = q.new_empty((*q.shape[:-1], v.shape[-1]))
    with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH):
        for start in range(0, q.shape[2], chunk_size):
            mm.throw_exception_if_processing_interrupted()
            end = min(start + chunk_size, q.shape[2])
            output[:, :, start:end] = F.scaled_dot_product_attention(q[:, :, start:end], k, v)
    return output


def dense_attention(*args, **kwargs):
    kwargs.pop('transformer_options', None)
    names = {1: ('qkv',), 2: ('q', 'kv'), 3: ('q', 'k', 'v')}
    values = list(args)
    for name in names[len(args) + len(kwargs)][len(args):]:
        values.append(kwargs[name])
    if len(values) == 1:
        q, k, v = values[0].unbind(2)
    elif len(values) == 2:
        q, kv = values
        k, v = kv.unbind(2)
    else:
        q, k, v = values
    return math_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)).transpose(1, 2)


def varlen_attention(q, k, v, cu_q, cu_k, max_q, max_k):
    """Separate SDPA calls avoid a quadratic mask across unrelated sequences."""
    output = torch.empty((*q.shape[:-1], v.shape[-1]), device=q.device, dtype=q.dtype)
    q_boundaries, k_boundaries = cu_q.cpu().tolist(), cu_k.cpu().tolist()
    for qs, qe, ks, ke in zip(q_boundaries[:-1], q_boundaries[1:], k_boundaries[:-1], k_boundaries[1:]):
        if qs == qe:
            continue
        if ks == ke:
            output[qs:qe] = 0
            continue
        result = math_attention(
            q[qs:qe].transpose(0, 1).unsqueeze(0),
            k[ks:ke].transpose(0, 1).unsqueeze(0),
            v[ks:ke].transpose(0, 1).unsqueeze(0))
        output[qs:qe] = result.squeeze(0).transpose(0, 1)
    return output


def sparse_attention(*args, **kwargs):
    from comfy.sparse import VarLenTensor
    names = {1: ('qkv',), 2: ('q', 'kv'), 3: ('q', 'k', 'v')}
    values = list(args)
    for name in names[len(args) + len(kwargs)][len(args):]:
        values.append(kwargs[name])
    if len(values) == 1:
        packed = values[0]
        q, k, v = [packed.replace(feats) for feats in packed.feats.unbind(1)]
    elif len(values) == 2:
        q, kv = values
        if isinstance(kv, VarLenTensor):
            k, v = [kv.replace(feats) for feats in kv.feats.unbind(1)]
        else:
            k, v = kv.unbind(2)
    else:
        q, k, v = values
    original = q
    def pack(value):
        if isinstance(value, VarLenTensor):
            lengths = [s.stop - s.start for s in value.layout]
            return value.feats, lengths
        return value.flatten(0, 1), [value.shape[1]] * value.shape[0]
    q, q_lengths = pack(q)
    k, k_lengths = pack(k)
    v, _ = pack(v)
    cu_q = torch.tensor([0, *q_lengths], dtype=torch.int32).cumsum(0)
    cu_k = torch.tensor([0, *k_lengths], dtype=torch.int32).cumsum(0)
    result = varlen_attention(q, k, v, cu_q, cu_k, max(q_lengths), max(k_lengths))
    return original.replace(result) if isinstance(original, VarLenTensor) else result.reshape(*original.shape[:-1], result.shape[-1])
