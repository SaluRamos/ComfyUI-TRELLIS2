"""Geometry dispatch: CUDA extensions or CPU/XPU equivalents."""
import os
from pathlib import Path
import json
import subprocess
import tempfile
from types import SimpleNamespace

import numpy as np
import torch
import comfy.model_management as mm
from .xpu_backend import coordinate_index, lookup


def mesh_to_flexible_dual_grid(vertices, faces, **options):
    from comfy_env import get_workspace_dir
    env_root = get_workspace_dir() / '.pixi' / 'envs' / 'trellis2-nodes'
    python = env_root / ('python.exe' if os.name == 'nt' else 'bin/python')
    if not python.exists():
        raise RuntimeError(f'CPU voxelizer environment is missing: {python}')
    env = os.environ.copy()
    for name in ('PYTHONPATH', 'PYTHONHOME'):
        env.pop(name, None)
    env['CUDA_VISIBLE_DEVICES'] = ''
    env['KMP_DUPLICATE_LIB_OK'] = 'TRUE'
    with tempfile.TemporaryDirectory(prefix='trellis_cpu_voxels_') as directory:
        source, output = Path(directory) / 'input.npz', Path(directory) / 'output.npz'
        np.savez(source, vertices=vertices.cpu().numpy(), faces=faces.cpu().numpy(), options=json.dumps(options))
        with tempfile.TemporaryFile() as log:
            process = subprocess.Popen(
                [str(python), str(Path(__file__).with_name('cpu_voxelize.py')), str(source), str(output)],
                env=env, stdout=log, stderr=log,
                creationflags=subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0)
            try:
                while process.poll() is None:
                    mm.throw_exception_if_processing_interrupted()
                    try:
                        process.wait(timeout=0.5)
                    except subprocess.TimeoutExpired:
                        pass
                if process.returncode:
                    log.seek(0)
                    raise RuntimeError('CPU mesh voxelization failed: ' + log.read().decode(errors='replace'))
            finally:
                if process.poll() is None:
                    process.terminate()
                    process.wait()
        with np.load(output) as data:
            return tuple(torch.from_numpy(data[str(i)].copy()) for i in range(len(data.files)))


def tiled_flexible_dual_grid_to_mesh(coords, dual_vertices, intersected_flag, split_weight=None,
                                    aabb=((-0.5,)*3, (0.5,)*3), grid_size=1024,
                                    tile_size=128, train=False, **kwargs):
    if train:
        raise ValueError('TRELLIS2 XPU mesh extraction supports inference only')
    dimensions = (grid_size,) * 3 if isinstance(grid_size, int) else tuple(grid_size)
    box = dual_vertices.new_tensor(aabb)
    vertices = (coords.float() + dual_vertices) * ((box[1] - box[0]) / coords.new_tensor(dimensions)) + box[0]
    batch_coords = torch.cat((coords.new_zeros((len(coords), 1)), coords), dim=1)
    keys, order = coordinate_index(batch_coords, dimensions).sort()
    offsets = coords.new_tensor([
        [[0,0,0],[0,0,1],[0,1,1],[0,1,0]],
        [[0,0,0],[1,0,0],[1,0,1],[0,0,1]],
        [[0,0,0],[0,1,0],[1,1,0],[1,0,0]]])
    triangles = []
    for start in range(0, len(coords), 65536):
        mm.throw_exception_if_processing_interrupted()
        neighboring = coords[start:start+65536, None, None, :] + offsets
        neighboring = neighboring[intersected_flag[start:start+65536].bool()]
        query = neighboring.reshape(-1, 3)
        query = torch.cat((query.new_zeros((len(query), 1)), query), dim=1)
        index, valid = lookup(query, dimensions, keys, order)
        quads = index.reshape(-1, 4)[valid.reshape(-1, 4).all(1)]
        first = quads[:, [0,1,2,0,2,3]]
        second = quads[:, [0,1,3,3,1,2]]
        if split_weight is not None:
            weights = split_weight[quads].reshape(-1, 4)
            choose_first = weights[:,0] * weights[:,2] > weights[:,1] * weights[:,3]
        else:
            def alignment(indices):
                tri = vertices[indices].reshape(-1, 2, 3, 3)
                normals = torch.linalg.cross(tri[:,:,1] - tri[:,:,0], tri[:,:,2] - tri[:,:,0])
                return (normals[:,0] * normals[:,1]).sum(-1).abs()
            choose_first = alignment(first) > alignment(second)
        triangles.append(torch.where(choose_first[:,None], first, second).reshape(-1, 3).int())
    return vertices, torch.cat(triangles) if triangles else coords.new_empty((0,3))


def rasterize_uv(vertices, faces, uvs, size, device):
    """Evaluate UV triangles at pixel centers, with the same half-pixel convention as DRTK."""
    v, f, uv = vertices.cpu().numpy(), faces.cpu().numpy(), uvs.cpu().numpy() * size - 0.5
    mask = np.zeros((size, size), dtype=bool)
    positions = np.zeros((size, size, 3), dtype=np.float32)
    for face_index, indices in enumerate(f):
        if face_index % 256 == 0:
            mm.throw_exception_if_processing_interrupted()
        a, b, c = uv[indices]
        denominator = (b[1]-c[1])*(a[0]-c[0]) + (c[0]-b[0])*(a[1]-c[1])
        if abs(denominator) < 1e-12:
            continue
        low = np.maximum(np.ceil(np.minimum(np.minimum(a,b),c)).astype(int), 0)
        high = np.minimum(np.floor(np.maximum(np.maximum(a,b),c)).astype(int), size-1)
        if (high < low).any():
            continue
        x, y = np.meshgrid(np.arange(low[0], high[0]+1), np.arange(low[1], high[1]+1))
        w0 = ((b[1]-c[1])*(x-c[0])+(c[0]-b[0])*(y-c[1])) / denominator
        w1 = ((c[1]-a[1])*(x-c[0])+(a[0]-c[0])*(y-c[1])) / denominator
        w2 = 1-w0-w1
        inside = (w0 >= -1e-7) & (w1 >= -1e-7) & (w2 >= -1e-7)
        rows, cols = y[inside], x[inside]
        positions[rows, cols] = w0[inside,None]*v[indices[0]] + w1[inside,None]*v[indices[1]] + w2[inside,None]*v[indices[2]]
        mask[rows, cols] = True
    return torch.from_numpy(mask).to(device), torch.from_numpy(positions[mask]).to(device)


class CpuMesh:
    def init(self, vertices, faces):
        import trimesh
        self.device = vertices.device
        self.mesh = trimesh.Trimesh(vertices.cpu().numpy(), faces.cpu().numpy(), process=False)

    @property
    def num_vertices(self):
        return len(self.mesh.vertices)

    @property
    def num_faces(self):
        return len(self.mesh.faces)

    def read(self):
        return (torch.tensor(np.asarray(self.mesh.vertices), dtype=torch.float32, device=self.device),
                torch.tensor(np.asarray(self.mesh.faces), dtype=torch.int32, device=self.device))

    def fill_holes(self, max_hole_perimeter=0.03):
        import trimesh
        original = len(self.mesh.faces)
        trimesh.repair.fill_holes(self.mesh)
        added = self.mesh.triangles[original:]
        if len(added):
            perimeter = np.linalg.norm(added - np.roll(added, 1, axis=1), axis=2).sum(1)
            self.mesh.update_faces(np.r_[np.ones(original, dtype=bool), perimeter <= max_hole_perimeter])

    def unify_face_orientations(self):
        self.mesh.fix_normals(multibody=True)

    def simplify(self, target, verbose=False):
        if len(self.mesh.faces) > target:
            self.mesh = self.mesh.simplify_quadric_decimation(face_count=int(target))

    def remove_duplicate_faces(self):
        self.mesh.update_faces(self.mesh.unique_faces())

    def repair_non_manifold_edges(self):
        edges = self.mesh.edges_sorted
        _, inverse, counts = np.unique(edges, axis=0, return_inverse=True, return_counts=True)
        invalid = counts[inverse].reshape(-1,3) > 2
        if invalid.any():
            self.mesh.update_faces(~invalid.any(1))
        self.mesh.update_faces(self.mesh.nondegenerate_faces())
        self.mesh.remove_unreferenced_vertices()

    def remove_small_connected_components(self, threshold):
        import trimesh
        parts = self.mesh.split(only_watertight=False)
        parts = [part for part in parts if part.area >= threshold]
        if parts:
            self.mesh = trimesh.util.concatenate(parts)

    def compute_vertex_normals(self):
        self.mesh.vertex_normals

    def read_vertex_normals(self):
        return torch.tensor(np.array(self.mesh.vertex_normals), dtype=torch.float32, device=self.device)

    def uv_unwrap(self, compute_charts_kwargs=None, return_vmaps=False, verbose=False):
        import xatlas
        mapping, faces, uvs = xatlas.parametrize(
            np.asarray(self.mesh.vertices, dtype=np.float32), np.asarray(self.mesh.faces, dtype=np.uint32))
        values = (self.mesh.vertices[mapping], faces.astype(np.int32), uvs.astype(np.float32))
        result = tuple(torch.tensor(np.array(value), device=self.device) for value in values)
        return (*result, torch.tensor(mapping.astype(np.int64), device=self.device)) if return_vmaps else result


class CpuBVH:
    def __init__(self, vertices, faces):
        import trimesh
        self.mesh = trimesh.Trimesh(vertices.cpu().numpy(), faces.cpu().numpy(), process=False)

    def unsigned_distance(self, points, return_uvw=False):
        import trimesh
        distances, ids, barycentrics = [], [], []
        for chunk in points.split(4096):
            mm.throw_exception_if_processing_interrupted()
            closest, distance, index = trimesh.proximity.closest_point(self.mesh, chunk.cpu().numpy())
            distances.append(distance)
            ids.append(index)
            if return_uvw:
                barycentrics.append(trimesh.triangles.points_to_barycentric(self.mesh.triangles[index], closest))
        result = (torch.tensor(np.concatenate(distances), dtype=points.dtype, device=points.device),
                  torch.tensor(np.concatenate(ids), dtype=torch.int64, device=points.device))
        if return_uvw:
            return (*result, torch.tensor(np.concatenate(barycentrics), dtype=points.dtype, device=points.device))
        return result


def unsupported_cuda_remesh(*args, **kwargs):
    raise RuntimeError('Dual Contouring remeshing requires CUDA. On Intel XPU, use remesh=off; CPU simplification and UV unwrapping are available.')


if torch.xpu.is_available():
    from .xpu_backend import grid_sample_3d
    mesh_backend = SimpleNamespace(CuMesh=CpuMesh, cuBVH=CpuBVH,
        remeshing=SimpleNamespace(remesh_narrow_band_dc=unsupported_cuda_remesh))
    voxel_backend = SimpleNamespace(convert=SimpleNamespace(mesh_to_flexible_dual_grid=mesh_to_flexible_dual_grid))
else:
    import cumesh_vb as mesh_backend
    import o_voxel_vb_ap as voxel_backend
    from flex_gemm_ap.ops.grid_sample import grid_sample_3d
    from o_voxel_vb_ap.convert import tiled_flexible_dual_grid_to_mesh
