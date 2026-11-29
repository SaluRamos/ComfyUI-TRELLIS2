"""Run the existing voxelizer's CPU kernel in its original binary environment."""
import sys
import json
import numpy as np
import torch
from o_voxel_vb_ap.convert import mesh_to_flexible_dual_grid

if __name__ == '__main__':
    with np.load(sys.argv[1]) as data:
        vertices = torch.from_numpy(data['vertices'])
        faces = torch.from_numpy(data['faces'])
        options = json.loads(str(data['options']))
    result = mesh_to_flexible_dual_grid(vertices, faces, **options)
    np.savez(sys.argv[2], **{str(i): value.numpy() for i, value in enumerate(result)})
