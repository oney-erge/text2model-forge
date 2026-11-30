"""Text2Model Forge: a vectorized surface net for Hunyuan3D voxels.

The same vertices and faces as ComfyUI's ``VoxelToMesh`` with "surface net", without its Python loop over every
surface cell, which took 5.7 s of a 13.3 s Hunyuan3D job (docs/plan.md §1.1). The launcher copies this folder into
ComfyUI's ``custom_nodes``; Text2Model Forge uses it when ComfyUI reports it and falls back to ``VoxelToMesh``
otherwise. Only torch is needed to import this module.
"""
from __future__ import annotations

import torch

_CORNERS = ((0, 0, 0), (1, 0, 0), (0, 1, 0), (1, 1, 0), (0, 0, 1), (1, 0, 1), (0, 1, 1), (1, 1, 1))
_EDGES = ((0, 1), (0, 2), (0, 4), (1, 3), (1, 5), (2, 3), (2, 6), (3, 7), (4, 5), (4, 6), (5, 7), (6, 7))


def surface_net(voxels: torch.Tensor, threshold: float = 0.6) -> tuple[torch.Tensor, torch.Tensor]:
    """(vertices, faces) of the iso-surface of one D x H x W volume, in ComfyUI's mesh coordinates."""
    device = voxels.device
    depth, height, width = voxels.shape
    padded = torch.nn.functional.pad(voxels, (1, 1, 1, 1, 1, 1), "constant", 0)
    inside = padded > threshold
    any_in = torch.zeros((depth, height, width), dtype=torch.bool, device=device)
    all_in = torch.ones((depth, height, width), dtype=torch.bool, device=device)
    for a, b, c in _CORNERS:
        block = inside[a:a + depth, b:b + height, c:c + width]
        any_in |= block
        all_in &= block
    active = torch.nonzero(any_in & ~all_in)  # in z, y, x order, as ComfyUI numbers them
    del any_in, all_in, inside
    if active.shape[0] == 0:
        return torch.zeros((0, 3), device=device), torch.zeros((0, 3), dtype=torch.long, device=device)

    z, y, x = active.unbind(1)
    values = torch.stack([padded[z + a, y + b, x + c] for a, b, c in _CORNERS], dim=1)
    del padded
    signs = values > threshold
    corners = torch.tensor(_CORNERS, device=device, dtype=values.dtype)

    # One vertex per surface cell: the mean of where its edges cross the threshold.
    total = torch.zeros((active.shape[0], 3), device=device, dtype=values.dtype)
    crossings = torch.zeros((active.shape[0], 1), device=device, dtype=values.dtype)
    for first, second in _EDGES:
        crossing = (signs[:, first] != signs[:, second]).unsqueeze(1)
        v1, v2 = values[:, first], values[:, second]
        denom = v2 - v1
        t = torch.where(denom != 0, (threshold - v1) / torch.where(denom != 0, denom, 1), 0.5)
        point = corners[first] + t.unsqueeze(1) * (corners[second] - corners[first])
        total += torch.where(crossing, point, 0)
        crossings += crossing
    vertices = total / crossings + active.to(values.dtype)

    inside_weight = signs.to(values.dtype)
    outside_weight = 1 - inside_weight
    gradients = (inside_weight @ corners) / inside_weight.sum(1, keepdim=True) - (
        outside_weight @ corners) / outside_weight.sum(1, keepdim=True)

    index = torch.full((depth + 1, height + 1, width + 1), -1, dtype=torch.long, device=device)
    index[z, y, x] = torch.arange(active.shape[0], device=device)
    unit = torch.eye(3, dtype=torch.long, device=device)
    faces = []
    for i, j in ((0, 1), (0, 2), (1, 2)):
        ni, nj, diagonal = active + unit[i], active + unit[j], active + unit[i] + unit[j]
        v0 = torch.arange(active.shape[0], device=device)
        v1 = index[ni[:, 0], ni[:, 1], ni[:, 2]]
        v2 = index[nj[:, 0], nj[:, 1], nj[:, 2]]
        v3 = index[diagonal[:, 0], diagonal[:, 1], diagonal[:, 2]]
        quad = (v1 >= 0) & (v2 >= 0) & (v3 >= 0)
        v0, v1, v2, v3 = v0[quad], v1[quad], v2[quad], v3[quad]
        normal = torch.linalg.cross(unit[i].to(values.dtype), unit[j].to(values.dtype))
        forward = (gradients[quad] @ normal > 0).unsqueeze(1)
        first_triangle = torch.where(forward, torch.stack([v0, v1, v3], 1), torch.stack([v0, v3, v1], 1))
        second_triangle = torch.where(forward, torch.stack([v0, v3, v2], 1), torch.stack([v0, v2, v3], 1))
        faces.append(torch.stack([first_triangle, second_triangle], dim=1).reshape(-1, 3))

    largest = max(depth, height, width)
    vertices = (vertices - largest / 2) / (largest / 2)
    return torch.fliplr(vertices), torch.cat(faces)


class T2MFSurfaceNet:
    """ComfyUI node: VOXEL -> MESH, on the GPU when there is room."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"voxel": ("VOXEL",),
                             "threshold": ("FLOAT", {"default": 0.6, "min": -1.0, "max": 1.0, "step": 0.01})}}

    RETURN_TYPES = ("MESH",)
    FUNCTION = "mesh"
    CATEGORY = "3d"

    def mesh(self, voxel, threshold):
        import comfy.model_management
        from comfy_api.latest import Types
        from comfy_extras.nodes_save_3d import pack_variable_mesh_batch

        device = comfy.model_management.get_torch_device()
        vertices, faces = [], []
        for volume in voxel.data:
            try:
                v, f = surface_net(volume.to(device).float(), threshold)
            except torch.cuda.OutOfMemoryError:
                v, f = surface_net(volume.cpu().float(), threshold)
            vertices.append(v.cpu())
            faces.append(f.cpu())
        if vertices and all(v.shape == vertices[0].shape for v in vertices) and all(
                f.shape == faces[0].shape for f in faces):
            return (Types.MESH(torch.stack(vertices), torch.stack(faces)),)
        return (pack_variable_mesh_batch(vertices, faces),)


NODE_CLASS_MAPPINGS = {"T2MFSurfaceNet": T2MFSurfaceNet}
NODE_DISPLAY_NAME_MAPPINGS = {"T2MFSurfaceNet": "Surface Net (Text2Model Forge)"}
