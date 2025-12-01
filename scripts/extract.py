from argparse import ArgumentParser
from pathlib import Path
import sys
from time import time

sys.path.append(str(Path(__file__).parent.parent))

import numpy as np
import open3d as o3d
import torch
from tqdm import tqdm

from marching import arch as architectures
from marching import extractors
from marching.io import write_polygon_ply

root_dir = Path(__file__).parent.parent


def extract(task_name, arch_name, mesh_name, extractor_name):
    net_dir = root_dir / "nets" / task_name / arch_name / mesh_name

    net = architectures.by_name(arch_name)
    net.load_state_dict(torch.load(net_dir / "net.pt", weights_only=True))
    net.cuda()

    # Warmup
    safe_time(extractors.by_name(extractor_name, net))

    # Measure
    start_time = safe_time()
    result = extractors.by_name(extractor_name, net)
    runtime = safe_time(result) - start_time

    vertices = to_numpy(result[0]).astype(np.float64)
    faces = to_numpy(result[1])

    if len(result) == 2:
        mesh = o3d.geometry.TriangleMesh(
            o3d.utility.Vector3dVector(vertices),
            o3d.utility.Vector3iVector(faces.astype(np.uint32))
        )

        mesh.merge_close_vertices(1e-8)
        mesh.remove_degenerate_triangles()
        mesh.remove_duplicated_triangles()
        mesh.remove_unreferenced_vertices()

        o3d.io.write_triangle_mesh(net_dir / f"extract_{extractor_name}.ply", mesh)
    else:
        face_sizes = to_numpy(result[2]).astype(np.uint8)

        if len(faces) != face_sizes.sum():
            raise ValueError("Extractor produced inconsistent face arrays.")
        if face_sizes.max() > 255:
            raise ValueError(f"Extractor produced too large faces with {face_sizes.max()} corners.")

        # Remove unreferenced vertices
        u, inv = np.unique(faces, return_inverse=True)
        vertices = vertices[u]
        faces = inv.astype(np.uint32)

        write_polygon_ply(net_dir / f"extract_{extractor_name}.ply", vertices, faces, face_sizes)

    with open(net_dir / f"runtime_{extractor_name}.csv", "w") as f:
        f.write(f"runtime\n{runtime:.5f}\n")


def to_numpy(array):
    return array.numpy(force=True) if isinstance(array, torch.Tensor) else np.array(array)


def safe_time(arrays=()):
    for array in arrays:
        if hasattr(array, "block_until_ready"):
            array.block_until_ready()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    return time()


if __name__ == "__main__":
    parser = ArgumentParser(description="Extracts meshes from SDF neural networks using Marching Neurons.")
    parser.add_argument("--task", required=True)
    parser.add_argument("--arch", action="extend", nargs="+")
    parser.add_argument("--mesh", action="extend", nargs="+")
    parser.add_argument("--extractor", action="extend", nargs="+", default=["marching_neurons_triangulated"])
    args = parser.parse_args()
    calls = []
    task_dir = root_dir / "nets" / args.task
    for arch_name in args.arch or (p.name for p in task_dir.iterdir()):
        for mesh_name in args.mesh or (p.name for p in (task_dir / arch_name).iterdir()):
            for extractor_name in args.extractor:
                calls.append((arch_name, mesh_name, extractor_name))
    for call in tqdm(calls, desc="extracts"):
        extract(args.task, *call)
