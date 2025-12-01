from argparse import ArgumentParser
from pathlib import Path
import sys
from time import time

sys.path.append(str(Path(__file__).parent.parent))

import numpy as np
import open3d as o3d
import torch
from numba import njit
from torch.optim.adam import adam
from tqdm import tqdm

from marching import arch as architectures
from marching.io import read_polygon_ply

root_dir = Path(__file__).parent.parent


def measure(task_name, arch_name, mesh_name, extractor_name):
    net_dir = root_dir / "nets" / task_name / arch_name / mesh_name
    n = 2 ** 20

    net = architectures.by_name(arch_name)
    net.load_state_dict(torch.load(net_dir / "net.pt", weights_only=True))
    for param in net.parameters():
        param.requires_grad = False
    net.cuda()

    zls_path = net_dir / "zero_level_set.ply"
    if zls_path.exists():
        net_roots = o3d.t.io.read_point_cloud(zls_path).point.positions
    else:
        net_roots = []
        net_root_count = 0
        gt_mesh = o3d.t.io.read_triangle_mesh(root_dir / "data" / "meshes" / f"{mesh_name}.ply")
        points = gt_mesh.sample_points_uniformly(n * 4 // 3).point.positions.numpy()
        points = torch.tensor(points, device="cuda", requires_grad=True)
        adam_exp_avg = torch.zeros_like(points)
        adam_exp_avg_sq = torch.zeros_like(points)
        adam_step = torch.zeros(())
        check_time = time()
        pull_time = time()
        pbar = tqdm(total=n, unit="root", desc="net root optimization", leave=False)
        while True:
            dists = net(points)
            cur_time = time()
            if cur_time >= check_time:
                check_time = cur_time + 10
                mask = dists.detach()[:, 0].abs() < 1e-7
                found = mask.count_nonzero().item()
                pbar.update(min(n, net_root_count + found) - pbar.n)
                if found != 0 and (net_root_count + found >= n or cur_time >= pull_time):
                    pull_time = cur_time + 30
                    net_roots.append(points.detach()[mask].cpu())
                    net_root_count += found
                    if net_root_count >= n:
                        del dists, mask
                        break
                    else:
                        inv_mask = ~mask
                        points = points.detach()[inv_mask].requires_grad_()
                        adam_exp_avg = adam_exp_avg[inv_mask]
                        adam_exp_avg_sq = adam_exp_avg_sq[inv_mask]
                        del dists, mask, inv_mask
                        continue
                del mask
            grad = torch.autograd.grad([dists.abs().mean()], [points])[0]
            with torch.no_grad():
                adam([points], [grad], [adam_exp_avg], [adam_exp_avg_sq], [], [adam_step],
                     amsgrad=False, beta1=0.9, beta2=0.999, lr=1e-7, weight_decay=0, eps=1e-8, maximize=False)
            del dists, grad
        net_roots = o3d.core.Tensor.from_numpy(torch.vstack(net_roots)[:n].numpy())
        o3d.t.io.write_point_cloud(zls_path, o3d.t.geometry.PointCloud(net_roots))

    vertices, faces, face_sizes = read_polygon_ply(net_dir / f"extract_{extractor_name}.ply")
    tri_vertices, tri_faces = triangulate(vertices, faces, face_sizes)
    ex_mesh = o3d.t.geometry.TriangleMesh(
        o3d.core.Tensor.from_numpy(tri_vertices.astype(np.float32)),
        o3d.core.Tensor.from_numpy(tri_faces.view(np.int32))
    )

    ex_roots = ex_mesh.sample_points_uniformly(n).point.positions.numpy()
    with torch.no_grad():
        precision = net(torch.tensor(ex_roots, device="cuda")).abs().mean().item()

    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(ex_mesh)
    recall = np.abs(scene.compute_distance(net_roots).numpy()).mean()

    n_faces = len(face_sizes)
    n_triangles = len(tri_faces)

    with open(net_dir / f"metrics_{extractor_name}.csv", "w") as f:
        f.write(f"precision,recall,faces,triangles\n{precision:.14f},{recall:.14f},{n_faces},{n_triangles}\n")


@njit
def triangulate(vertices, faces, face_sizes):
    poly_mask = face_sizes > 3
    tri_vertices = np.zeros((vertices.shape[0] + poly_mask.sum(), 3), dtype=vertices.dtype)
    tri_vertices[:vertices.shape[0]] = vertices
    tri_faces = np.empty(((face_sizes == 3).sum() + face_sizes[poly_mask].sum(), 3), dtype=faces.dtype)

    f = 0
    tv = len(vertices)
    tf = 0
    for face_size in face_sizes:
        face = faces[f:f + face_size]
        f += face_size
        if face_size == 3:
            tri_faces[tf] = face
            tf += 1
        else:
            for d in range(3):
                for i in face:
                    tri_vertices[tv, d] += vertices[i, d]
            tri_vertices[tv] /= face_size
            for i in range(face_size):
                tri_faces[tf, 0] = face[i]
                tri_faces[tf, 1] = face[i + 1 if i != face_size - 1 else 0]
                tri_faces[tf, 2] = tv
                tf += 1
            tv += 1

    return tri_vertices, tri_faces


if __name__ == "__main__":
    parser = ArgumentParser(description="Computes precision, recall, and triangles metrics for extracted meshes.")
    parser.add_argument("--task", required=True)
    parser.add_argument("--arch", action="extend", nargs="+")
    parser.add_argument("--mesh", action="extend", nargs="+")
    parser.add_argument("--extractor", action="extend", nargs="+", default=["marching_neurons_triangulated"])
    args = parser.parse_args()
    calls = []
    task_dir = root_dir / "nets" / args.task
    for arch_name in args.arch or (p.name for p in task_dir.iterdir()):
        for mesh_name in args.mesh or (p.name for p in (task_dir / arch_name).iterdir()):
            avail = (p.stem[8:] for p in (task_dir / arch_name / mesh_name).glob("extract_*.ply"))
            # If default is used and extract files exist, use the specified default; otherwise use available extractors
            if args.extractor == ["marching_neurons_triangulated"]:
                extractor_list = args.extractor if any(p.name == f"extract_{args.extractor[0]}.ply" for p in (task_dir / arch_name / mesh_name).glob("extract_*.ply")) else list(avail)
            else:
                extractor_list = set(avail) & set(args.extractor)
            for extractor_name in extractor_list:
                calls.append((args.task, arch_name, mesh_name, extractor_name))
    for call in tqdm(calls, desc="extracts"):
        measure(*call)
