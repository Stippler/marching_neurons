from argparse import ArgumentParser
from pathlib import Path
import sys
import math

sys.path.append(str(Path(__file__).parent.parent))

import numpy as np
import open3d as o3d
from tqdm import tqdm
from plyfile import PlyData, PlyElement

root_dir = Path(__file__).parent.parent


def load_ply_mesh(path: str):
    """Load mesh from PLY file using plyfile library."""
    ply = PlyData.read(str(path))
    
    # Load vertices
    vx = ply['vertex'].data
    vertices = np.column_stack([vx['x'], vx['y'], vx['z']]).astype(np.float64)
    
    # Load faces - handle different property names
    fd = ply['face'].data
    if 'vertex_indices' in fd.dtype.names:
        faces = [list(row) for row in fd['vertex_indices']]
    elif 'vertex_index' in fd.dtype.names:
        faces = [list(row) for row in fd['vertex_index']]
    else:
        raise ValueError("No vertex_indices property in face element")
    
    return vertices, faces


def save_ply_mesh(vertices, faces, output_path: str):
    """Save mesh to PLY file using plyfile library."""
    V = np.asarray(vertices, dtype=np.float32)
    
    # Create vertex element
    vert_el = np.empty(len(V), dtype=[('x','<f4'),('y','<f4'),('z','<f4')])
    vert_el['x'], vert_el['y'], vert_el['z'] = V[:,0], V[:,1], V[:,2]
    
    # Create face element with variable-length lists
    face_el = np.array([(np.asarray(f, dtype=np.int32),) for f in faces],
                       dtype=[('vertex_indices', object)])
    
    # Write PLY file
    ply = PlyData([
        PlyElement.describe(vert_el, 'vertex'),
        PlyElement.describe(face_el, 'face')
    ], text=False)
    ply.byte_order = '<'  # Ensure little endian
    ply.write(str(output_path))


def ply_to_open3d(vertices, faces):
    """Convert PLY data to Open3D TriangleMesh."""
    # Filter only triangular faces for Open3D
    triangular_faces = []
    for face in faces:
        if len(face) == 3:
            triangular_faces.append(face)
    
    if not triangular_faces:
        # Return empty mesh if no triangular faces
        return o3d.geometry.TriangleMesh()
    
    triangular_faces = np.array(triangular_faces, dtype=np.int32)
    
    mesh = o3d.geometry.TriangleMesh(
        o3d.utility.Vector3dVector(vertices),
        o3d.utility.Vector3iVector(triangular_faces)
    )
    return mesh


def open3d_to_ply(mesh):
    """Convert Open3D TriangleMesh to vertices and faces."""
    vertices = np.asarray(mesh.vertices)
    triangles = np.asarray(mesh.triangles)
    
    # Convert triangles to face list format
    faces = [triangle.tolist() for triangle in triangles]
    
    return vertices, faces


def simplify_mesh(task_name, arch_name, mesh_name, extractor_name, ratio=0.1):
    """Simplify an extracted mesh using QEM with specified ratio."""
    net_dir = root_dir / "nets" / task_name / arch_name / mesh_name
    
    # Input: extract_{extractor_name}.ply
    input_path = net_dir / f"extract_{extractor_name}.ply"
    
    if not input_path.exists():
        print(f"Warning: {input_path} does not exist, skipping")
        return
    
    # Output: extract_{extractor_name}_qem.ply
    output_path = net_dir / f"extract_{extractor_name}_qem.ply"
    
    try:
        # Load the extracted mesh
        vertices, faces = load_ply_mesh(str(input_path))
        if len(faces) == 0:
            print(f"Warning: No faces in {input_path}, skipping")
            return
        
        # Convert to Open3D mesh
        mesh = ply_to_open3d(vertices, faces)
        if mesh.is_empty():
            print(f"Warning: No triangular faces in {input_path}, skipping")
            return
        
        # Clean up mesh - CRITICAL: merge close vertices first to ensure watertight mesh
        mesh.merge_close_vertices(1e-8)
        mesh.remove_degenerate_triangles()
        mesh.remove_duplicated_triangles()
        mesh.remove_unreferenced_vertices()
        
        # Check if mesh is watertight (optional, for debugging)
        is_watertight = mesh.is_watertight()
        if not is_watertight:
            # Try more aggressive vertex merging
            mesh.merge_close_vertices(1e-6)
            mesh.remove_degenerate_triangles()
            mesh.remove_duplicated_triangles()
            mesh.remove_unreferenced_vertices()
        
        original_verts = len(mesh.vertices)
        original_faces = len(mesh.triangles)
        
        # Calculate target triangle count (10% of original)
        target_faces = max(4, int(math.ceil(original_faces * ratio)))
        
        # Apply QEM simplification
        simplified = mesh.simplify_quadric_decimation(target_number_of_triangles=target_faces)
        
        # Clean up simplified mesh thoroughly
        simplified.merge_close_vertices(1e-8)
        simplified.remove_degenerate_triangles()
        simplified.remove_duplicated_triangles()
        simplified.remove_unreferenced_vertices()
        simplified.remove_duplicated_vertices()  # Run again after unreferenced removal
        
        final_verts = len(simplified.vertices)
        final_faces = len(simplified.triangles)
        
        # Convert back to PLY format and save
        simp_vertices, simp_faces = open3d_to_ply(simplified)
        save_ply_mesh(simp_vertices, simp_faces, str(output_path))
        
        # Save statistics
        stats_path = net_dir / f"simplify_{extractor_name}_qem.csv"
        with open(stats_path, "w") as f:
            f.write("vertices_in,faces_in,vertices_out,faces_out,target_faces,actual_ratio\n")
            actual_ratio = final_faces / original_faces if original_faces > 0 else 0
            f.write(f"{original_verts},{original_faces},{final_verts},{final_faces},{target_faces},{actual_ratio:.6f}\n")
        
    except Exception as e:
        print(f"Error processing {input_path}: {str(e)}")
        return


if __name__ == "__main__":
    parser = ArgumentParser(description="Simplifies extracted meshes using QEM (Quadric Error Metric) at 10% ratio.")
    parser.add_argument("--task", required=True)
    parser.add_argument("--arch", action="extend", nargs="+")
    parser.add_argument("--mesh", action="extend", nargs="+")
    parser.add_argument("--extractor", action="extend", nargs="+", default=["marching_neurons_triangulated"])
    parser.add_argument("--ratio", type=float, default=0.1, help="Simplification ratio (default: 0.1 = 10%%)")
    args = parser.parse_args()
    
    calls = []
    task_dir = root_dir / "nets" / args.task
    for arch_name in args.arch or (p.name for p in task_dir.iterdir()):
        for mesh_name in args.mesh or (p.name for p in (task_dir / arch_name).iterdir()):
            for extractor_name in args.extractor:
                calls.append((arch_name, mesh_name, extractor_name))
    
    for call in tqdm(calls, desc="simplifying"):
        simplify_mesh(args.task, *call, ratio=args.ratio)

