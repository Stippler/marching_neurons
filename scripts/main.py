import time

import sys
sys.path.append(".")

from marching.runner import export_triangles_as_ply, export_polygons_as_ply, export_polygons_as_obj, load_network, make_runner
import jax
import numpy as np
import jax.numpy as jnp
import click
import struct

@click.command()
@click.argument('input_path', type=click.Path(exists=True))
@click.option('--batch-size', type=int, default=2**11)
@click.option('--use-polygons', is_flag=True, default=False, help='Use polygon buffers instead of triangle buffers')
@click.option('--output-format', type=click.Choice(['ply', 'obj']), default='ply', help='Output format for polygon export')
def main(input_path, batch_size, use_polygons, output_format):
    params = load_network(input_path)
        
    runner = make_runner(params, batch_size=batch_size, use_polygons=use_polygons)
    
    # Run the marching algorithm
    print("Running marching algorithm...")
    tik = time.time()
    if use_polygons:
        vertex_buffer, vertex_count, face_vertex_count_buffer, face_count = runner(jnp.array(1, dtype=jnp.int32))
        jax.block_until_ready(vertex_buffer)
    else:
        triangle_buffer, triangle_count = runner(jnp.array(1, dtype=jnp.int32))
        jax.block_until_ready(triangle_buffer)
    
    tok = time.time()
    print(f"Marching time: {tok - tik} seconds")
    
    # Export as PLY file
    if use_polygons:
        if output_format == 'ply':
            output_file = "model_polygons.ply"
            export_polygons_as_ply(
                np.asarray(vertex_buffer),
                int(vertex_count),
                None,  # face_buffer (not used in new structure)
                np.asarray(face_vertex_count_buffer),
                int(face_count),
                output_file
            )
        else:  # obj format
            output_file = "model_polygons.obj"
            export_polygons_as_obj(
                np.asarray(vertex_buffer),
                int(vertex_count),
                None,  # face_buffer (not used in new structure)
                np.asarray(face_vertex_count_buffer),
                int(face_count),
                output_file
            )
    else:
        output_file = "model.ply"
        export_triangles_as_ply(
            np.asarray(triangle_buffer),
            int(triangle_count),
            output_file
        )
    print(f"\nExported mesh to {output_file}")

if __name__ == '__main__':
    main()