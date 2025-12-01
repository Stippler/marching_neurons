from typing import List, Tuple, Dict
import argparse
import jax.numpy as jnp
import jax
import numpy as np
from tqdm import tqdm
import time
import matplotlib.pyplot as plt
from dataclasses import dataclass, replace
import os

jax.config.update("jax_enable_x64", True)
# jax.config.update("jax_disable_jit", True)

@jax.tree_util.register_pytree_node_class
@dataclass
class Cell2D:
    """2D Cell representation for marching neurons."""
    vertices: jnp.ndarray     # [max_vertices, 2] - 2D vertices (x, y)
    vertex_count: jnp.ndarray # scalar - number of valid vertices
    
    # Neural network state tracking
    indices: jnp.ndarray      # [layer_count, layer_width] - neuron segment indices
    ranges: jnp.ndarray       # [layer_count, layer_width] - neuron activation ranges
    bp_count: jnp.ndarray     # scalar - breakpoint count
    layer_idx: jnp.ndarray    # scalar - current layer index
    cell_split_count: jnp.ndarray # scalar - number of times this cell has been split
    
    @classmethod
    def create_initial(cls, ops, max_vertices: int = 32):
        """Create initial 2D cell covering [-1,1]^2 domain."""
        layer_width = ops[0][1].shape[0]
        activation_layer_count = len(ops) - 1
        
        # Initial square vertices (2D) - ordered counter-clockwise
        initial_vertices = jnp.array([
            [-1.0, -1.0],  # bottom-left
            [ 1.0, -1.0],  # bottom-right
            [ 1.0,  1.0],  # top-right
            [-1.0,  1.0]   # top-left
        ], dtype=jnp.float32)
        
        # Pad to fixed size
        vertices = jnp.zeros((max_vertices, 2), dtype=jnp.float32)
        vertices = vertices.at[:4].set(initial_vertices)
        
        return cls(
            vertices=vertices,
            vertex_count=jnp.array(4, dtype=jnp.int32),
            indices=jnp.full((activation_layer_count, layer_width), -1, dtype=jnp.int32),
            ranges=jnp.full((activation_layer_count, layer_width), jnp.inf, dtype=jnp.float32),
            bp_count=jnp.array(0, dtype=jnp.int32),
            layer_idx=jnp.array(0, dtype=jnp.int32),
            cell_split_count=jnp.array(0, dtype=jnp.int32)
        )
    
    def tree_flatten(self):
        children = (self.vertices, self.vertex_count, self.indices, self.ranges, 
                   self.bp_count, self.layer_idx, self.cell_split_count)
        aux_data = None
        return children, aux_data
    
    @classmethod
    def tree_unflatten(cls, aux_data, children):
        return cls(*children)

class ReluActivation2D:
    """ReLU activation for 2D - adapted from marching.activation."""
    def __init__(self, eps: jnp.ndarray = jnp.array(1e-5, dtype=jnp.float64), float_dtype=jnp.float64):
        assert float_dtype in [jnp.float32, jnp.float64]
        assert eps.dtype == float_dtype
        self.float_dtype = float_dtype
        self.name = 'relu'
        self.breakpoints = jnp.array([0.0], dtype=float_dtype)
        self.values = jnp.array([0.0], dtype=float_dtype)
        self.slopes = jnp.array([0.0, 1.0], dtype=float_dtype)
        self.intercepts = jnp.array([0.0, 0.0], dtype=float_dtype)
        self.eps = eps
    
    def __call__(self, x: jnp.ndarray) -> jnp.ndarray:
        return jnp.maximum(0, x)
    
    def query(self, lower: jnp.ndarray, upper: jnp.ndarray) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
        """Query activation segments."""
        mid = (lower + upper) / 2
        seg_idx = jnp.where(mid < 0, 0, 1)
        # Handle scalar inputs
        if jnp.isscalar(lower) or lower.shape == ():
            bps = jnp.sum((lower + self.eps < self.breakpoints) & (self.breakpoints < upper - self.eps)).astype(jnp.int32)
        else:
            bps = jnp.sum((lower + self.eps < self.breakpoints) & (self.breakpoints < upper - self.eps), axis=0).astype(jnp.int32)
        return seg_idx, bps, jnp.array(0.0, dtype=self.float_dtype)
    
    def query_single(self, lower: jnp.ndarray, upper: jnp.ndarray) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
        """Query activation segments for single scalar inputs."""
        mid = (lower + upper) / 2
        seg_idx = jnp.where(mid < 0, 0, 1)
        bps = jnp.sum((lower + self.eps < self.breakpoints) & (self.breakpoints < upper - self.eps)).astype(jnp.int32)
        return seg_idx, bps, jnp.array(0.0, dtype=self.float_dtype)
    
    def collapse(self, W: jnp.ndarray, b: jnp.ndarray, segment_idx: jnp.ndarray) -> Tuple[jnp.ndarray, jnp.ndarray]:
        """Collapse activation based on segment indices."""
        m = self.slopes[segment_idx]
        c = self.intercepts[segment_idx]
        return W * m.astype(jnp.float64), b * m.astype(jnp.float64) + c.astype(jnp.float64)

class SinActivation2D:
    """Sin activation for 2D - adapted from marching.activation."""
    def __init__(self, eps: jnp.ndarray = jnp.array(1e-5, dtype=jnp.float64), float_dtype=jnp.float64):
        assert float_dtype in (jnp.float32, jnp.float64)
        assert eps.dtype == float_dtype
        self.float_dtype = float_dtype
        self.name = 'sin'
        
        breakpoints = jnp.array([jnp.pi/4, jnp.pi/2, 3*jnp.pi/4, 5*jnp.pi/4, 3*jnp.pi/2, 7*jnp.pi/4])
        values = jnp.sin(breakpoints).astype(float_dtype)

        knot_x = jnp.array([breakpoints[-1]-2*jnp.pi, jnp.pi/4, jnp.pi/2, 3*jnp.pi/4, 5*jnp.pi/4, 3*jnp.pi/2, 7*jnp.pi/4, breakpoints[0]+2*jnp.pi])
        y = jnp.sin(knot_x)

        slopes = (y[1:]-y[:-1])/(knot_x[1:]-knot_x[:-1])
        intercepts = y[:-1]-slopes*knot_x[:-1]
        
        self.breakpoints = breakpoints
        self.values = values
        self.slopes = slopes
        self.intercepts = intercepts
        self.eps = eps
    
    def __call__(self, x: jnp.ndarray) -> jnp.ndarray:
        """Fast piece-wise-linear surrogate of sin(x)."""
        x_wrapped = jnp.remainder(x, 2 * jnp.pi)
        seg_idx = jnp.searchsorted(self.breakpoints, x_wrapped, side="left")
        return self.slopes[seg_idx] * x_wrapped + self.intercepts[seg_idx]
    
    def get_slopes_intercepts(self, segment_idx: jnp.ndarray) -> Tuple[jnp.ndarray, jnp.ndarray]:
        remainder_idx = jnp.remainder(segment_idx, self.breakpoints.shape[0])
        offset = segment_idx // self.breakpoints.shape[0]
        slopes = self.slopes[remainder_idx]
        intercept = self.intercepts[remainder_idx] - slopes * offset * 2 * jnp.pi
        return slopes, intercept
    
    def query(self, lower: jnp.ndarray, upper: jnp.ndarray) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
        """Query activation segments """
        lower_wrapped = jnp.remainder(lower, 2 * jnp.pi)
        upper_wrapped = jnp.remainder(upper, 2 * jnp.pi)

        lower_interval_end = lower + 2 * jnp.pi - lower_wrapped
        upper_interval_start = upper - upper_wrapped
        periods = jnp.rint((upper_interval_start - lower_interval_end) // (2 * jnp.pi)).astype(jnp.int32)

        # >0 case, different period: 0
        def period_between(periods, lower_wrapped, upper_wrapped):
            lower_bps = jnp.sum(lower_wrapped + self.eps < self.breakpoints, axis=0).astype(jnp.int32)
            upper_bps = jnp.sum(self.breakpoints < upper_wrapped - self.eps, axis=0).astype(jnp.int32)
            periods_bps = periods * self.breakpoints.shape[0]
            bp_sum = periods_bps + lower_bps + upper_bps
            return bp_sum

        # -1 case, in the same period: 1
        def same_period(periods, lower_wrapped, upper_wrapped):
            lower_bps = jnp.sum(self.breakpoints < lower_wrapped + self.eps, axis=0).astype(jnp.int32)
            upper_bps = jnp.sum(self.breakpoints < upper_wrapped - self.eps, axis=0).astype(jnp.int32)
            bp_sum = upper_bps - lower_bps
            return bp_sum
        
        # 0 case, different period: 2
        def different_period(periods, lower_wrapped, upper_wrapped):
            lower_bps = jnp.sum(lower_wrapped + self.eps < self.breakpoints, axis=0).astype(jnp.int32)
            upper_bps = jnp.sum(self.breakpoints < upper_wrapped - self.eps, axis=0).astype(jnp.int32)
            bp_sum = lower_bps + upper_bps
            return bp_sum

        case = jnp.where(
            periods > 0, 
            0,
            jnp.where(
                periods == -1,
                1,
                2
            )
        )
        
        def switch_v(case, periods, lower_wrapped, upper_wrapped, lower, upper):
            bp_sum = jax.lax.switch(
                case,
                (
                    period_between,
                    same_period,
                    different_period
                ),
                periods, lower_wrapped, upper_wrapped
            )

            mid = (lower + upper) / 2
            mid_wrapped = jnp.remainder(mid, 2 * jnp.pi)
            dist = mid_wrapped - self.breakpoints[:, None]
            idx = jnp.argmin(jnp.abs(dist))
            dist = dist[idx]
            offset = mid + dist

            periods_before = (jnp.floor(mid / (2 * jnp.pi)).astype(jnp.int32)) * self.breakpoints.shape[0]
            breakpoints_after = jnp.sum(self.breakpoints < mid_wrapped).astype(jnp.int32)
            segment_idx = breakpoints_after + periods_before
            segment_idx = jnp.where(bp_sum == 0, segment_idx, -99)           

            return segment_idx, bp_sum, offset

        segment_idx, bp_sum, offset = jax.vmap(switch_v)(case, periods, lower_wrapped, upper_wrapped, lower, upper)

        return segment_idx, bp_sum, offset
    
    def query_single(self, lower: jnp.ndarray, upper: jnp.ndarray) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
        """Query activation segments for single scalar inputs."""
        lower_wrapped = jnp.remainder(lower, 2 * jnp.pi)
        upper_wrapped = jnp.remainder(upper, 2 * jnp.pi)

        lower_interval_end = lower + 2 * jnp.pi - lower_wrapped
        upper_interval_start = upper - upper_wrapped
        periods = jnp.rint((upper_interval_start - lower_interval_end) // (2 * jnp.pi)).astype(jnp.int32)
        
        # >0 case, different period: 0
        def period_between(periods, lower_wrapped, upper_wrapped):
            lower_bps = jnp.sum(lower_wrapped + self.eps < self.breakpoints, axis=0).astype(jnp.int32)
            upper_bps = jnp.sum(self.breakpoints < upper_wrapped - self.eps, axis=0).astype(jnp.int32)
            periods_bps = periods * self.breakpoints.shape[0]
            bp_sum = periods_bps + lower_bps + upper_bps
            return bp_sum

        # -1 case, in the same period: 1
        def same_period(periods, lower_wrapped, upper_wrapped):
            lower_bps = jnp.sum(self.breakpoints < lower_wrapped + self.eps, axis=0).astype(jnp.int32)
            upper_bps = jnp.sum(self.breakpoints < upper_wrapped - self.eps, axis=0).astype(jnp.int32)
            bp_sum = upper_bps - lower_bps
            return bp_sum
        
        # 0 case, different period: 2
        def different_period(periods, lower_wrapped, upper_wrapped):
            lower_bps = jnp.sum(lower_wrapped + self.eps < self.breakpoints, axis=0).astype(jnp.int32)
            upper_bps = jnp.sum(self.breakpoints < upper_wrapped - self.eps, axis=0).astype(jnp.int32)
            bp_sum = lower_bps + upper_bps
            return bp_sum

        case = jnp.where(
            periods > 0, 
            0,
            jnp.where(
                periods == -1,
                1,
                2
            )
        )
        
        bp_sum = jax.lax.switch(
            case,
            (
                period_between,
                same_period,
                different_period
            ),
            periods, lower_wrapped, upper_wrapped
        )

        mid = (lower + upper) / 2
        mid_wrapped = jnp.remainder(mid, 2 * jnp.pi)
        dist = mid_wrapped - self.breakpoints[:, None]
        idx = jnp.argmin(jnp.abs(dist))
        dist = dist[idx]
        offset = mid + dist

        periods_before = (jnp.floor(mid / (2 * jnp.pi)).astype(jnp.int32)) * self.breakpoints.shape[0]
        breakpoints_after = jnp.sum(self.breakpoints < mid_wrapped).astype(jnp.int32)
        segment_idx = breakpoints_after + periods_before
        segment_idx = jnp.where(bp_sum == 0, segment_idx, -99)

        return segment_idx, bp_sum, offset[0]
    
    def collapse(self, W: jnp.ndarray, b: jnp.ndarray, segment_idx: jnp.ndarray) -> Tuple[jnp.ndarray, jnp.ndarray]:
        """Collapse activation based on segment indices."""
        m, c = self.get_slopes_intercepts(segment_idx)
        return W * m.astype(jnp.float64), b * m.astype(jnp.float64) + c.astype(jnp.float64)

def load_network_2d(input_path: str) -> Dict[str, jnp.ndarray]:
    """Load network parameters from PyTorch checkpoint using proper arch loading."""
    from marching.arch import load_pt
    import re
    
    # Try to extract architecture from directory name
    arch_match = re.search(r'/(relu_mlp_[^/]+|pe_relu_mlp_[^/]+)/', input_path)
    if arch_match:
        # Use the exact architecture name from the path
        arch_name = arch_match.group(1)
        if not arch_name.endswith('_i2'):
            arch_name += '_i2'  # Ensure 2D input
        print(f"Detected architecture from path: {arch_name}")
    else:
        # Fallback to legacy path parsing
        if 'circle_2d_relu' in input_path or 'diamond_2d_relu' in input_path:
            relu_match = re.search(r'd(\d+)_w(\d+)', input_path)
            if relu_match:
                depth = int(relu_match.group(1))
                width = int(relu_match.group(2))
                arch_name = f"relu_mlp_d{depth}_w{width}_i2"
                print(f"Detected ReLU architecture from path: {arch_name}")
            else:
                print(f"Warning: Could not extract ReLU architecture from path {input_path}, using default d4_w4")
                arch_name = "relu_mlp_d4_w4_i2"
        else:
            # PE network detection
            path_match = re.search(r'w(\d+)_f(\d+)', input_path)
            if path_match:
                width = int(path_match.group(1))
                freq = int(path_match.group(2))
                arch_name = f"pe_relu_mlp_d3_w{width}_f{freq}_i2"
                print(f"Detected PE architecture from path: {arch_name}")
            else:
                print(f"Warning: Could not extract architecture from path {input_path}, using default w16_f16")
                arch_name = "pe_relu_mlp_d3_w16_f16_i2"
    
    params = load_pt(input_path, arch_name)
    return params

def parse_ops_2d(params: Dict[str, jnp.ndarray], op_names: List[str]) -> List[Tuple[jnp.ndarray, jnp.ndarray, str]]:
    """Parse operations from parameters."""
    ops = []
    
    # Sort parameter keys to process in order
    sorted_keys = sorted(params.keys())
    
    i = 0
    while True:
        # Look for dense layer
        dense_A_key = f'{i:04d}.dense.A'
        dense_b_key = f'{i:04d}.dense.b'
        
        if dense_A_key not in params:
            break
            
        A = params[dense_A_key]
        b = params[dense_b_key]
        
        # Look for activation after this dense layer
        next_i = i + 1
        relu_key = f'{next_i:04d}.relu._'
        sin_key = f'{next_i:04d}.sin._'
        squeeze_key = f'{next_i:04d}.squeeze_last._'
        
        if relu_key in params:
            op = 'relu'
            i += 2  # Skip the activation
        elif sin_key in params:
            op = 'sin'
            i += 2  # Skip the activation
        elif squeeze_key in params:
            op = 'squeeze_last'
            i += 2  # Skip the squeeze
        else:
            # Last layer without explicit activation
            op = 'squeeze_last'
            i += 1
            
        ops.append((A, b, op))
        
        # If this was squeeze_last, we're done
        if op == 'squeeze_last':
            break
    
    return ops

def init_aabb_2d(cell: Cell2D) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Initialize axis-aligned bounding box for 2D cell."""
    vertices = cell.vertices  # Now 2D vertices
    vertex_count = cell.vertex_count
    max_vertex_count = vertices.shape[0]
    mask = jnp.arange(max_vertex_count, dtype=jnp.int32) < vertex_count
    
    # Find bounding box using masked operations
    min_x = jnp.min(jnp.where(mask, vertices[:, 0], jnp.inf))
    max_x = jnp.max(jnp.where(mask, vertices[:, 0], -jnp.inf))
    min_y = jnp.min(jnp.where(mask, vertices[:, 1], jnp.inf))
    max_y = jnp.max(jnp.where(mask, vertices[:, 1], -jnp.inf))
    
    # Center and half-extents (2D only)
    center = jnp.array([(min_x + max_x) / 2, (min_y + max_y) / 2])
    half_extents = jnp.array([(max_x - min_x) / 2, (max_y - min_y) / 2])
    
    # For affine arithmetic: base + aff*noise_terms + err
    # Initialize with 2 affine terms (one for each dimension)
    base = center
    aff = jnp.array([
        [half_extents[0], 0.0],  # x-direction affine term
        [0.0, half_extents[1]]   # y-direction affine term  
    ])
    err = jnp.zeros_like(center)  # No initial interval error
    
    return base, aff, err

def dense_2d(input_range, A, b):
    """Apply dense layer to range - matching reference range.py dense."""
    base, aff, err = input_range
    
    # Check if input is constant
    if aff is None or aff.shape[0] == 0:
        out = jnp.dot(base, A)
        if b is not None:
            out += b
        return out, None, None
    
    # Apply linear transformation to base and affine terms
    base = jnp.dot(base, A)
    aff = jax.vmap(lambda x: jnp.dot(x, A))(aff)  # Transform each affine term
    err = jnp.dot(err, jnp.abs(A))  # Propagate interval error
    
    # Add bias
    if b is not None:
        base = base + b
    
    return base, aff, err

def sin_bound(lower, upper):
    """Bound sin([lower,upper]) - from marching.range."""
    f_lower = jnp.sin(lower)
    f_upper = jnp.sin(upper)

    # test if there is an interior peak in the range
    lower_norm = lower / (2. * jnp.pi)
    upper_norm = upper / (2. * jnp.pi)
    contains_min = jnp.ceil(lower_norm - .75) < (upper_norm - .75)
    contains_max = jnp.ceil(lower_norm - .25) < (upper_norm - .25)

    # result is either at endpoints or maybe an interior peak
    out_lower = jnp.minimum(f_lower, f_upper)
    out_lower = jnp.where(contains_min, -1., out_lower)
    out_upper = jnp.maximum(f_lower, f_upper)
    out_upper = jnp.where(contains_max, 1., out_upper)

    return out_lower, out_upper

def cos_bound(lower, upper):
    """Bound cos([lower,upper])."""
    return sin_bound(lower + jnp.pi/2, upper + jnp.pi/2)

def minimum_all(vals):
    """Take elementwise minimum of a list of arrays."""
    combined = jnp.stack(vals, axis=0)
    return jnp.min(combined, axis=0)

def maximum_all(vals):
    """Take elementwise maximum of a list of arrays."""
    combined = jnp.stack(vals, axis=0)
    return jnp.max(combined, axis=0)

def apply_linear_approx_2d(input_range, alpha, beta, delta):
    """Apply linear approximation to range - matching reference range.py apply_linear_approx."""
    base, aff, err = input_range
    base = alpha * base + beta
    if aff is not None:
        aff = alpha * aff

    # This should always be positive by definition
    delta = jnp.abs(delta)
    
    # For affine arithmetic, add delta as a new affine term
    if aff is not None:
        err = alpha * err
        # Add delta as a new diagonal affine term
        new_aff = jnp.diag(delta)
        aff = jnp.concatenate((aff, new_aff), axis=0)
    else:
        # Interval arithmetic fallback
        err = alpha * err + delta

    return base, aff, err

def relu_2d(input_range):
    """Apply ReLU activation to range - matching reference range.py relu."""
    base, aff, err = input_range
    
    # Check if input is constant (matching reference line 193-194)
    if is_const_2d((base, aff, err)):
        return (jnp.maximum(0, base), aff, err), base, base
    
    # Compute bounds using may_contain_bounds (matching reference line 196)
    lower, upper = may_contain_bounds_2d((base, aff, err))
    
    # Compute the linearized approximation (matching reference lines 198-208)
    alpha = (jnp.maximum(0, upper) - jnp.maximum(0, lower)) / (upper - lower)
    alpha = jnp.where(lower >= 0, 1., alpha)
    alpha = jnp.where(upper < 0, 0., alpha)
    # handle numerical badness in the denominator above
    alpha = jnp.nan_to_num(alpha, nan=0.0, copy=False)
    alpha = jnp.clip(alpha, min=0., max=1.)

    # here, alpha/beta are necessarily positive, which makes this simpler
    beta = (jnp.maximum(0, lower) - alpha * lower) / 2
    delta = beta

    new_range = apply_linear_approx_2d(input_range, alpha, beta, delta)
    return new_range, lower, upper

def sin_2d(input_range):
    """Apply Sin activation to range - matching reference range.py sin."""
    base, aff, err = input_range
    pi = jnp.pi

    # Check if input is constant (matching reference line 219-220)
    if is_const_2d(input_range):
        return (jnp.sin(base), aff, err), base, base

    # Compute bounds using may_contain_bounds (matching reference line 222)
    lower, upper = may_contain_bounds_2d(input_range)

    slope_lower, slope_upper = cos_bound(lower, upper)
    alpha = 0.5 * (slope_lower + slope_upper)  # this is NOT the Chebyshev value, but seems reasonable
    alpha = jnp.clip(alpha, min=-1., max=1.)  # (should already be there, this is for numerics only)

    # We want to find the minima/maxima of (sin(x) - alpha*x) on [lower, upper] to compute our 
    # beta and delta. In addition to the endpoints, some calc show there can be interior 
    # extrema at +-arccos(alpha) + 2kpi for some integer k.
    intA = jnp.arccos(alpha)
    intB = -intA

    # The first and last occurrence of a value which repeats mod 2pi on the domain [lower, upper]
    def first(x): return 2.*pi*jnp.ceil((lower + x) / (2.*pi)) - x
    def last(x): return 2.*pi*jnp.floor((upper - x) / (2.*pi)) + x

    extrema_locs = [lower, upper, first(intA), last(intA), first(intB), last(intB)]
    extrema_locs = [jnp.clip(x, min=lower, max=upper) for x in extrema_locs]
    extrema_vals = [jnp.sin(x) - alpha * x for x in extrema_locs]

    r_lower = minimum_all(extrema_vals)
    r_upper = maximum_all(extrema_vals)

    beta = 0.5 * (r_upper + r_lower)
    delta = r_upper - beta

    output = apply_linear_approx_2d(input_range, alpha, beta, delta)
    return output, lower, upper

def squeeze_last_2d(input_range):
    """Squeeze last dimension - 2D version of reference range.py squeeze_last."""
    base, aff, err = input_range
    # For 2D, we need to squeeze from shape (1,) to scalar if needed
    if hasattr(base, 'shape') and len(base.shape) > 0:
        base = jnp.squeeze(base, axis=0) if base.shape[0] == 1 else base
    if err is not None and hasattr(err, 'shape') and len(err.shape) > 0:
        err = jnp.squeeze(err, axis=0) if err.shape[0] == 1 else err
    if aff is not None:
        # For affine terms, squeeze along first axis if present
        if hasattr(aff, 'shape') and len(aff.shape) > 1:
            aff = jax.vmap(lambda x: jnp.squeeze(x, axis=0) if x.shape[0] == 1 else x)(aff)
    return base, aff, err

def is_const_2d(input_range):
    """Check if input is constant - 2D version of reference range.py is_const."""
    base, aff, err = input_range
    # For JIT compatibility, avoid traced array boolean conversion
    # Check if we have no affine terms and zero error
    if aff is None:
        return err is None or jnp.allclose(err, 0.0)
    # If we have affine terms, check if they're all zero
    return (aff.shape[0] == 0) and (err is None or jnp.allclose(err, 0.0))

def may_contain_bounds_2d(input_range):
    """2D version of reference range.py may_contain_bounds."""
    base, aff, err = input_range
    # Calculate radius (sum of absolute values of affine terms plus error)
    rad = jnp.array(0.0)
    if aff is not None:
        rad = rad + jnp.sum(jnp.abs(aff), axis=0)
    if err is not None:
        rad = rad + err
    return base - rad, base + rad

def gather_indices(mask):
    """Gather indices where mask is True."""
    size = mask.shape[0]
    idx = jnp.argwhere(mask, size=size, fill_value=size-1)[:, 0]
    return idx

def check_layer_2d(cell: Cell2D, x, A: jnp.ndarray, b: jnp.ndarray, activation, layer_idx: int):
    """Process a single layer in range analysis - just propagate ranges through network."""
    # Apply dense layer
    x = dense_2d(x, A, b)
    
    # Apply activation and get bounds
    if activation.name == 'relu':
        x, lower, upper = relu_2d(x)
    elif activation.name == 'sin':
        x, lower, upper = sin_2d(x)
    else:
        raise ValueError(f"Unknown activation: {activation.name}")
    
    # Add small tolerance (matching reference range.py line 333-334)
    lower = lower - 1e-5
    upper = upper + 1e-5
    
    # Calculate range width for surface detection
    new_ranges = upper - lower
    
    # Update cell ranges (only update if new ranges are better/smaller)
    old_ranges = cell.ranges[layer_idx, :]
    updated_ranges = jnp.where(new_ranges < old_ranges, new_ranges, old_ranges)
    
    # Update cell with the range information
    cell = replace(
        cell,
        ranges=cell.ranges.at[layer_idx, :].set(updated_ranges)
    )
    
    return cell, x

def sort_vertices_ccw(vertices, vertex_count):
    """Sort vertices counter-clockwise around their centroid."""
    max_vertex_count = vertices.shape[0]
    # Calculate centroid of valid vertices
    valid_mask = jnp.arange(max_vertex_count) < vertex_count
    vertices_masked = jnp.where(valid_mask[:, None], vertices, 0)
    centroid = jnp.sum(vertices_masked, axis=0) / vertex_count
    
    # Calculate angles from centroid to each vertex
    diff = vertices - centroid
    angles = jnp.arctan2(diff[:, 1], diff[:, 0])  # y, x for counter-clockwise
    
    # Set invalid vertices to have angle = infinity so they sort to the end
    angles = jnp.where(valid_mask, angles, jnp.inf)
    
    # Sort indices by angle
    sorted_indices = jnp.argsort(angles)
    
    return sorted_indices

def clip_2d(cell: Cell2D, signs, inside_mask, outside_mask, A_i, b_i):
    """Clip 2D convex polygon - compute edges on-the-fly using centroid sorting."""
    vertices = cell.vertices.astype(jnp.float64)  # Now 2D vertices
    vertex_count = cell.vertex_count
    max_vertex_count = vertices.shape[0]
    A_i = A_i.astype(jnp.float64)  # Take only x,y components of hyperplane normal
    b_i = b_i.astype(jnp.float64)

    # Sort vertices counter-clockwise around centroid to get proper edge ordering
    sorted_indices = sort_vertices_ccw(vertices, vertex_count)
    vertices = vertices[sorted_indices]
    inside_mask = inside_mask[sorted_indices]
    outside_mask = outside_mask[sorted_indices]
    signs = signs[sorted_indices]
    
    # Create edges on-the-fly: each vertex connects to the next one in sorted order
    edges_start = jnp.arange(max_vertex_count)
    edges_end = edges_start + 1  # Next vertex in the cycle
    edges_end = edges_end.at[vertex_count-1].set(0)
    
    # Only consider valid edges (within vertex_count)
    valid_edge_mask = (edges_start < vertex_count) & (edges_end < vertex_count)
    
    # Check which edges cross the clipping line (sign change)
    sign_start = signs[edges_start]
    sign_end = signs[edges_end]
    edge_crosses = ((signs[edges_start] * signs[edges_end]) < 0) & valid_edge_mask

    edge_crosses_idx = jnp.nonzero(edge_crosses, size=2, fill_value=0)[0]
    
    
    edge_start_verts = vertices[edges_start[edge_crosses_idx]]
    edge_end_verts = vertices[edges_end[edge_crosses_idx]]
    edge_vec = edge_end_verts - edge_start_verts
    denom = jnp.sum(edge_vec * A_i, axis=1)
    eps = 1e-12
    denom_safe = jnp.where(jnp.abs(denom) < eps, 1.0, denom)
    t_values = -signs[edges_start[edge_crosses_idx]] / denom_safe
    t_values = jnp.clip(t_values, 0.0, 1.0)
    inter_points = edge_start_verts + t_values[:, None] * edge_vec
    
    # move inside vertices forward
    vert_inside_idx = gather_indices(inside_mask)
    vertices = vertices[vert_inside_idx]

    vert_inside_count = jnp.sum(inside_mask)
    inter_idx = jnp.array([vert_inside_count, vert_inside_count + 1], dtype=jnp.int32)
    vertices = vertices.at[inter_idx].set(inter_points)
    
    return replace(
        cell,
        vertices=vertices.astype(jnp.float32),
        vertex_count=vert_inside_count+2,
        cell_split_count=(cell.cell_split_count + 1).astype(jnp.int32)
    )

def make_range_2d(ops, activations):
    """Create range function for 2D - following marching.range pattern."""
    
    def make_runner(k):
        def runner(cell, x, A, b):
            cell, x = check_layer_2d(cell, x, A, b, activations[ops[k][2]], k)
            
            # Process remaining layers
            for i, (A_layer, b_layer, op_name) in enumerate(ops[k+1:len(ops)-1], start=k+1):
                cell, x = check_layer_2d(cell, x, A_layer, b_layer, activations[op_name], i)
            
            # Final layer (no activation)
            x = dense_2d(x, ops[-1][0], ops[-1][1])
            # Squeeze last dimension (matching reference range.py line 371)
            x = squeeze_last_2d(x)
            
            # Extract final bounds using may_contain_bounds (matching reference range.py line 372-373)
            base, aff, err = x
            lower, upper = may_contain_bounds_2d((base, aff, err))
            
            sign_change = (lower < 0) & (upper > 0)
            
            contains_surface = sign_change #& basic_checks
            
            # If multiple outputs, take the first one
            if hasattr(contains_surface, 'shape') and contains_surface.shape:
                contains_surface = contains_surface[0] if len(contains_surface.shape) > 0 else contains_surface
            
            return cell, contains_surface
        return runner
    
    runners = tuple([make_runner(i) for i in range(len(ops)-1)])
    
    def range_fn_2d(cell: Cell2D, A: jnp.ndarray, b: jnp.ndarray) -> Tuple[Cell2D, bool]:
        """Check if cell contains surface using range analysis."""
        # Initialize with bounding box
        x = init_aabb_2d(cell)
        
        # Use switch to select the appropriate runner based on layer_idx
        cell, contains_surface = jax.lax.switch(
            cell.layer_idx,
            runners,
            cell, x, A, b
        )
        
        return cell, contains_surface
    
    return range_fn_2d

def make_check_2d(ops, activations):
    """Create check function for 2D - following marching.check pattern."""
    
    def make_runner(k):
        op_name = ops[k][2]
        def runner(lower, upper, op_name=op_name):
            activation = activations[op_name]
            segment_idx, bp_count, offset = activation.query_single(lower.astype(jnp.float64), upper.astype(jnp.float64))
            return segment_idx.astype(jnp.int32), bp_count.astype(jnp.int32), offset.astype(jnp.float32)
        return runner

    runners = [make_runner(i) for i in range(0, len(ops)-1)]
    runners = tuple(runners)

    def check_2d(cell: Cell2D, A: jnp.ndarray, b: jnp.ndarray) -> Tuple[Cell2D, jnp.ndarray, jnp.ndarray, int]:
        """Check which neuron to split on - statically shaped version."""
        
        def cond_fn(state) -> bool:
            cell, A, b, A_i, b_i, send_idx = state
            return send_idx < 0

        def body_fn(state):
            cell, A, b, A_i, b_i, send_idx = state
            neuron_idx = jnp.argmax(cell.ranges[cell.layer_idx, :])
            A_i = A[:, neuron_idx].astype(jnp.float64)
            b_i = b[neuron_idx].astype(jnp.float64)

            vertices = cell.vertices.astype(jnp.float64)
            vertex_count = cell.vertex_count
            max_vertex_count = vertices.shape[0]
            valid_vertices_mask = jnp.arange(max_vertex_count, dtype=jnp.int32) < vertex_count

            signs = jnp.dot(vertices, A_i) + b_i

            lower = jnp.min(jnp.where(valid_vertices_mask, signs, jnp.inf))
            upper = jnp.max(jnp.where(valid_vertices_mask, signs, -jnp.inf))
            
            segment_idx, bp_count, offset = jax.lax.switch(cell.layer_idx, runners, lower, upper)
            b_i = b_i - offset
            
            new_range = jnp.where(bp_count==0, -jnp.inf, upper-lower).astype(jnp.float32)
            new_index = segment_idx
            cell = replace(
                cell,
                ranges=cell.ranges.at[cell.layer_idx, neuron_idx].set(new_range),
                indices=cell.indices.at[cell.layer_idx, neuron_idx].set(new_index),
            )
            
            done = jnp.all(cell.ranges[cell.layer_idx, :] < 0)
            
            # Debug: print layer state occasionally
            # print(f"Layer {cell.layer_idx}: done={done}, bp_count={bp_count}, ranges={cell.ranges[cell.layer_idx, :]}")

            send_idx = -1
            # continue: no breakpoints crossed and not done
            continue_loop = (~done) & (bp_count == 0)

            # split: breakpoints crossed and not done
            split = (~done) & (bp_count != 0)

            # done: send to collapse
            collapse = done & (cell.layer_idx != (len(ops)-2))

            # done: send to extract (last activation layer)
            extract = done & (cell.layer_idx == (len(ops)-2))

            send_idx = jnp.where(continue_loop, -1, send_idx)
            send_idx = jnp.where(split, 0, send_idx)
            send_idx = jnp.where(collapse, 1, send_idx)
            send_idx = jnp.where(extract, 2, send_idx)

            return cell, A, b, A_i.astype(jnp.float32), b_i.astype(jnp.float32), send_idx

        # Initial check
        done = jnp.all(cell.ranges[cell.layer_idx, :] < 0)
        collapse = done & (cell.layer_idx != (len(ops)-2))
        extract = done & (cell.layer_idx == (len(ops)-2))
        send_idx = -1
        send_idx = jnp.where(collapse, 1, send_idx)
        send_idx = jnp.where(extract, 2, send_idx)

        state = (cell, A, b, jnp.zeros_like(A[:, 0]), jnp.zeros_like(b[0]), send_idx)
        state = jax.lax.while_loop(cond_fn, body_fn, state)
        cell, A, b, A_i, b_i, send_idx = state
        return cell, A_i, b_i, send_idx
    
    return check_2d

def split_fn_2d(cell: Cell2D, A_i: jnp.ndarray, b_i: jnp.ndarray) -> Tuple[Cell2D, Cell2D]:
    """Split cell using hyperplane A_i·x + b_i = 0 - JAX JIT compatible."""
    vertices = cell.vertices.astype(jnp.float64)
    vertex_count = cell.vertex_count
    max_vertex_count = vertices.shape[0]
    A_i = A_i.astype(jnp.float64)
    b_i = b_i.astype(jnp.float64)

    # Calculate signs for each vertex
    signs = jnp.dot(vertices, A_i) + b_i

    # Classify vertices
    valid_vertices_mask = jnp.arange(max_vertex_count, dtype=jnp.int32) < vertex_count
    inside_mask = (signs < 0) & valid_vertices_mask
    outside_mask = (signs > 0) & valid_vertices_mask

    inside_cell = clip_2d(cell, signs, inside_mask, outside_mask, A_i, b_i)
    outside_cell = clip_2d(cell, -signs, outside_mask, inside_mask, -A_i, -b_i)

    return inside_cell, outside_cell

def make_collapse_2d(ops, activations):
    """Create collapse function for 2D - following marching.collapse pattern."""

    def make_runner(k):
        A_next, b_next, _ = ops[k]
        op_name = ops[k-1][2]
        def runner(cell: Cell2D, A, b, A_next=A_next, b_next=b_next, op_name=op_name):
            A_scaled, b_scaled = activations[op_name].collapse(A, b, cell.indices[cell.layer_idx, :])
            A_composed = jnp.dot(A_scaled.astype(jnp.float64), A_next.astype(jnp.float64)).astype(jnp.float32) 
            b_composed = jnp.dot(b_scaled.astype(jnp.float64), A_next.astype(jnp.float64)).astype(jnp.float32) + b_next
            return A_composed, b_composed
        return runner

    runners = [make_runner(i) for i in range(1, len(ops)-1)]
    runners = tuple(runners)

    def collapse_2d(cell: Cell2D, A: jnp.ndarray, b: jnp.ndarray) -> Tuple[Cell2D, jnp.ndarray, jnp.ndarray]:
        """Collapse current layer and move to next - statically shaped version."""
        A_composed, b_composed = jax.lax.switch(
            cell.layer_idx,
            runners,
            cell, A, b
        )
        cell = replace(
            cell,
            layer_idx=cell.layer_idx+1
        )
        return cell, A_composed, b_composed
    
    return collapse_2d

def make_extract_lines_2d(ops: List[Tuple[jnp.ndarray, jnp.ndarray, str]], activations):
    
    A_next, b_next, op_name = ops[-1]
    op_name = ops[-2][2]

    def collapse_fn(cell: Cell2D, A: jnp.ndarray, b: jnp.ndarray):
        A_scaled, b_scaled = activations[op_name].collapse(A, b, cell.indices[cell.layer_idx])
        A_composed = A_scaled @ A_next
        b_composed = b_scaled @ A_next + b_next
        cell = replace(
            cell,
            layer_idx=cell.layer_idx+1,
        )
        return cell, A_composed, b_composed
    
    def extract_lines_2d(cell: Cell2D, A: jnp.ndarray, b: jnp.ndarray) -> Tuple[jnp.ndarray, int]:
        """Extract 2D lines from cell - find intersection points where SDF crosses zero."""
        cell, A, b = collapse_fn(cell, A, b)
        vertices = cell.vertices.astype(jnp.float64)
        vertex_count = cell.vertex_count
        max_vertex_count = vertices.shape[0]
        A_2d = A.astype(jnp.float64)
        b = b.astype(jnp.float64)

        # Calculate signs for each vertex (SDF values)
        signs = jnp.dot(vertices, A_2d) + b
        if len(signs.shape) > 1:
            signs = signs[:, 0]  # Take first output

        # Check if all vertices are on one side (no line to extract)
        valid_vertices_mask = jnp.arange(max_vertex_count) < vertex_count
        valid_signs = jnp.where(valid_vertices_mask, signs, 0.0)
        
        all_positive = jnp.all(valid_signs >= 0)
        all_negative = jnp.all(valid_signs <= 0)
        no_crossing = all_positive | all_negative

        # Sort vertices counter-clockwise around centroid to get proper edge ordering
        sorted_indices = sort_vertices_ccw(vertices, vertex_count)
        vertices = vertices[sorted_indices]
        
        # Create edges: each vertex connects to the next one in sorted order
        # Use max_vertex_count to avoid JIT issues with dynamic shapes
        edges_start = jnp.arange(max_vertex_count)
        edges_end = edges_start + 1
        # For valid vertices, the last edge connects to first vertex
        edges_end = jnp.where(edges_start == vertex_count - 1, 0, edges_end)
        
        # Only consider valid edges (within vertex_count)
        valid_edge_mask = edges_start < vertex_count
        
        # Get signs for edge endpoints (using sorted vertices)
        sorted_signs = signs[sorted_indices]
        sign_start = sorted_signs[edges_start]
        sign_end = sorted_signs[edges_end]
        
        # Find edges that cross zero (only among valid edges)
        edge_crosses = (sign_start * sign_end < 0) & valid_edge_mask
        
        # Get exactly 2 crossing edges (for convex polygons)
        edge_crosses_idx = jnp.nonzero(edge_crosses, size=2, fill_value=0)[0]
        
        # Calculate intersection points
        edge_start_verts = vertices[edges_start[edge_crosses_idx]]
        edge_end_verts = vertices[edges_end[edge_crosses_idx]]
        edge_vec = edge_end_verts - edge_start_verts
        
        # Linear interpolation: t = -sign_start / (sign_end - sign_start)
        denom = sorted_signs[edges_end[edge_crosses_idx]] - sorted_signs[edges_start[edge_crosses_idx]]
        eps = 1e-12
        denom_safe = jnp.where(jnp.abs(denom) < eps, 1.0, denom)
        t_values = -sorted_signs[edges_start[edge_crosses_idx]] / denom_safe
        t_values = jnp.clip(t_values, 0.0, 1.0)
        
        # Intersection points
        inter_points = edge_start_verts + t_values[:, None] * edge_vec
        
        # Count actual intersections
        intersection_count = jnp.sum(edge_crosses).astype(jnp.int32)
        
        # Create line segment if we have exactly 2 intersections and there's a crossing
        has_valid_line = (intersection_count == 2) & (~no_crossing)
        line_segment = jnp.where(
            has_valid_line,
            jnp.stack([inter_points[0], inter_points[1]]),
            jnp.zeros((2, 2))
        )
        
        # Return line count (1 if valid line, 0 otherwise)
        line_count = jnp.where(has_valid_line, 1, 0).astype(jnp.int32)
        
        return line_segment.astype(jnp.float32), line_count
    return extract_lines_2d

def plot_cells_2d(cells: list, lines: list = None, split_plane: tuple = None, filename: str = None, title: str = "2D Cells"):
    """Plot multiple 2D cells as polygons with counter-clockwise ordering and optionally plot extracted lines and split plane."""
    fig, ax = plt.subplots(figsize=(10, 10))
    
    # Fixed colors for polygons based on layer_idx
    colors = ['blue', 'red', 'green', 'orange', 'purple', 'brown', 'pink', 'gray', 'olive', 'cyan']
    
    for i, (cell, A, b) in enumerate(cells):
        # Extract valid vertices
        vertices = np.array(cell.vertices)
        vertex_count = int(cell.vertex_count)
        layer_idx = int(cell.layer_idx)
        
        if vertex_count < 3:
            continue  # Skip cells with too few vertices
            
        valid_vertices = vertices[:vertex_count]
        
        # Sort vertices counter-clockwise around centroid
        centroid = np.mean(valid_vertices, axis=0)
        diff = valid_vertices - centroid
        angles = np.arctan2(diff[:, 1], diff[:, 0])
        sorted_indices = np.argsort(angles)
        sorted_vertices = valid_vertices[sorted_indices]
        
        # Close the polygon by adding first vertex at end
        poly_vertices = np.vstack([sorted_vertices, sorted_vertices[0:1]])
        
        # Plot polygon - color based on layer_idx
        color = colors[layer_idx % len(colors)]
        ax.plot(poly_vertices[:, 0], poly_vertices[:, 1], 
                color=color, linewidth=2, label=f'Layer {layer_idx}' if i < 10 else "")
        ax.fill(poly_vertices[:, 0], poly_vertices[:, 1], 
                color=color, alpha=0.2)
        
        # Plot vertices as points
        ax.scatter(sorted_vertices[:, 0], sorted_vertices[:, 1], 
                   c=color, s=30, zorder=5, edgecolors='black', linewidth=0.5)
    
    # Plot extracted lines if provided
    if lines:
        for line in lines:
            line_np = np.array(line)
            ax.plot([line_np[0, 0], line_np[1, 0]], [line_np[0, 1], line_np[1, 1]], 
                   'k-', linewidth=2, zorder=10, label='Extracted Line' if line is lines[0] else "")
    
    # Plot split plane if provided
    if split_plane is not None:
        A_i, b_i = split_plane
        A_i = np.array(A_i)
        b_i = float(b_i)
        
        # For hyperplane A_i·x + b_i = 0, plot the line within the domain [-1.2, 1.2]
        # If A_i = [a, b], then ax + by + c = 0, so y = -(ax + c)/b or x = -(by + c)/a
        if abs(A_i[1]) > 1e-10:  # Not vertical line
            x_vals = np.array([-1.2, 1.2])
            y_vals = -(A_i[0] * x_vals + b_i) / A_i[1]
        else:  # Vertical line
            y_vals = np.array([-1.2, 1.2])
            x_vals = np.full_like(y_vals, -b_i / A_i[0])
        
        ax.plot(x_vals, y_vals, 'r--', linewidth=3, alpha=0.8, zorder=15, label='Split Plane')
    
    # Plot domain boundary for reference
    domain = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1], [-1, -1]])
    ax.plot(domain[:, 0], domain[:, 1], 'k--', alpha=0.5, linewidth=1, label='Domain')
    
    ax.grid(True, alpha=0.3)
    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_title(title)
    ax.set_xlim(-1.2, 1.2)
    ax.set_ylim(-1.2, 1.2)
    ax.set_aspect('equal', adjustable='box')  # Fix aspect ratio issue
    
    if len(cells) <= 10:  # Only show legend if not too many cells
        # Remove duplicate labels
        handles, labels = ax.get_legend_handles_labels()
        by_label = dict(zip(labels, handles))
        ax.legend(by_label.values(), by_label.keys())
    
    if filename:
        # Convert PNG extension to PDF if present
        if filename.endswith('.png'):
            filename = filename[:-4] + '.pdf'
        plt.savefig(filename, bbox_inches='tight')
        plt.close()  # Close to avoid memory issues when saving many images
    else:
        plt.show()

def save_cell_image(cell: Cell2D, output_dir: str, cell_id: str, **kwargs):
    """Save a cell image to the specified directory."""
    import os
    os.makedirs(output_dir, exist_ok=True)
    filename = os.path.join(output_dir, f"cell_{cell_id}.pdf")
    plot_cells_2d([cell], filename=filename, title=f"Cell {cell_id}")
    return filename

def plot_2d_results(lines: List[jnp.ndarray], filename: str = None):
    """Plot 2D extraction results."""
    plt.figure(figsize=(10, 10))
    
    # Plot domain boundary
    domain = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1], [-1, -1]])
    plt.plot(domain[:, 0], domain[:, 1], 'k--', alpha=0.5, label='Domain')
    
    # Plot extracted lines
    if len(lines) > 0:
        for line in lines:
            line_np = np.array(line)
            plt.plot([line_np[0, 0], line_np[1, 0]], [line_np[0, 1], line_np[1, 1]], 'r-', linewidth=2)
    
    plt.axis('equal')
    plt.grid(True, alpha=0.3)
    plt.xlabel('X')
    plt.ylabel('Y')
    plt.title(f'2D Marching Neurons Result ({len(lines)} lines)')
    plt.legend()
    
    if filename:
        # Convert PNG extension to PDF if present
        if filename.endswith('.png'):
            filename = filename[:-4] + '.pdf'
        plt.savefig(filename, bbox_inches='tight')
    plt.show()

def test_negative_wrapping():
    """Test how jnp.remainder works with negative values."""
    print("=== TESTING NEGATIVE WRAPPING ===")
    
    test_values = [-2*jnp.pi, -3*jnp.pi/2, -jnp.pi, -jnp.pi/2, -jnp.pi/4, 0, jnp.pi/4, jnp.pi/2, jnp.pi, 3*jnp.pi/2, 2*jnp.pi]
    
    for x in test_values:
        wrapped = jnp.remainder(x, 2*jnp.pi)
        sin_actual = jnp.sin(x)
        print(f"x={x:6.3f} -> wrapped={wrapped:6.3f}, sin(x)={sin_actual:6.3f}")
        
    print("\nBreakpoints:", jnp.array([jnp.pi/4, jnp.pi/2, 3*jnp.pi/4, 5*jnp.pi/4, 3*jnp.pi/2, 7*jnp.pi/4]))

def test_offset_calculation():
    """Test which offset calculation is correct."""
    print("=== TESTING OFFSET CALCULATION ===")
    
    sin_act = SinActivation2D()
    
    # Test case: simple range that should give a clear offset
    lower = jnp.array(-jnp.pi/2)
    upper = jnp.array(-jnp.pi/4)
    
    seg_idx, bps, offset = sin_act.query_single(lower, upper)
    print(f"Range: [{lower:.3f}, {upper:.3f}]")
    print(f"Segment idx: {seg_idx}, bps: {bps}, offset: {offset:.3f}")
    
    if seg_idx != -99:
        slopes, intercepts = sin_act.get_slopes_intercepts(jnp.array([seg_idx]))
        print(f"Slope: {slopes[0]:.6f}, intercept: {intercepts[0]:.6f}")
        
        # Test what the piecewise linear function gives at the offset
        mid = (lower + upper) / 2
        actual_sin_mid = jnp.sin(mid)
        approx_sin_offset = slopes[0] * jnp.remainder(offset, 2*jnp.pi) + intercepts[0]
        approx_sin_mid = slopes[0] * jnp.remainder(mid, 2*jnp.pi) + intercepts[0]
        
        print(f"Mid point: {mid:.3f}")
        print(f"Actual sin(mid): {actual_sin_mid:.6f}")
        print(f"Approx sin(mid): {approx_sin_mid:.6f}")
        print(f"Approx sin(offset): {approx_sin_offset:.6f}")
        
        # The offset should be where the hyperplane intersects the piecewise linear approximation
        # So sin(offset) should equal the hyperplane value at that point
        print(f"Expected: hyperplane should pass through (offset={offset:.3f}, sin_value={approx_sin_offset:.6f})")

def debug_sin_activation():
    """Debug Sin activation specifically."""
    print("=== DEBUGGING SIN ACTIVATION ===")
    
    sin_act = SinActivation2D()
    
    # Test segment indexing, especially for negative values
    test_cases = [
        (-2*jnp.pi, -3*jnp.pi/2),   # Very negative range
        (-jnp.pi, -jnp.pi/2),       # Negative range
        (-jnp.pi/2, jnp.pi/2),      # Crossing zero
        (0.0, jnp.pi/4),            # Positive range
        (jnp.pi/4, jnp.pi/2),       # Positive range
        (-jnp.pi/4, jnp.pi/4),      # Spanning zero
    ]
    
    for i, (lower, upper) in enumerate(test_cases):
        print(f"\nTest {i+1}: range [{lower:.3f}, {upper:.3f}]")
        seg_idx, bps, offset = sin_act.query_single(lower, upper)
        print(f"  segment_idx: {seg_idx}, bps: {bps}, offset: {offset:.3f}")
        
        if seg_idx != -99:  # Valid segment index
            slopes, intercepts = sin_act.get_slopes_intercepts(jnp.array([seg_idx]))
            print(f"  slopes: {slopes[0]:.6f}, intercepts: {intercepts[0]:.6f}")
            
            # Test the actual sin values at the boundaries
            mid = (lower + upper) / 2
            actual_sin = jnp.sin(mid)
            approx_sin = slopes[0] * jnp.remainder(mid, 2*jnp.pi) + intercepts[0]
            print(f"  mid: {mid:.3f}, actual_sin: {actual_sin:.6f}, approx_sin: {approx_sin:.6f}")
    
    return

def debug_simple_case():
    """Debug a very simple case to isolate issues."""
    print("=== DEBUGGING SIMPLE CASE ===")
    
    # Create a simple cell
    ops = [
        (jnp.array([[1.0, 0.0]], dtype=jnp.float32), jnp.array([0.0], dtype=jnp.float32), 'relu'),
        (jnp.array([[1.0]], dtype=jnp.float32), jnp.array([0.0], dtype=jnp.float32), 'squeeze_last')
    ]
    
    activations = {'relu': ReluActivation2D()}
    
    cell = Cell2D.create_initial(ops)
    # Set a simple square cell
    cell = replace(cell, 
                   vertices=cell.vertices.at[:4].set(jnp.array([
                       [-0.5, -0.5], [0.5, -0.5], [0.5, 0.5], [-0.5, 0.5]
                   ])),
                   vertex_count=jnp.array(4))
    
    A = ops[0][0]  # [[1.0, 0.0]]
    b = ops[0][1]  # [0.0]
    
    print(f"Cell vertices: {cell.vertices[:4]}")
    print(f"A: {A}, b: {b}")
    
    # Test SDF values
    sdf_vals = jnp.dot(cell.vertices[:4], A.T) + b
    print(f"SDF values: {sdf_vals}")
    
    # Test extraction
    extract_lines = make_extract_lines_2d(ops, activations)
    line, line_count = extract_lines(cell, A, b)
    print(f"Extracted line count: {line_count}")
    if line_count > 0:
        print(f"Extracted line: {line}")
    
    return line, line_count

def main():
    # Parse command line arguments
    parser = argparse.ArgumentParser(description='2D Marching Neurons Extraction')
    parser.add_argument('--input-path', help='Path to the network file')
    parser.add_argument('--disable-jit', '-d', action='store_true',
                        help='Disable JAX JIT compilation for debugging')
    parser.add_argument('--debug-sin', action='store_true',
                        help='Run sin activation debug tests')
    parser.add_argument('--output', '-o',
                        default='circle_2d_result.pdf',
                        help='Output filename for the plot (default: circle_2d_result.pdf)')
    parser.add_argument('--save-cells', action='store_true',
                        help='Save images of individual cells during processing')
    parser.add_argument('--cell-output-dir', 
                        default='cell_images',
                        help='Directory to save cell images (default: cell_images)')
    parser.add_argument('--save-cell-freq', type=int, default=10,
                        help='Save every Nth cell (default: 10)')
    parser.add_argument('--max-cell-images', type=int, default=100,
                        help='Maximum number of cell images to save (default: 100)')
    
    args = parser.parse_args()
    
    if args.debug_sin:
        test_negative_wrapping()
        debug_sin_activation()
        return
    
    start_time = time.time()
    
    # Load network
    input_path = args.input_path
    
    print(f"Loading network from {input_path}...")
    params = load_network_2d(input_path)
    print(f"Network loaded. Input dimension: {params['0000.dense.A'].shape[0]}")
    
    # Parse operations
    op_names = ['relu', 'squeeze_last', 'sin']
    ops = parse_ops_2d(params, op_names)
    print(f"Parsed {len(ops)} operations")
    print(f"Operations: {[(i, op[2]) for i, op in enumerate(ops)]}")
    print(f"Extraction layer index should be: {len(ops)-2}")
    
    # Create activations based on what's in the network
    activations = {
        'relu': ReluActivation2D(),
        'sin': SinActivation2D(),
    }
    
    # Create statically shaped functions
    range_fn = make_range_2d(ops, activations)
    check_fn = make_check_2d(ops, activations)
    collapse_fn = make_collapse_2d(ops, activations)
    split_fn = split_fn_2d
    extract_lines = make_extract_lines_2d(ops, activations)

    range_fn = jax.jit(range_fn)
    check_fn = jax.jit(check_fn)
    collapse_fn = jax.jit(collapse_fn)
    split_fn = jax.jit(split_fn)
    extract_lines = jax.jit(extract_lines)

    
    # JIT compile functions for performance (unless disabled for debugging)
    if not args.disable_jit:
        print("JIT compiling functions for performance...")
    else:
        print("JIT compilation disabled for debugging")
    
    # Initialize cell and queue
    cell = Cell2D.create_initial(ops)
    A, b, op_name = ops[0]
    
    queue: List[Tuple[Cell2D, jnp.ndarray, jnp.ndarray]] = [(cell, A, b)]
    lines: List[jnp.ndarray] = []
    
    print("Starting marching neurons extraction...")
    
    # Process queue
    total_processed = 0
    surface_cells = 0
    split_count = 0
    collapse_count = 0
    extract_count = 0
    saved_cell_count = 0
    os.makedirs("debug", exist_ok=True)
    done_cells = []
    while queue:
        # plot_cells_2d(queue+done_cells, lines=lines, filename=f"debug/queue_{total_processed}.pdf", title=f"Queue {total_processed}")
        cell, A, b = queue.pop()
        total_processed += 1
        
        # Check if cell contains surface
        cell, contains_surface = range_fn(cell, A, b)
        
        if contains_surface:
            
            # Check what to do with this cell
            cell, A_i, b_i, send_idx = check_fn(cell, A, b)
            
            if send_idx == 0:  # Split
                split_count += 1
                
                cell1, cell2 = split_fn(cell, A_i, b_i)
                queue.append((cell1, A, b))
                queue.append((cell2, A, b))
                split_plane = (A_i, b_i)
                # plot_cells_2d(queue+done_cells, lines=lines, split_plane=split_plane, 
                #              filename=f"debug/split_{split_count}.pdf", 
                #              title=f"Split {split_count} - Cell {total_processed}")
            elif send_idx == 1:  # Collapse
                collapse_count += 1
                cell, A, b = collapse_fn(cell, A, b)
                queue.append((cell, A, b))
            elif send_idx == 2:  # Extract
                # Don't collapse here - extraction function will do its own collapse
                done_cells.append((cell, A, b))
                extract_count += 1
                line, line_count = extract_lines(cell, A, b)
                print(f"Extract: layer_idx={cell.layer_idx}, line_count={line_count}")
                if line_count > 0:
                    lines.append(line)
        
        if len(queue) % 100 == 0 or len(queue) == 0:
            print(f"Queue: {len(queue)}, Lines: {len(lines)}, Surface: {surface_cells}/{total_processed}, S/C/E: {split_count}/{collapse_count}/{extract_count}", end='\r')
    

    plot_cells_2d(queue+done_cells, lines=lines, filename=f"debug/queue_{total_processed}.pdf", title=f"Queue {total_processed}")
    
    end_time = time.time()
    
    print(f"\nExtraction completed in {end_time - start_time:.2f} seconds")
    print(f"Extracted {len(lines)} lines")
    if args.save_cells:
        print(f"Saved {saved_cell_count} cell images to {args.cell_output_dir}")
    
    # Plot results
    plot_2d_results(lines, args.output)

if __name__ == '__main__':
    main()
