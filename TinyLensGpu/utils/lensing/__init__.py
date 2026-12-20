"""Lensing operation utilities."""

from .mixture_cdf import MixtureCDFConfig
from .unstructured import UnstructuredConfig, UnstructuredGrid
from .mapping import (
    dense_mapping_from_weights_indices,
    lens_mapping_operator_from,
    lens_mapping_operator_bilinear_from,
    source_spatial_gradient,
    UniformSourceGrid,
    build_source_grid,
    build_lens_mapping_matrix,
    make_square_bbox,
    source_bbox_from_center_reff,
    infer_source_bbox,
)
from .point_source_solver import (
    solve_lens_equation_optimization_core,
    solve_lens_equation_mesh_refine_core,
    solve_lens_equation_optimization,
    solve_lens_equation_mesh_refine,
    post_process_images,
    select_unique_images_fixed,
    build_permutation_indices,
    min_assignment_chi2,
)
from .critical_line import (
    compute_jacobian_det,
    find_critical_lines,
    find_caustics,
    compute_critical_and_caustics,
)
from .arc_mask import build_lensed_arc_mask, build_position_guided_annular_mask

__all__ = [
    'dense_mapping_from_weights_indices',
    'lens_mapping_operator_from',
    'lens_mapping_operator_bilinear_from',
    'source_spatial_gradient',
    'UniformSourceGrid',
    'UnstructuredGrid',
    'UnstructuredConfig',
    'MixtureCDFConfig',
    'build_source_grid',
    'build_lens_mapping_matrix',
    'make_square_bbox',
    'source_bbox_from_center_reff',
    'infer_source_bbox',
    'solve_lens_equation_optimization_core',
    'solve_lens_equation_mesh_refine_core',
    'solve_lens_equation_optimization',
    'solve_lens_equation_mesh_refine',
    'post_process_images',
    'select_unique_images_fixed',
    'build_permutation_indices',
    'min_assignment_chi2',
    'compute_jacobian_det',
    'find_critical_lines',
    'find_caustics',
    'compute_critical_and_caustics',
    'build_lensed_arc_mask',
    'build_position_guided_annular_mask',
]
