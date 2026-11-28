"""Numerical tolerances shared by MuJoCo model binding and screening."""

CLOSURE_TOL = 2e-6  # metres/radians; rounded CAD transforms
PENETRATION_TOL = 1e-5  # metres; reject forbidden penetration, allow tiny roundoff
DYNAMIC_WELD_POSITION_TOL = 5e-4
DYNAMIC_WELD_ANGLE_TOL = 4e-3
HINGE_VECTOR_TOL = 1e-10
MODEL_REFERENCE_TOL = 1e-12
MODEL_GEOMETRY_TOL = 1e-7
