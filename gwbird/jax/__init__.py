"""JAX implementation of the GWBird response functions (optional backend).

Importing this subpackage enables 64-bit floats in JAX globally: the overlap
reduction functions involve strong cancellations (e.g. the LISA/ET T channel at
low frequency) and are not accurate in float32.
"""

try:
    import jax
except ImportError as err:  # pragma: no cover
    raise ImportError(
        "gwbird.jax requires JAX. Install it with: pip install 'gwbird[jax]'"
    ) from err

jax.config.update("jax_enable_x64", True)
