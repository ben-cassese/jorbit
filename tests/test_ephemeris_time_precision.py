"""Ephemeris lookups from (time_reference, relative_time) must not round to one float64 JD."""

import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np
from astropy.time import Time

from jorbit.ephemeris import Ephemeris


def test_two_part_time_is_smooth() -> None:
    """Jupiter sampled every 1e-4 d should scatter < 1e-14 AU about a smooth fit.

    A single float64 JD near 2.46e6 is only good to ~4.7e-10 d, which jitters
    Jupiter's position by ~1e-12 AU and drives IAS15's step controller to its floor.
    """
    eph = Ephemeris(ssos="default planets")
    t_ref = jnp.asarray(Time("2018-07-01").tdb.jd)
    rel = jnp.linspace(-1000.0, -1000.0 + 0.02, 201)

    two_part = jax.vmap(lambda r: eph.processor.state(t_ref, r)[0][6])(rel)
    summed = jax.vmap(lambda r: eph.processor.state(t_ref + r)[0][6])(rel)

    x = np.asarray(rel - rel[0])
    for pos, bound in ((two_part, 1e-14), (summed, None)):
        resid = [
            np.std(np.asarray(pos[:, k]) - np.polyval(np.polyfit(x, pos[:, k], 6), x))
            for k in range(3)
        ]
        if bound is not None:
            assert max(resid) < bound
        else:
            # sanity check that the test can see the rounding it guards against
            assert max(resid) > 1e-13

    # both forms describe the same time, up to that rounding
    assert jnp.max(jnp.abs(two_part - summed)) < 1e-11
