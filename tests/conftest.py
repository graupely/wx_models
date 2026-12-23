import eccodes
import numpy as np
import pytest


@pytest.fixture
def write_grib():
    """Return a function that writes fields on a regular grid to a GRIB2 file."""

    def write(path, fields, lats, lons):
        with open(path, "wb") as file:
            for name, values in fields.items():
                message = eccodes.codes_grib_new_from_samples("regular_ll_sfc_grib2")
                settings = {
                    "Ni": len(lons),
                    "Nj": len(lats),
                    "latitudeOfFirstGridPointInDegrees": lats[0],
                    "latitudeOfLastGridPointInDegrees": lats[-1],
                    "longitudeOfFirstGridPointInDegrees": lons[0],
                    "longitudeOfLastGridPointInDegrees": lons[-1],
                    "iDirectionIncrementInDegrees": lons[1] - lons[0],
                    "jDirectionIncrementInDegrees": lats[0] - lats[1],
                    "shortName": name,
                    "bitsPerValue": 24,
                }
                for key, value in settings.items():
                    eccodes.codes_set(message, key, value)
                eccodes.codes_set_values(message, np.asarray(values, dtype=float).ravel())
                eccodes.codes_write(message, file)
                eccodes.codes_release(message)

    return write
