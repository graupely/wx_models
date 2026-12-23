import eccodes
import numpy as np
import pyproj
import pytest
import xarray as xr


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


@pytest.fixture
def write_goes():
    """Return a function that writes a satellite scan with one round cloud."""

    def write(folder, valid, cloud, kelvin, radius=0.3):
        view = {
            "perspective_point_height": 35786023.0,
            "semi_major_axis": 6378137.0,
            "semi_minor_axis": 6356752.31414,
            "longitude_of_projection_origin": -75.0,
            "sweep_angle_axis": "x",
        }
        x, y = np.linspace(-0.101332, 0.038612, 1250), np.linspace(0.128212, 0.044268, 750)
        height = view["perspective_point_height"]
        earth = pyproj.Proj(proj="geos", h=height, lon_0=-75, sweep="x",
                            a=view["semi_major_axis"], b=view["semi_minor_axis"])  # fmt: skip
        lons, lats = earth(*(np.array(v) * height for v in np.meshgrid(x, y)), inverse=True)
        cloudy = np.hypot(lats - cloud[0], lons - cloud[1]) < radius
        for product, field, values in (
            ("infrared", "CMI", np.where(cloudy, kelvin, 280.0)),
            ("mask", "BCM", np.where(np.isfinite(lats), cloudy, np.nan)),
        ):
            xr.Dataset(
                {field: (("y", "x"), values), "goes_imager_projection": ((), 0, view)},
                {"y": y, "x": x},
                {"time_coverage_start": f"{valid:%Y-%m-%dT%H}:01:17.2Z"},
            ).to_netcdf(folder / f"goes_{product}_{valid:%Y%m%d_%H}z.nc", engine="h5netcdf")

    return write
