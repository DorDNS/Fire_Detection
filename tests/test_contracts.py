import inspect

import numpy as np
import pytest

from src.contracts import LocalInputs, SimulationResult, make_detection
from src.utils.geo import make_local_grid
from src.utils.provenance import fire_observation


def _inputs(**kw):
    g = make_local_grid(-0.58, 44.84, half_size_km=2, cell_size_m=250)
    base = dict(grid=g, fuel=np.ones(g.shape, int), slope_deg=np.zeros(g.shape),
                aspect_deg=np.zeros(g.shape), wind_speed_ms=5.0, wind_dir_deg=270.0,
                temperature_c=30.0, relative_humidity_pct=25.0)
    base.update(kw)
    return LocalInputs(**base)


def test_local_inputs_valid():
    _inputs().validate()


@pytest.mark.parametrize("kw", [{"relative_humidity_pct": 120.0}, {"wind_speed_ms": -1.0},
                                {"wind_dir_deg": 360.0}, {"fuel": np.ones((3, 3), int)}])
def test_local_inputs_invalid(kw):
    with pytest.raises(ValueError):
        _inputs(**kw).validate()


def _result(nested=True):
    shape = (4, 4)
    m1 = np.zeros(shape, bool); m1[1, 1] = True
    m3 = m1.copy(); m3[1, 2] = True
    m6 = m3.copy(); m6[2, 2] = True
    if not nested:
        m3 = np.zeros(shape, bool)
    return SimulationResult("id", "2026-01-01T00:00:00+00:00", "FR", 250.0, (1, 1),
                            {1: m1, 3: m3, 6: m6}, {1: 6.25, 3: 12.5, 6: 18.75},
                            {1: None, 3: 90.0, 6: 90.0}, {}, {})


def test_simulation_result_nested_horizons():
    _result().validate()
    with pytest.raises(ValueError):
        _result(nested=False).validate()


def test_detection_contract():
    obs = fire_observation("image_upload", None, "smoke", 0.7)
    d = make_detection(obs, [1, 2, 30, 40], (640, 480))
    assert d["class"] == "smoke" and d["bbox_xyxy"] == [1.0, 2.0, 30.0, 40.0]
    assert d["geolocation_status"] == "unknown"


def test_public_interfaces_exist_with_stable_signatures():
    from src.data.local_inputs import load_local_inputs
    from src.models.detection.predict import predict
    from src.models.spread.simulate import simulate
    assert list(inspect.signature(predict).parameters)[:2] == ["image", "conf_thresholds"]
    assert list(inspect.signature(simulate).parameters)[:3] == ["inputs", "ignition_rowcol", "horizons_hours"]
    assert list(inspect.signature(load_local_inputs).parameters) == ["grid", "start_time_utc"]
