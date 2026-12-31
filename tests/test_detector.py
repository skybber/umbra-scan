import numpy as np
from scipy.ndimage import gaussian_filter

from umbra_scan import detector as D


def block(sources):
    b = np.random.default_rng(1).normal(0, 1, (576, 576))
    s = np.zeros_like(b)
    for y, x, v in sources:
        s[y, x] += v
    return (b + gaussian_filter(s, 1.2)).astype(np.float32)


def test_noise_gives_no_detection():
    assert len(D.detect_block(block([]))) == 0


def test_point_and_trail_are_found():
    r = D.detect_block(block([(200, 200, 120)] + [(400, x, 25) for x in range(300, 315)]))
    p, t = r[r[:, 3] == 0], r[r[:, 3] > 0]
    assert (np.hypot(p[:, 0] - 200, p[:, 1] - 200) <= 1).any()
    near = t[np.hypot(t[:, 0] - 400, t[:, 1] - 307) <= 3]
    assert len(near) and min(near[0, 4], 180 - near[0, 4]) <= 15


def test_detector_is_blind():
    """The detection code must not touch shadow geometry or plate times."""
    import inspect
    from umbra_scan import stage_a, stage_a_report
    for m in (D, stage_a, stage_a_report):
        src = inspect.getsource(m)
        assert "shadow_fraction" not in src and "analysis" not in src and "import geometry" not in src
