import numpy as np

from speedvision.speed import MS_TO_KMH, SpeedEstimator, interpolate_crossing


def simulate(v_kmh, fps=25.0, L=30.0, noise=0.0, start_y=-5.0, seed=0):
    rng = np.random.default_rng(seed)
    est = SpeedEstimator(length_m=L, width_m=10.0)
    v = v_kmh / MS_TO_KMH
    t = 0.0
    y = start_y
    while y < L + 5:
        yn = y + rng.normal(0, noise)
        est.update(t, np.array([1]), np.array([2]), np.array([[5.0, yn]]))
        t += 1 / fps
        y = start_y + v * t
    return est


def test_interpolate_crossing():
    assert interpolate_crossing(0.0, -1.0, 1.0, 1.0, 0.0) == 0.5
    assert interpolate_crossing(0.0, 1.0, 1.0, 2.0, 0.0) is None


def test_constant_speed_exact():
    # Xe 50 km/h: noi suy cho ket qua gan nhu chinh xac du cat vach giua 2 frame
    est = simulate(50)
    assert len(est.results) == 1
    r = est.results[0]
    assert abs(r.v_a_kmh - 50) < 0.01
    assert abs(r.v_b_kmh - 50) < 0.01


def test_frame_counting_would_be_worse():
    # So sanh: dem frame nguyen (khong noi suy) cho sai so lon hon
    fps, L, v = 25.0, 30.0, 70 / MS_TO_KMH
    start = -0.37
    n_in = int(np.ceil((0 - start) / v * fps))
    n_out = int(np.ceil((L - start) / v * fps))
    v_count = L / ((n_out - n_in) / fps) * MS_TO_KMH
    est = simulate(70, fps=fps, L=L, start_y=start)
    assert abs(est.results[0].v_a_kmh - 70) <= abs(v_count - 70) + 1e-9


def test_noise_regression_close():
    est = simulate(60, noise=0.3, seed=1)
    r = est.results[0]
    assert abs(r.v_b_kmh - 60) < 3
    assert abs(r.v_a_kmh - 60) < 6


def test_reverse_direction():
    est = SpeedEstimator(length_m=20.0, width_m=10.0)
    v = 40 / MS_TO_KMH
    for i in range(80):
        t = i / 25
        est.update(t, np.array([7]), np.array([5]), np.array([[3.0, 25 - v * t]]))
    assert abs(est.results[0].v_a_kmh - 40) < 0.01


def test_outside_lateral_ignored():
    est = SpeedEstimator(length_m=20.0, width_m=4.0)
    for i in range(80):
        t = i / 25
        est.update(t, np.array([3]), np.array([2]), np.array([[20.0, -2 + 15 * t]]))
    assert est.results == []
