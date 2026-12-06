import pytest

from airbnb_ops.serving.benchmark import render_report, render_table, run_benchmark

RECORDS = [{"accommodates": i} for i in range(100)]


class FakeClock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now


def _post_factory(clock, overhead=0.010, per_record=0.001, status=200):
    calls = []

    def post(path, payload):
        calls.append(path)
        n = len(payload["records"]) if "records" in payload else 1
        clock.now += overhead + per_record * n
        return status, {}

    post.calls = calls
    return post


def test_the_batch_wins_by_the_fixed_overhead_it_avoids():
    clock = FakeClock()
    post = _post_factory(clock)
    result = run_benchmark(post, RECORDS, clock=clock)
    assert result.single_total_s == pytest.approx(100 * 0.011)  # 100 calls, each 10 ms + 1 ms
    assert result.batch_total_s == pytest.approx(0.010 + 0.1)  # one call, 10 ms + 100 x 1 ms
    assert result.single_ms_per_prediction == pytest.approx(11.0)
    assert result.batch_ms_per_prediction == pytest.approx(1.1)
    assert result.speedup == pytest.approx(10.0) and result.errors == 0


def test_the_calls_use_the_right_paths_and_warm_up_is_not_timed():
    clock = FakeClock()
    post = _post_factory(clock)
    run_benchmark(post, RECORDS, repeats=2, warmup=3, clock=clock, batch_path="/predict/batch")
    paths = post.calls
    assert paths.count("/predict") == 3 + 100  # warm-up singles + the timed singles
    assert paths.count("/predict/batch") == 1 + 2  # warm-up batch + two timed repeats


def test_the_median_of_the_batch_repeats_is_reported():
    clock = FakeClock()
    durations = iter([0.5, 0.1, 0.1, 0.1, 0.1, 0.1, 0.9])  # last values are the timed repeats

    def post(path, payload):
        if "records" in payload:
            clock.now += next(durations)
        else:
            clock.now += 0.001
        return 200, {}

    result = run_benchmark(post, RECORDS[:5], repeats=5, warmup=0, clock=clock)
    assert result.batch_total_s == pytest.approx(0.1)  # median, not the 0.9 outlier


def test_errors_are_counted_instead_of_hidden():
    clock = FakeClock()
    result = run_benchmark(_post_factory(clock, status=503), RECORDS[:10], clock=clock)
    assert result.errors > 0


def test_no_records_is_an_error():
    with pytest.raises(ValueError, match="no records"):
        run_benchmark(lambda p, b: (200, {}), [])


def test_the_table_and_report_show_both_modes_and_the_speed_up():
    clock = FakeClock()
    result = run_benchmark(_post_factory(clock), RECORDS, clock=clock)
    table = render_table(result)
    for needle in ("100 single calls", "1 batch call", "Total time (s)",
                   "Time per prediction (ms)"):
        assert needle in table
    report = render_report(result, "http://localhost:8000")
    assert "10.0 times faster" in report and "http://localhost:8000" in report
