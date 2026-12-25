import pytest

from aitlas.metrics import CompositeMetric, F1ScoreSample, IoU


Y_TRUE = [[[1, 1], [0, 0]]]
Y_PRED = [[[1, 0], [0, 0]]]


def test_composite_metric_is_the_weighted_sum():
    metric = CompositeMetric(metrics=[IoU(), F1ScoreSample()], weights=[0.25, 0.75])
    expected = 0.25 * IoU().calculate(Y_TRUE, Y_PRED) + 0.75 * F1ScoreSample().calculate(
        Y_TRUE, Y_PRED
    )
    assert metric.calculate(Y_TRUE, Y_PRED) == pytest.approx(expected)


def test_composite_metric_can_be_calculated_more_than_once():
    metric = CompositeMetric(metrics=[IoU(), F1ScoreSample()], weights=[0.5, 0.5])
    first = metric.calculate(Y_TRUE, Y_PRED)
    second = metric.calculate(Y_TRUE, Y_PRED)
    assert first > 0
    assert second == pytest.approx(first)
