from aitlas.base.models import EarlyStopping


def test_early_stopping_triggers_on_constant_loss():
    es = EarlyStopping(patience=2, min_delta=0)
    es(0.5)
    assert es.counter == 0
    assert es.early_stop is False

    es(0.5)
    assert es.counter == 1
    assert es.early_stop is False

    es(0.5)
    assert es.counter == 2
    assert es.early_stop is True


def test_early_stopping_counts_improvement_equal_to_min_delta():
    es = EarlyStopping(patience=2, min_delta=0.5)
    es(2.0)
    es(1.5)
    assert es.best_loss == 2.0
    assert es.counter == 1
    assert es.early_stop is False

    es(1.5)
    assert es.counter == 2
    assert es.early_stop is True


def test_early_stopping_resets_counter_on_improvement():
    es = EarlyStopping(patience=2, min_delta=0)
    es(1.0)
    es(1.0)
    assert es.counter == 1

    es(0.8)
    assert es.best_loss == 0.8
    assert es.counter == 0
    assert es.early_stop is False


def test_early_stopping_stops_immediately_on_nan():
    es = EarlyStopping(patience=3, min_delta=0)
    es(0.5)
    es(float("nan"))
    assert es.early_stop is True
