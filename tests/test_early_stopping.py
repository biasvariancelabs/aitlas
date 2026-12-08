from types import SimpleNamespace

import torch
from torch import nn

from aitlas.base import models
from aitlas.base.models import BaseModel, EarlyStopping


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


def test_reset_forgets_the_previous_run():
    es = EarlyStopping(patience=2, min_delta=0.1)
    for loss in (1.0, 1.0, 1.0):
        es(loss)
    assert es.early_stop is True

    es.reset()
    assert (es.counter, es.best_loss, es.early_stop) == (0, None, False)
    assert (es.patience, es.min_delta) == (2, 0.1)


class StubModel(BaseModel):
    """Runs the real BaseModel.fit loop with stubbed training and validation steps: each epoch
    returns the next validation loss from a list, so a test decides when early stopping fires."""

    def __init__(self, val_losses):
        nn.Module.__init__(self)
        self.config = SimpleNamespace(evaluate_train_every_n_epochs=10**6)
        self.device = torch.device("cpu")
        self.model = nn.Linear(1, 1)
        self.metrics = []
        self.running_metrics = SimpleNamespace(reset=lambda: None, get_scores=lambda metrics: {})
        self.log_loss = True
        self.criterion = None
        self.optimizer = None
        self.lr_scheduler = None
        self.early_stopping = EarlyStopping(patience=2)
        self.val_losses = list(val_losses)
        self.epochs_run = 0

    def allocate_device(self, opts=None):
        pass

    def train_epoch(self, epoch, dataloader, optimizer, criterion, iterations_log):
        self.epochs_run += 1
        return 1.0

    def evaluate_model(self, dataloader, criterion=None, description=""):
        return self.val_losses.pop(0)

    def log_metrics(self, *args, **kwargs):
        pass

    def save_model(self, *args, **kwargs):
        pass


DATA = SimpleNamespace(dataloader=lambda: [None], get_labels=lambda: [])


def test_fit_starts_each_run_with_fresh_early_stopping(tmp_path, monkeypatch):
    monkeypatch.setattr(models, "save_best_model", lambda *args, **kwargs: None)
    # the first run plateaus, so early stopping ends it after 3 of 5 epochs; the second improves
    model = StubModel([1.0, 1.0, 1.0] + [0.9, 0.8, 0.7, 0.6, 0.5])

    model.fit(DATA, epochs=5, model_directory=str(tmp_path), val_dataset=DATA, run_id="first")
    assert model.epochs_run == 3
    assert model.early_stopping.early_stop is True

    model.fit(DATA, epochs=5, model_directory=str(tmp_path), val_dataset=DATA, run_id="second")
    assert model.epochs_run == 3 + 5
    assert model.early_stopping.early_stop is False
    assert model.early_stopping.best_loss == 0.5


def test_resuming_after_early_stopping_continues_training(tmp_path, monkeypatch):
    monkeypatch.setattr(models, "save_best_model", lambda *args, **kwargs: None)
    model = StubModel([0.9, 0.8, 0.7])
    checkpoint = tmp_path / "checkpoint.pth.tar"
    torch.save(
        {
            "state_dict": model.model.state_dict(),
            "epoch": 2,
            "loss": 1.0,
            "start": 0,
            "id": "resumed",
            "early_stopping": {"counter": 2, "best_loss": 1.0, "early_stop": True},
        },
        checkpoint,
    )

    model.fit(
        DATA,
        epochs=5,
        model_directory=str(tmp_path),
        resume_model=str(checkpoint),
        val_dataset=DATA,
    )
    assert model.epochs_run == 3  # epochs 2, 3 and 4
    assert model.early_stopping.early_stop is False
    assert model.early_stopping.best_loss == 0.7
