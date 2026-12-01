import csv

import pytest


from golewm.utils import harden_logger_save


def _logger_cls():
    from stable_pretraining.registry.logger import RegistryLogger

    class Hardened(RegistryLogger):
        pass

    return harden_logger_save(Hardened, retries=3, delay=0.0)


def _read_rows(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def test_transient_eagain_is_retried_without_corrupting_csv(tmp_path):
    logger = _logger_cls()(run_dir=tmp_path, run_id="t")
    logger.log_metrics({"a": 1.0}, step=0)
    logger.save()
    writer = logger._experiment
    real_save = type(writer).save
    calls = {"n": 0}

    def flaky_save(self):
        calls["n"] += 1
        if calls["n"] == 1:
            with open(self.metrics_file_path, "a") as f:
                f.write("1,partial")  # interrupted append: no newline
            raise BlockingIOError(11, "write could not complete without blocking")
        return real_save(self)

    type(writer).save = flaky_save
    try:
        logger.log_metrics({"a": 2.0}, step=1)
        logger.save()
    finally:
        type(writer).save = real_save
    rows = _read_rows(writer.metrics_file_path)
    assert [float(r["a"]) for r in rows] == [1.0, 2.0]
    assert calls["n"] == 2


def test_persistent_failure_skips_flush_and_keeps_rows(tmp_path, capsys):
    logger = _logger_cls()(run_dir=tmp_path, run_id="t")
    writer = logger._experiment
    real_save = type(writer).save

    def broken_save(self):
        raise BlockingIOError(11, "write could not complete without blocking")

    type(writer).save = broken_save
    try:
        logger.log_metrics({"a": 1.0}, step=0)
        logger.save()  # must not raise
    finally:
        type(writer).save = real_save
    assert "skipping this flush" in capsys.readouterr().err
    logger.save()  # buffered row goes out with the next flush
    assert [float(r["a"]) for r in _read_rows(writer.metrics_file_path)] == [1.0]


def test_harden_is_idempotent():
    cls = _logger_cls()
    first = cls.save
    harden_logger_save(cls)
    assert cls.save is first


def test_non_os_errors_still_raise(tmp_path):
    logger = _logger_cls()(run_dir=tmp_path, run_id="t")
    writer = logger._experiment
    real_save = type(writer).save

    def bad_save(self):
        raise ValueError("bug")

    type(writer).save = bad_save
    try:
        logger.log_metrics({"a": 1.0}, step=0)
        with pytest.raises(ValueError):
            logger.save()
    finally:
        type(writer).save = real_save
