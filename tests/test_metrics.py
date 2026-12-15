import numpy as np

from ecgstudy.metrics import multiclass_metrics


def test_multiclass_metrics_report_precision_recall_f1_and_support_for_every_class():
    y_true = np.repeat(np.arange(5, dtype=np.int64), 20)
    y_pred = y_true.copy()
    result = multiclass_metrics(y_true, y_pred)

    for class_name in ("N", "S", "V", "F", "Q"):
        assert result["precision"][class_name] == 1.0
        assert result["recall"][class_name] == 1.0
        assert result["f1"][class_name] == 1.0
        assert result["support"][class_name] == 20

    assert result["macro_f1_4"] == 1.0
    assert result["macro_f1_5"] == 1.0
