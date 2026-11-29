"""Unit and integration tests for ml.train."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from config import LABELS_DIR, ML_CATEGORIES
from ml.predict import ExpenseClassifier
from ml.train import (
    ExpenseSample,
    MLTrainingError,
    TrainingReport,
    build_synthetic_dataset,
    format_training_report,
    load_external_dataset,
    main as train_main,
    train_and_evaluate,
)


def test_build_synthetic_dataset_balanced_and_disjoint_from_labels() -> None:
    """Verify balanced category counts, determinism, and zero vendor leakage from data/labels/."""
    samples_a = build_synthetic_dataset(samples_per_class=20, random_state=42)
    samples_b = build_synthetic_dataset(samples_per_class=20, random_state=42)

    assert len(samples_a) == 20 * len(ML_CATEGORIES)
    assert samples_a == samples_b

    counts = {cat: sum(1 for s in samples_a if s.category == cat) for cat in ML_CATEGORIES}
    assert all(count == 20 for count in counts.values())

    # Verify strict disjointness from the 22 ground-truth evaluation vendors.
    gt_vendors = {
        json.loads(p.read_text(encoding="utf-8"))["vendor"].strip().lower()
        for p in sorted(LABELS_DIR.glob("*.json"))
    }
    assert len(gt_vendors) == 22
    for sample in samples_a:
        lowered = sample.text.lower()
        for gt_vendor in gt_vendors:
            assert gt_vendor not in lowered, f"Leakage detected: {gt_vendor!r} in training sample"

    with pytest.raises(ValueError):
        build_synthetic_dataset(samples_per_class=4)
    with pytest.raises(ValueError):
        build_synthetic_dataset(samples_per_class=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        build_synthetic_dataset(random_state="42")  # type: ignore[arg-type]


def test_train_and_evaluate_gridsearch_stratified_cv_and_persistence(tmp_path: Path) -> None:
    """Verify StratifiedKFold + GridSearchCV training, metrics, unseen benchmark, and joblib save."""
    model_file = tmp_path / "models" / "expense_clf.joblib"
    report = train_and_evaluate(
        samples_per_class=20,
        cv_folds=3,
        random_state=42,
        model_path=model_file,
        save_model=True,
        eval_labels_dir=LABELS_DIR,
    )

    assert isinstance(report, TrainingReport)
    assert report.train_size == 100
    assert report.cv_folds == 3
    assert model_file.is_file()
    assert report.model_path == str(model_file)
    assert "clf__C" in report.best_params
    assert "tfidf__ngram_range" in report.best_params
    assert 0.0 <= report.best_cv_score <= 1.0
    assert 0.0 <= report.cv_accuracy <= 1.0
    assert len(report.per_class) == len(ML_CATEGORIES)
    assert sum(m.support for m in report.per_class) == 100
    assert len(report.confusion_matrix) == len(ML_CATEGORIES)
    assert sum(sum(row) for row in report.confusion_matrix) == 100
    assert report.benchmark_count == 22
    assert report.benchmark_accuracy is not None and report.benchmark_accuracy >= 0.85

    rendered = format_training_report(report)
    assert "Out-of-Fold Classification Report" in rendered
    assert "Out-of-Fold Confusion Matrix" in rendered
    assert "Unseen Ground-Truth Receipts Benchmark" in rendered

    clf = ExpenseClassifier(model_path=model_file)
    assert clf.is_loaded is True
    assert set(clf.classes) == set(ML_CATEGORIES)


def test_load_external_dataset_and_validation_errors(tmp_path: Path) -> None:
    """Verify CSV/JSON external dataset loading and error handling for invalid inputs."""
    csv_path = tmp_path / "extra.csv"
    csv_path.write_text(
        "text,category\n"
        '"Specialty Espresso Bar latte",food\n'
        '"City Electric Co monthly power",utilities\n',
        encoding="utf-8",
    )
    csv_samples = load_external_dataset(csv_path)
    assert len(csv_samples) == 2
    assert csv_samples[0].category == "food"
    assert csv_samples[1].category == "utilities"

    json_path = tmp_path / "extra.json"
    json_path.write_text(
        json.dumps(
            [
                {"vendor": "Metro Rail", "items": ["Commuter Pass"], "category": "travel"},
                {"vendor": "Workspace Pro", "items": [{"description": "Toner"}], "category": "office"},
            ]
        ),
        encoding="utf-8",
    )
    json_samples = load_external_dataset(json_path)
    assert len(json_samples) == 2
    assert json_samples[0].category == "travel"
    assert json_samples[1].category == "office"

    with pytest.raises(FileNotFoundError):
        load_external_dataset(tmp_path / "missing.csv")
    with pytest.raises(ValueError):
        load_external_dataset("")

    bad_ext = tmp_path / "bad.txt"
    bad_ext.write_text("hello", encoding="utf-8")
    with pytest.raises(MLTrainingError):
        load_external_dataset(bad_ext)

    bad_cat_csv = tmp_path / "bad_cat.csv"
    bad_cat_csv.write_text("text,category\nhello,unknown_cat\n", encoding="utf-8")
    with pytest.raises(MLTrainingError):
        load_external_dataset(bad_cat_csv)

    with pytest.raises(ValueError):
        train_and_evaluate(cv_folds=1, save_model=False)
    with pytest.raises(ValueError):
        train_and_evaluate(random_state=True, save_model=False)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        train_and_evaluate(samples="bad", save_model=False)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        train_and_evaluate(eval_labels_dir="", save_model=False)
    with pytest.raises(FileNotFoundError):
        train_and_evaluate(eval_labels_dir=tmp_path / "missing_labels_dir", save_model=False)
    with pytest.raises(MLTrainingError):
        train_and_evaluate(samples=[], save_model=False)
    with pytest.raises(MLTrainingError):
        train_and_evaluate(
            samples=[ExpenseSample("   ", "food"), ExpenseSample("flight", "travel")],
            cv_folds=2,
            save_model=False,
        )
    with pytest.raises(MLTrainingError):
        train_and_evaluate(
            samples=[ExpenseSample("coffee", "food"), ExpenseSample("flight", "travel")],
            cv_folds=3,
            save_model=False,
        )

    bad_json = tmp_path / "bad_list.json"
    bad_json.write_text(json.dumps([{"text": "coffee", "category": "food"}, 123]), encoding="utf-8")
    with pytest.raises(MLTrainingError):
        load_external_dataset(bad_json)


def test_train_cli_entrypoint(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Verify python -m ml.train CLI happy path and invalid-argument exit codes."""
    out_model = tmp_path / "cli_model.joblib"
    exit_code = train_main(
        [
            "--samples-per-class",
            "12",
            "--cv-folds",
            "3",
            "--model-out",
            str(out_model),
        ]
    )
    assert exit_code == 0
    assert out_model.is_file()
    captured = capsys.readouterr()
    assert "ML Expense Classifier Training & Evaluation Report" in captured.out
    assert "Confusion Matrix" in captured.out

    assert train_main(["--cv-folds", "1", "--no-save"]) == 1
