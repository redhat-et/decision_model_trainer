from pathlib import Path
from types import SimpleNamespace

import pytest

from decision_model_trainer import training
from decision_model_trainer.config import TrainingConfig


def test_load_yaml_reads_mapping(tmp_path):
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        "model: {}\ndatasets:\n  - dataset: example\n    name: default\nseed: 42\n",
        encoding="utf-8",
    )

    config = training.load_yaml(config_path)

    assert config.datasets[0].dataset == "example"
    assert config.seed == 42


def test_load_yaml_rejects_missing_file(tmp_path):
    with pytest.raises(ValueError, match="does not exist"):
        training.load_yaml(tmp_path / "missing.yaml")


def test_load_yaml_rejects_non_mapping(tmp_path):
    config_path = tmp_path / "config.yaml"
    config_path.write_text("- item\n", encoding="utf-8")

    with pytest.raises(TypeError, match="must be a mapping"):
        training.load_yaml(config_path)


def test_config_resolves_defaults_and_allows_training_arguments():
    config = TrainingConfig.model_validate(
        {
            "model": {},
            "datasets": [{"dataset": "example", "name": "default"}],
            "training": {"num_train_epochs": 2, "optim": "adamw_torch"},
        }
    )

    assert config.output == Path("outputs")
    assert config.seed == 3407
    assert config.training.per_device_train_batch_size == 8
    assert config.training.max_steps == 60
    assert config.training.num_train_epochs == 2
    assert config.model_dump_json()


def test_config_requires_training_inputs():
    with pytest.raises(ValueError, match="datasets"):
        TrainingConfig.model_validate({"model": {}, "datasets": []})

    with pytest.raises(ValueError, match="dataset"):
        TrainingConfig.model_validate(
            {
                "model": {},
                "datasets": [{}],
            }
        )


def test_resolve_device_honors_explicit_value():
    assert training.resolve_device({"device": "cpu"}) == "cpu"


@pytest.mark.parametrize(
    ("cuda", "mps", "expected"),
    [(True, False, "cuda"), (False, True, "mps"), (False, False, "cpu")],
)
def test_resolve_device_auto_detects_backend(monkeypatch, cuda, mps, expected):
    import torch

    monkeypatch.setattr(torch.cuda, "is_available", lambda: cuda)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: mps)

    assert training.resolve_device({}) == expected


def test_gpu_memory_tracker_reports_stage_and_overall_peaks(monkeypatch):
    import torch

    calls = []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(
        torch.cuda,
        "reset_peak_memory_stats",
        lambda device: calls.append(("reset", device)),
    )
    monkeypatch.setattr(
        torch.cuda, "synchronize", lambda device: calls.append(("sync", device))
    )
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda device: SimpleNamespace(total_memory=4 * 2**30),
    )
    allocated_peaks = iter([2**30, 4 * 2**30])
    reserved_peaks = iter([3 * 2**30, 5 * 2**30])
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda device: next(allocated_peaks))
    monkeypatch.setattr(torch.cuda, "max_memory_reserved", lambda device: next(reserved_peaks))

    tracker = training._GpuMemoryTracker("cuda:1")
    tracker.begin_stage()
    first = tracker.end_stage("training")
    tracker.begin_stage()
    second = tracker.end_stage("evaluation")

    assert first == {
        "gpu_memory_peak_training_allocated_bytes": float(2**30),
        "gpu_memory_peak_training_reserved_bytes": float(3 * 2**30),
    }
    assert second == {
        "gpu_memory_peak_evaluation_allocated_bytes": float(4 * 2**30),
        "gpu_memory_peak_evaluation_reserved_bytes": float(5 * 2**30),
    }
    assert tracker.overall_metrics() == {
        "gpu_memory_total_bytes": float(4 * 2**30),
        "gpu_memory_peak_allocated_bytes": float(4 * 2**30),
        "gpu_memory_peak_reserved_bytes": float(5 * 2**30),
    }
    assert calls == [
        ("reset", "cuda:1"),
        ("sync", "cuda:1"),
        ("reset", "cuda:1"),
        ("sync", "cuda:1"),
    ]


def test_gpu_memory_peak_metrics_are_omitted_without_cuda():
    tracker = training._GpuMemoryTracker("cpu")
    tracker.begin_stage()
    assert tracker.end_stage("training") == {}
    assert tracker.overall_metrics() == {}


def test_load_dataset_uses_local_path(tmp_path, monkeypatch):
    dataset_path = tmp_path / "dataset"
    dataset_path.mkdir()

    class DatasetModule:
        @staticmethod
        def load_dataset(**kwargs):
            return kwargs

    monkeypatch.setitem(__import__("sys").modules, "datasets", DatasetModule)

    result = training.load_dataset(
        {"dataset": str(dataset_path), "train_split": "test"}
    )

    assert result == {"path": str(dataset_path), "split": "test"}


def test_load_dataset_passes_local_file_to_loader(tmp_path, monkeypatch):
    dataset_path = tmp_path / "dataset.jsonl"
    dataset_path.write_text('{"value": 1}\n', encoding="utf-8")

    class DatasetModule:
        @staticmethod
        def load_dataset(**kwargs):
            return kwargs

    monkeypatch.setitem(__import__("sys").modules, "datasets", DatasetModule)

    result = training.load_dataset({"dataset": str(dataset_path)})

    assert result == {"path": str(dataset_path), "split": "train"}


def test_load_dataset_can_override_configured_split(monkeypatch):
    calls = []

    class DatasetModule:
        @staticmethod
        def load_dataset(**kwargs):
            calls.append(kwargs)
            return kwargs

    monkeypatch.setitem(__import__("sys").modules, "datasets", DatasetModule)

    result = training.load_dataset(
        {"dataset": "org/data", "train_split": "train"}, split="test"
    )

    assert result == {"path": "org/data", "split": "test"}
    assert calls == [{"path": "org/data", "split": "test"}]


def test_report_accuracy_reports_each_dataset():
    calls = []

    class FastDecisionModel:
        @staticmethod
        def evaluate(model, tokenizer, items):
            calls.append((model, tokenizer, items))
            return {"accuracy": len(items) / 10, "ece": len(items) / 100}

    messages = []
    result = training.report_accuracy(
        FastDecisionModel,
        "model",
        "tokenizer",
        {"train": [1, 2], "eval": [3], "test": [4, 5, 6]},
        "after_lora",
        messages.append,
    )

    assert result == {
        "train": {"accuracy": 0.2, "ece": 0.02},
        "eval": {"accuracy": 0.1, "ece": 0.01},
        "test": {"accuracy": 0.3, "ece": 0.03},
    }
    assert calls == [
        ("model", "tokenizer", [1, 2]),
        ("model", "tokenizer", [3]),
        ("model", "tokenizer", [4, 5, 6]),
    ]
    assert messages == [
        "after_lora train accuracy: 0.2000, ece: 0.0200",
        "after_lora eval accuracy: 0.1000, ece: 0.0100",
        "after_lora test accuracy: 0.3000, ece: 0.0300",
    ]


def test_load_model_passes_model_configuration(monkeypatch):
    calls = {}

    class FastDecisionModel:
        @staticmethod
        def from_pretrained(**kwargs):
            calls.update(kwargs)
            return "model", "tokenizer"

    monkeypatch.setitem(
        __import__("sys").modules,
        "unsloth",
        SimpleNamespace(FastDecisionModel=FastDecisionModel),
    )

    result = training.load_model(
        {"model": {"name": "test/model", "max_seq_length": 512, "load_in_4bit": False}}
    )

    assert result == (FastDecisionModel, "model", "tokenizer")
    assert calls == {
        "model_name": "test/model",
        "max_seq_length": 512,
        "load_in_4bit": False,
    }


def test_save_model_uses_save_pretrained(tmp_path):
    calls = []

    model = SimpleNamespace(
        save_pretrained=lambda output_path: calls.append(output_path),
        save_pretrained_gguf=lambda *_args: pytest.fail("GGUF save should not be used"),
    )
    tokenizer = object()
    config = {}

    training.save_model(model, tokenizer, tmp_path, config)

    assert calls == [tmp_path]


def test_save_model_uses_merged_when_save_pretrained_is_missing(tmp_path):
    calls = []

    class Model:
        def save_pretrained_merged(self, output_path, tokenizer, *, save_method):
            calls.append((output_path, tokenizer, save_method))

    tokenizer = object()
    config = {}

    training.save_model(Model(), tokenizer, tmp_path, config)

    assert calls == [(tmp_path, tokenizer, "merged_16bit")]
