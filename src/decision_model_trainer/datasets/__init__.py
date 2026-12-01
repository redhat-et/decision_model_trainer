from .base import DecisionDatasetAdapter
from .defect_spectrum import DefectSpectrum
from .openai_moderation_dataset import OpenAIModerationDataset

DATASET_ADAPTERS: dict[str, type[DecisionDatasetAdapter]] = {
    DefectSpectrum.name: DefectSpectrum,
    OpenAIModerationDataset.name: OpenAIModerationDataset,
}

__all__ = [
    "DefectSpectrum",
    "OpenAIModerationDataset",
]
