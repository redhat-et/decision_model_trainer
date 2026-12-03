import json
from pathlib import Path
import random

import pandas as pd
from datasets import Dataset
from huggingface_hub import snapshot_download

from decision_model_trainer.datasets.base import DecisionDatasetAdapter


class DefectSpectrum(DecisionDatasetAdapter):
    name = "DefectSpectrum/Defect_Spectrum"

    def load_data_for_product(self, product_name: str, product_path: Path):
        """Load the train and test data for a given product."""
        # Map defects to images
        directories = [d for d in product_path.glob("*") if d.is_dir()]
        if len(directories) == 0:
            raise ValueError(f"No files found in folder {product_path}")

        defect_type2images = {d.name: list(d.glob("*")) for d in directories}
        defect_types = list(defect_type2images.keys())

        # Create training dataset
        # Ensure that there are some examples from each defect type in training
        train_rows = []
        test_rows = []
        for defect_type, images in defect_type2images.items():
            rows = []
            for image_path in images:
                state = {
                    "product_name": product_name,
                    "prompt": "Inspect this product image."
                }
                if len(defect_types) == 2:
                    questions = {
                        "defect": {
                            "type": "noul",
                            "instructions": "Is this item defective?",
                        }
                    }
                    gold = {
                        "defect": {
                            "confidence": 1.0,
                            "label": "true" if defect_type == "defective" else "false",
                            "probabilities": {
                                "true": 1.0 if defect_type == "defective" else 0.0,
                                "false": 0.0 if defect_type == "defective" else 1.0
                            },
                            "type": "choice"
                        }
                    }
                else:
                    questions = {
                        "defect": {
                            "type": "choice",
                            "instructions": "Are any of the following defects present in this item?",
                            "criteria": defect_types,
                        }
                    }
                    gold = {
                        "defect": {
                            "confidence": 1.0,
                            "label": defect_type,
                            "probabilities": {
                                choice: 1.0 if choice == defect_type else 0.0
                                for choice in defect_types
                            },
                            "type": "choice"
                        }
                    }
                row = {
                    "state": json.dumps(state),
                    "images": [{"path": str(image_path)}],
                    "questions": json.dumps(questions),
                    "gold": json.dumps(gold),
                }
                rows.append(row)

            # Split into train and test, at least 2 examples of each defect in train
            random.seed(42)
            random.shuffle(rows)
            split_idx = max(int(len(rows) * 0.8), 2)
            train_rows.extend(rows[:split_idx]) 
            test_rows.extend(rows[split_idx:])
            
        return train_rows, test_rows


    def load_data(self, *, name: str | None = None, split: str | None = None):
        """Load dataset into a pandas DataFrame."""
        if name is None:
            raise ValueError(f"'name' must be provided for dataset {self.name}")
        if name != "DS-MVTec":
            raise ValueError(f"Unsupported dataset name {name}. Only 'DS-MVTec' is supported.")
        if split is not None and split not in ("train", "test"):
            raise ValueError(f"'split' must be 'train' or 'test' for dataset {self.name}")

        # Download the named dataset
        allow_patterns = name.rstrip("/") + "/**"
        try:
            local_path = snapshot_download(
                repo_id=self.name,
                repo_type="dataset",
                allow_patterns=allow_patterns
            )
        except Exception as e:
            raise ValueError(f"Failed to download dataset {self.name} path {name}") from e
        
        dataset_path = Path(local_path, name)
        if not dataset_path.is_dir():
            raise ValueError(f"Failed to fetch data")

        # Fetch dataset rows for each product
        train = []
        test = []
        for product_dir in dataset_path.glob("*"):
            if product_dir.is_dir():
                product_name = product_dir.name
                product_path = product_dir / "image"
                train_rows, test_rows = self.load_data_for_product(product_name, product_path)
                train.extend(train_rows)
                test.extend(test_rows)

        if split == "test":
            self.dataset = Dataset.from_list(test)
        else:
            self.dataset = Dataset.from_list(train)
