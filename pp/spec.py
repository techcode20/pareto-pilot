import re
import yaml
from dataclasses import dataclass, field

@dataclass
class TaskSpec:
    name: str
    description: str
    data: str
    input_field: str
    output_fields: list
    metric: str = "all_fields_exact"
    min_accuracy: float = 0.9
    split: dict = field(default_factory=lambda: {"train": 0.4, "val": 0.3, "test": 0.3})
    seed: int = 42
    validators: dict = field(default_factory=dict)   # field -> regex a valid value must match

def load_spec(path):
    with open(path) as f:
        y = yaml.safe_load(f)
    validators = y.get("validators", {}) or {}
    # Validate all regexes at load time so a bad pattern fails fast instead of
    # crashing mid-search inside the cascade confidence check. Store the raw
    # pattern strings (compiled on demand in cascade.py) so configs stay
    # JSON-serializable.
    for field_name, pat in validators.items():
        try:
            re.compile(pat)
        except re.error as e:
            raise ValueError(f"invalid validator regex for field '{field_name}' in {path}: {e}") from e
    return TaskSpec(
        name=y["name"], description=y["description"], data=y["data"],
        input_field=y["input_field"], output_fields=y["output_fields"],
        metric=y.get("metric", "all_fields_exact"),
        min_accuracy=y.get("constraints", {}).get("min_accuracy", 0.9),
        split=y.get("split", {"train": 0.4, "val": 0.3, "test": 0.3}),
        seed=y.get("seed", 42),
        validators=validators)
