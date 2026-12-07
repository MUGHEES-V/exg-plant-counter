"""Count plants in drone pictures with a vegetation index and plain image processing. No network."""
from .detect import Detection, Params, detect
from .index import excess_green, plant_mask, valid_mask
from .match import Score, score

__all__ = ["Detection", "Params", "detect", "excess_green", "plant_mask", "valid_mask", "Score", "score"]
__version__ = "0.1.0"
