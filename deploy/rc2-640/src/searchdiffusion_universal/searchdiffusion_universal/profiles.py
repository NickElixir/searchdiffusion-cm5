"""Class-specific RC2 operating points, bound to the reference gallery order."""
from dataclasses import dataclass
import json

from .models import DATA, LABELS

_CONFIG = json.loads((DATA / 'profiles.json').read_text())
GALLERY_HASH = _CONFIG['gallery_sha256']
C1 = tuple(_CONFIG['C1'])


@dataclass(frozen=True)
class Profile:
    bank: str
    method: str
    threshold: float
    drone_guard: bool = False
    recovery_floor: float = .025

    def __post_init__(self):
        if (self.bank not in ('C1', 'full') or self.method not in ('D1', 'D4', 'safe')
                or not .025 <= self.recovery_floor <= self.threshold <= 1):
            raise ValueError(f'Invalid target profile {self}')


PHOTO = {k: Profile(**v) for k, v in _CONFIG['photo_profiles'].items()}
VIDEO = {**PHOTO, **{k: Profile(**v) for k, v in _CONFIG['video_overrides'].items()}}
if set(PHOTO) != set(LABELS) or set(VIDEO) != set(LABELS):
    raise ValueError('Target catalog and profiles disagree')
