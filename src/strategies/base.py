from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np


@dataclass
class SearchResult:
    ids: np.ndarray
    distances: np.ndarray


class SearchStrategy(ABC):

    @abstractmethod
    def build(self, vectors: np.ndarray) -> None:
        """Build or initialize the search strategy."""
        pass

    @abstractmethod
    def search(
        self,
        query: np.ndarray,
        filter_mask: np.ndarray,
        k: int = 10,
    ) -> SearchResult:
        """Return up to k valid nearest neighbors."""
        pass