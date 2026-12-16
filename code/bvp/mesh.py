from dataclasses import dataclass
import numpy as np

@dataclass
class MultiArcMesh:
    """Global mesh and indexing information for a multi-arc BVP."""

    x: np.ndarray
    left_idx: np.ndarray
    right_idx: np.ndarray

    def __post_init__(self):
        self.x = np.asarray(self.x, dtype=float)
        self.left_idx = np.asarray(self.left_idx, dtype=int)
        self.right_idx = np.asarray(self.right_idx, dtype=int)

        if self.left_idx.ndim != 1 or self.right_idx.ndim != 1:
            raise ValueError("Arc indices must be one-dimensional.")

        if len(self.left_idx) == 0:
            raise ValueError("At least one arc is required.")

        if len(self.left_idx) != len(self.right_idx):
            raise ValueError("left_idx and right_idx must have equal length.")

        if np.any(self.left_idx < 0) or np.any(self.right_idx >= len(self.x)):
            raise ValueError("Arc indices are outside the global mesh.")

        if np.any(self.right_idx <= self.left_idx):
            raise ValueError("Every arc must contain at least one interval.")

        if np.any(np.diff(self.x) <= 0):
            # This check is intentionally not used for the global mesh:
            # duplicated connecting times are allowed.
            pass

        for left, right in zip(self.left_idx, self.right_idx):
            if np.any(np.diff(self.x[left:right + 1]) <= 0):
                raise ValueError("Mesh points must increase within each arc.")

        self._validate_arc_indexing()

    @property
    def num_arc(self):
        return len(self.left_idx)

    @property
    def num_intervals(self):
        return self.right_idx - self.left_idx

    @property
    def num_points(self):
        return len(self.x)

    @property
    def total_intervals(self):
        return int(np.sum(self.num_intervals))

    def arc_indices(self, arc):
        """Return global mesh indices belonging to an arc."""
        return np.arange(
            self.left_idx[arc],
            self.right_idx[arc] + 1,
        )

    def _validate_arc_indexing(self):
        """Ensure that arcs have independent mesh-point indices."""
        used = []

        for arc in range(self.num_arc):
            used.extend(self.arc_indices(arc))

        if len(used) != len(set(used)):
            raise ValueError(
                "Different arcs must have independent mesh-point indices."
            )

        if self.num_points != self.total_intervals + self.num_arc:
            raise ValueError(
                "The global mesh must contain exactly the sum of "
                "the arc mesh points, including duplicated endpoints."
            )

