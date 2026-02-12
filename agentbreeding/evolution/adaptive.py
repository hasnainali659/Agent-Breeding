"""Adaptive Mutation Rate — adjusts mutation rate based on fitness trends.

When fitness is improving, lower mutation rate (exploit good genes).
When fitness plateaus, increase mutation rate (explore new genes).
When fitness declines, moderate increase + inject diversity.
"""

from __future__ import annotations


class AdaptiveMutation:
    """Dynamically adjusts mutation rate based on fitness history."""

    def __init__(
        self,
        base_rate: float = 0.15,
        min_rate: float = 0.05,
        max_rate: float = 0.40,
        plateau_window: int = 3,
        plateau_threshold: float = 0.005,
    ):
        self.base_rate = base_rate
        self.min_rate = min_rate
        self.max_rate = max_rate
        self.plateau_window = plateau_window
        self.plateau_threshold = plateau_threshold

    def calculate_rate(self, fitness_history: list[float]) -> float:
        """Calculate adaptive mutation rate from fitness history.

        Args:
            fitness_history: List of average fitness scores per epoch (chronological).

        Returns:
            Adjusted mutation rate.
        """
        if len(fitness_history) < 2:
            return self.base_rate

        recent = fitness_history[-self.plateau_window:]

        if self._is_improving(recent):
            # Exploit: reduce mutations
            return max(self.min_rate, self.base_rate * 0.7)
        elif self._is_plateauing(recent):
            # Explore: increase mutations
            return min(self.max_rate, self.base_rate * 1.5)
        elif self._is_declining(recent):
            # Moderate increase
            return min(self.max_rate, self.base_rate * 1.2)
        else:
            return self.base_rate

    def _is_improving(self, recent: list[float]) -> bool:
        """Check if fitness is consistently improving."""
        if len(recent) < 2:
            return False
        improvements = sum(
            1 for i in range(1, len(recent))
            if recent[i] > recent[i - 1] + self.plateau_threshold
        )
        return improvements >= len(recent) - 1

    def _is_plateauing(self, recent: list[float]) -> bool:
        """Check if fitness is plateauing (no significant change)."""
        if len(recent) < 2:
            return False
        max_val = max(recent)
        min_val = min(recent)
        return (max_val - min_val) < self.plateau_threshold * 2

    def _is_declining(self, recent: list[float]) -> bool:
        """Check if fitness is consistently declining."""
        if len(recent) < 2:
            return False
        declines = sum(
            1 for i in range(1, len(recent))
            if recent[i] < recent[i - 1] - self.plateau_threshold
        )
        return declines >= len(recent) - 1
