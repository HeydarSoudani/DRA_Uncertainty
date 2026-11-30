"""Trajectory evaluation: the ``trajectory`` group of ``metrics.md``.

    agent.py           TrajectoryEvaluator: searches, agent tokens, forced answers (once per run)
    metrics.py         metric names and the log line
"""

from .agent import TrajectoryEvaluator, trajectory_stats

__all__ = ["TrajectoryEvaluator", "trajectory_stats"]
