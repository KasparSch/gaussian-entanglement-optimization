"""What to try again with when a sweep point does not converge.

A point that fails has usually been given a poor place to start, not an
impossible problem.  This module decides *what else to try*, in what order; the
caller still builds the guesses, because only it knows the model and horizon.

The ordering is the substance.  Retries are not free -- a failed solve costs the
full iteration budget -- so the attempt most likely to work has to come first,
and which one that is depends on *why* the point failed.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Sequence

__all__ = ["RetryAttempt", "retry_plan", "mentions_the_period"]

#: Substrings that mark a failure as being about the limit-cycle period rather
#: than about the starting orbit.  ``PeriodicSolution.check`` phrases the first
#: one; the second is what a free-period solve reports when it runs out of room.
PERIOD_SYMPTOMS = ("period", "I9")


def mentions_the_period(issues: Sequence[str]) -> bool:
    """Did the solver complain about the period?

    Worth asking, because it decides the ordering below: if the period ran into
    its bound, restarting from a different orbit *at the same period* is the one
    thing that cannot possibly help.
    """
    text = " ".join(str(issue).lower() for issue in issues)
    return any(symptom.lower() in text for symptom in PERIOD_SYMPTOMS)


@dataclass(frozen=True)
class RetryAttempt:
    """One alternative starting point, and how to build it.

    ``guess_overrides`` is passed to the caller's guess builder as keyword
    arguments; ``None`` means *build no guess at all* -- the attempt warm starts
    instead, and a warm start replaces the solver's ``x0`` outright, so building
    a guess for it would be wasted relaxation.
    """

    name: str
    guess_overrides: dict[str, Any] | None = field(default_factory=dict)
    warm_start: Any = None
    #: Multiplies the nominal period.  ``1.0`` leaves it alone.
    period_scale: float = 1.0

    @property
    def changes_the_period(self) -> bool:
        return self.period_scale != 1.0


def retry_plan(
    issues: Sequence[str] = (),
    *,
    neighbour: Any = None,
    n_settle: int | None = None,
    settle_factor: int | None = 3,
    seeds: Sequence[tuple[float, float]] = (),
    period_scales: Sequence[float] = (),
    default_frequency: float | None = None,
) -> list[RetryAttempt]:
    """Alternative starting points for a failed point, best first.

    Every attempt yields a *feasible periodic orbit* rather than noise added to
    the previous one.  Perturbing a covariance directly is not a gentler version
    of the same idea: the result need not be a quantum state at all, so the
    solver would reject it for reasons unrelated to why the point failed.

    Parameters
    ----------
    issues
        What the failed solve reported.  Used only to decide ordering: when the
        complaint is about the period, the period rescalings come *first*.
    neighbour
        A converged solution from an adjacent grid point, to warm start from.
        Usually the best attempt available -- it solves a problem that differs
        only slightly and is a valid orbit by construction -- which is why the
        retry pass runs at the end of a sweep rather than inline, when
        neighbours exist to borrow.
    n_settle, settle_factor
        The sweep's settling length and the multiplier for the "relax for
        longer" attempt, which lands closer to the true limit cycle at the cost
        of some integration.  Either being ``None`` drops that attempt.
    seeds
        ``(frequency, amplitude_scale)`` pairs for alternative trial drives.
    period_scales
        Multipliers on the nominal period.  A limit cycle that will not close at
        one period may close happily at another, and no amount of re-guessing
        finds that -- the period is a different axis of the problem.
    default_frequency
        The seed frequency already tried, so it can be skipped.

    Returns
    -------
    A list of :class:`RetryAttempt`, in the order they should be tried.
    """
    from_guess: list[RetryAttempt] = []
    if neighbour is not None:
        from_guess.append(RetryAttempt("converged neighbour", None, neighbour))
    if n_settle and settle_factor:
        from_guess.append(
            RetryAttempt("longer settling", {"n_settle": int(settle_factor) * int(n_settle)})
        )
    for frequency, scale in seeds:
        if default_frequency is not None and frequency == default_frequency and scale == 1.0:
            continue    # that is the guess that already failed
        from_guess.append(
            RetryAttempt(
                f"seed f={frequency:g}, scale={scale:g}",
                {"nu_frequency": frequency, "scale": scale},
            )
        )

    from_period = [
        RetryAttempt(f"period x {scale:g}", {}, None, float(scale))
        for scale in period_scales
        if scale != 1.0
    ]

    # A period complaint means the orbit does not want to close at this period.
    # Re-relaxing at the same period cannot fix that, so try the period first.
    if from_period and mentions_the_period(issues):
        return from_period + from_guess
    return from_guess + from_period
