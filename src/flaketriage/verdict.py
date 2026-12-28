# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Mykhailo Zvir
"""The words of a verdict, held to what was measured.

A decision ("retry", "do not retry", "unsure") is one thing; how often that decision came true for this
kind of failure is another, and the headline a person reads must not say more than the second. So every
headline is built from a tally of known outcomes: of the scored failures of the same class, how many
passed when re-run. The console tallies the same rows its Quality page scores; the command line tallies
the history it was given. Without a tally the headline names what was found and claims no likelihood.

Nothing here decides anything: rules, kinds and the model layer are untouched. Only words and counts.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field

from flaketriage.dataset import Failure
from flaketriage.evals import dependent_ids, wilson
from flaketriage.triage import NO_RETRY, RETRY, Decision, History, replay

# The share from which the Quality page already draws a rule as holding (the green meter). The word
# "likely" is allowed from the same share on, and only when the sample is not a coincidence.
STRONG = 0.85

# class of cause -> how to say it in half a sentence
SAYS = {
    "build": "a build, type, lint or migration error",
    "stuck_signature": "the same failure failed again on every retry before",
    "infra": "a network, registry, runner or service error",
    "timeout": "a step or test ran out of time",
    "stuck_tests": "these tests failed again on every retry before",
    "flaked_before:once": "these tests passed on a re-run once before",
    "flaked_before:more": "these tests passed on a re-run more than once before",
    "change_touches_test": "the change touches the failing test",
    "test_unknown": "a test failure with no history and no link to the change",
    "no_pattern": "no known failure pattern in the log",
    "dependent": "this job failed because another job failed",
    "no_log": "GitHub no longer keeps the log",
    "model:retry": "the rules were unsure and the model, reading the log, said retry",
    "model:no_retry": "the rules were unsure and the model, reading the log, said do not retry",
    "model:unsure": "the rules were unsure and so was the model",
}
ICON = {RETRY: "🔁", NO_RETRY: "🛑", "unsure": "❔"}


def klass(d: Decision) -> str:
    """The class of cause a verdict is counted under: its rule, with the two rules whose strength depends
    on what is behind them split (one earlier flake against several; the model's retry against its stop)."""
    if d.rule == "flaked_before":
        return "flaked_before:once" if d.prior_flakes == 1 else "flaked_before:more"
    if d.rule == "model":
        return f"model:{d.decision}"
    return d.rule or "?"


@dataclass(frozen=True)
class Record:
    """Of ``total`` scored failures of one class, ``passed`` passed when re-run."""

    passed: int
    total: int

    @property
    def failed(self) -> int:
        return self.total - self.passed


@dataclass(frozen=True)
class Track:
    """The tally behind the headlines, and where it was counted ("on OpenAEV's held-back failures")."""

    records: Mapping[str, Record] = field(default_factory=dict)
    where: str = "in the collected history"

    def of(self, d: Decision) -> Record | None:
        return self.records.get(klass(d))


def tally(pairs: Iterable[tuple[Failure, Decision]], exclude: Iterable[int] = ()) -> dict[str, Record]:
    """Known outcomes per class. ``exclude``: jobs that only failed because another did (their outcome is
    another job's), exactly as the evals leave them out."""
    skip = set(exclude)
    passed: dict[str, int] = {}
    total: dict[str, int] = {}
    for f, d in pairs:
        if f.label not in ("flake", "persists") or f.job_id in skip:
            continue
        k = klass(d)
        total[k] = total.get(k, 0) + 1
        passed[k] = passed.get(k, 0) + (f.label == "flake")
    return {k: Record(passed.get(k, 0), n) for k, n in total.items()}


def learn(past: list[Failure], where: str = "in the collected history") -> tuple[History, Track]:
    """What labelled failures teach, in one replay: the history the rules use for a new failure after
    them (the same as :func:`triage.learned`), and the tally the headlines quote."""
    pairs = replay(past)
    history = History()
    for f, d in pairs:
        history.learn(d.tests, f.label, d.signature)
    return history, Track(tally(pairs, dependent_ids(past)), where)


def likely(k: int, n: int) -> bool:
    """Is "k of n" enough to say "likely"? At least STRONG, and beyond chance: the whole 95% interval lies
    above one half, so two of two or five of six are shown as a fraction, without the word."""
    ci = wilson(k, n)
    return ci is not None and k / n >= STRONG and ci[0] > 0.5


@dataclass(frozen=True)
class Headline:
    decision: str
    title: str  # "Retry: passed 2 of 12 times for this kind of failure"
    basis: str  # one sentence: the class of cause and the count behind the title
    passed: int | None = None
    total: int | None = None

    @property
    def md_title(self) -> str:
        return f"{ICON.get(self.decision, ICON['unsure'])} {self.title}"


def decided_by(d: Decision) -> str:
    """'rules' -> 'the rules'; 'model:unclear:0.35' -> 'the model (it called the cause unclear, confidence 0.35)'."""
    if not d.source.startswith("model"):
        return "the rules"
    _, _, rest = d.source.partition(":")
    category, _, confidence = rest.partition(":")
    said = f"it called the cause {category.replace('_', ' ')}" if category else ""
    conf = f"confidence {confidence}" if confidence else ""
    detail = ", ".join(x for x in (said, conf) if x)
    return f"the model ({detail})" if detail else "the model"


def headline(d: Decision, track: Track | None) -> Headline:
    """The headline and the sentence under it for one decision, from the same tally."""
    k = klass(d)
    says = SAYS.get(k, "an unnamed kind of failure")
    lead = {RETRY: "Retry", NO_RETRY: "Do not retry"}.get(d.decision, "Unsure")
    cause = says[0].upper() + says[1:]
    if d.rule == "dependent":
        return Headline(
            d.decision,
            "No verdict for this job: it failed because another job failed",
            "Look at the job it waited for; this one has nothing of its own to retry or fix.",
        )
    if track is None:
        return Headline(
            d.decision,
            f"{lead}: {says}",
            "Not measured here: without collected history there is no count of how often a retry passed "
            "for this kind of failure.",
        )
    rec = track.records.get(k)
    if rec is None or rec.total == 0:
        return Headline(
            d.decision,
            f"{lead}: {says}",
            f"No failure of this kind has a known result {track.where} yet, so there is no count to show.",
        )
    p, n = rec.passed, rec.total
    s = "s" if n != 1 else ""
    count = f"Of {n} failure{s} like this {track.where}, {p} passed when re-run and {rec.failed} failed again."
    if d.decision == NO_RETRY:
        title = f"failed again {rec.failed} of {n} times for this kind of failure"
        title = f"Do not retry, likely a real failure: {title}" if likely(rec.failed, n) else f"Do not retry: {title}"
    elif d.decision == RETRY:
        title = f"passed {p} of {n} times for this kind of failure"
        title = f"Retry is likely to pass: {title}" if likely(p, n) else f"Retry: {title}"
    else:
        title = f"Unsure: a re-run passed {p} of {n} times for this kind of failure"
    return Headline(d.decision, title, f"{cause}. {count}", p, n)
