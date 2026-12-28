"""The verdict headline must say exactly what was measured for this kind of failure, never more (the B1 fix:
before it, every "retry" read "Retry is likely to pass", even for a kind that passed 2 of 12 times)."""

from __future__ import annotations

from flaketriage import verdict
from flaketriage.triage import NO_RETRY, RETRY, UNSURE, Decision

WHERE = "in the check period (18 to 22 Nov 2026)"


def dec(decision: str, rule: str, **kw: object) -> Decision:
    return Decision(decision=decision, kind=str(kw.pop("kind", "test")), reason="r", rule=rule, **kw)  # type: ignore[arg-type]


def track(records: dict[str, tuple[int, int]]) -> verdict.Track:
    return verdict.Track({k: verdict.Record(p, n) for k, (p, n) in records.items()}, WHERE)


def test_a_weak_retry_shows_the_fraction_without_the_word_likely() -> None:
    h = verdict.headline(dec(RETRY, "timeout"), track({"timeout": (2, 12)}))
    assert h.title == "Retry: passed 2 of 12 times for this kind of failure"
    assert "likely" not in h.title
    assert "2 passed when re-run and 10 failed again" in h.basis


def test_retry_is_called_likely_only_when_the_sample_earns_it() -> None:
    h = verdict.headline(dec(RETRY, "flaked_before", prior_flakes=4), track({"flaked_before:more": (86, 94)}))
    assert h.title.startswith("Retry is likely to pass:") and "86 of 94" in h.title


def test_no_retry_headline_tracks_its_own_tally_both_ways() -> None:
    strong = verdict.headline(dec(NO_RETRY, "build"), track({"build": (3, 400)}))
    assert strong.title == "Do not retry, likely a real failure: failed again 397 of 400 times for this kind of failure"
    weak = verdict.headline(dec(NO_RETRY, "build"), track({"build": (4, 10)}))
    assert weak.title == "Do not retry: failed again 6 of 10 times for this kind of failure"


def test_without_a_tally_a_headline_claims_no_likelihood() -> None:
    none = verdict.headline(dec(RETRY, "infra"), None)
    assert "likely" not in none.title and "Not measured here" in none.basis
    unseen = verdict.headline(dec(RETRY, "infra"), track({"timeout": (2, 12)}))
    assert "no count to show" in unseen.basis and "likely" not in unseen.title


def test_a_dependent_job_gets_no_verdict_of_its_own() -> None:
    h = verdict.headline(dec(UNSURE, "dependent"), track({"timeout": (2, 12)}))
    assert "another job failed" in h.title


def test_likely_needs_a_strong_share_beyond_chance() -> None:
    assert verdict.likely(86, 94) is True
    assert verdict.likely(2, 12) is False
    assert verdict.likely(2, 2) is False  # a strong share, but two of two does not clear one half
