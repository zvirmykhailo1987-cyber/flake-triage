# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Mykhailo Zvir
"""Web console for the people who keep CI green: which failures were worth a retry, the log lines
behind every decision, the tests that keep flaking, how good each rule is, and a form to triage one
job. Read-only: it never re-runs a job, comments or opens an issue.

    uvicorn flaketriage.web:create_app --factory --port 8070

Live triage of a job that is not in the collected data needs ``FLAKE_LIVE=1`` and a read-only
``GITHUB_TOKEN``; it is limited to the repositories in ``FLAKE_LIVE_REPOS`` and rate-limited.
"""

from __future__ import annotations

import hmac
import json
import math
import os
import re
import secrets
import threading
import time
from collections import Counter, OrderedDict, deque
from collections.abc import Mapping
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any
from urllib.parse import urlencode

import httpx
from fastapi import FastAPI, Form, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from starlette.exceptions import HTTPException as StarletteHTTPException

from flaketriage import __version__, cli, llm, triage, verdict
from flaketriage.console import Row, Store, span
from flaketriage.excerpt import lines_of
from flaketriage.paths import HOME

HERE = Path(__file__).resolve().parent
templates = Jinja2Templates(directory=str(HERE / "templates"))


def _asset_version() -> str:
    """Content hash of static CSS/JS → `?v=` on their links.

    Keyed by file bytes, not the package version: the stylesheet URL changes
    exactly when the CSS changes, so a returning visitor never keeps a stale
    sheet, while the displayed product version stays its own separate thing."""
    import hashlib

    h = hashlib.sha256()
    for f in sorted((HERE / "static").rglob("*")):
        if f.is_file() and f.suffix in (".css", ".js"):
            h.update(f.read_bytes())
    return h.hexdigest()[:12]


CSRF_COOKIE = "ft_csrf"
PAGE = 50
RERUN_DAYS = 30  # GitHub re-runs a job only this long after the run first ran
DECISION_LABEL = {"retry": "Retry", "no_retry": "Do not retry", "unsure": "Unsure"}
OUTCOME_LABEL = {"flake": "Passed on retry", "persists": "Failed again", "unlabelled": "Not re-run"}
MARK_LABEL = {"flake": "It was a flake", "real": "Real failure"}
PERIODS = ("all", "dev", "holdout")
KIND_LABEL = {
    "build": "Build",
    "test": "Test",
    "infra": "Infrastructure",
    "timeout": "Timeout",
    "dependent": "Dependent",
    "unknown": "Unknown",
}


def minutes(seconds: int | None) -> str:
    if not seconds:
        return "—"
    m = seconds / 60
    return f"{m:.0f} min" if m >= 10 else f"{m:.1f} min"


def num(n: float | None) -> str:
    return "—" if n is None else f"{n:,.0f}".replace(",", " ")


def pct(x: float | None, digits: int = 1) -> str:
    return "—" if x is None else f"{x * 100:.{digits}f}%"


def when(iso: str) -> str:
    return datetime.fromisoformat(iso).strftime("%d %b %Y, %H:%M")


def when_short(iso: str) -> str:
    return datetime.fromisoformat(iso).strftime("%d %b %H:%M")


def short_test(name: str) -> str:
    """'tests_e2e/tests/infra/x.spec.ts > Suite > title' -> 'x.spec.ts > Suite > title'."""
    head, sep, tail = name.partition(" > ")
    return head.rsplit("/", 1)[-1] + sep + tail


def ratio(part: float, whole: float) -> float | None:
    """A share, or nothing to show when there is nothing to divide by (an empty or one-sided dataset)."""
    return part / whole if whole else None


def plural(n: int, one: str, many: str | None = None) -> str:
    """'1 job', '2 jobs': the count with its noun."""
    return f"{num(n)} {one if n == 1 else (many or one + 's')}"


templates.env.filters.update(minutes=minutes, num=num, pct=pct, when=when, when_short=when_short, short_test=short_test)
templates.env.globals.update(
    asset_v=_asset_version(),
    DECISION_LABEL=DECISION_LABEL,
    OUTCOME_LABEL=OUTCOME_LABEL,
    KIND_LABEL=KIND_LABEL,
    MARK_LABEL=MARK_LABEL,
    RULES=triage.RULES,
    SAYS=verdict.SAYS,
    STRONG=verdict.STRONG,
    num=num,
    ratio=ratio,
    plural=plural,
)


class Marks:
    """What a person concluded about a failure: "it was a flake" or "a real failure". One small JSON file,
    one entry per job, two possible values, each with its time; undone by removing the entry. It records
    a person's conclusion for the team and changes nothing in how failures are decided."""

    def __init__(self, path: Path | None) -> None:
        self.path = path  # None: marking is switched off on this server
        self.lock = threading.Lock()
        self.data: dict[int, dict[str, str]] = self._read()

    def _read(self) -> dict[int, dict[str, str]]:
        if self.path is None or not self.path.exists():
            return {}
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
            return {int(k): {"mark": v["mark"], "at": str(v["at"])} for k, v in raw.items() if v.get("mark") in MARK_LABEL}
        except (OSError, ValueError, TypeError, KeyError, AttributeError):
            return {}  # an unreadable file is an empty one; the next mark writes a good one

    @property
    def on(self) -> bool:
        return self.path is not None

    def get(self, job_id: int) -> dict[str, str] | None:
        return self.data.get(job_id)

    def set(self, job_id: int, mark: str | None) -> bool:
        """Record a mark (or remove it with None). False when the file could not be written: nothing changed."""
        if self.path is None:
            return False
        with self.lock:
            old = self.data.get(job_id)
            if mark is None:
                self.data.pop(job_id, None)
            else:
                self.data[job_id] = {"mark": mark, "at": datetime.now(UTC).isoformat(timespec="seconds")}
            try:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                tmp = self.path.with_suffix(".tmp")
                tmp.write_text(json.dumps({str(k): v for k, v in self.data.items()}, indent=1), encoding="utf-8")
                tmp.replace(self.path)
            except OSError:
                if old is None:
                    self.data.pop(job_id, None)
                else:
                    self.data[job_id] = old
                return False
        return True


def marks_for(st: Store) -> Marks:
    """Where this server keeps people's marks: FLAKE_MARKS (a file, or "off"), else a file in the user's
    home folder named after the repository, so the collected data itself is never written to."""
    where = os.environ.get("FLAKE_MARKS", "")
    if where.lower() == "off":
        return Marks(None)
    name = re.sub(r"[^\w.-]+", "-", st.repo or st.root.name).strip("-") or "data"
    return Marks(Path(where) if where else Path.home() / ".flake-triage" / f"marks-{name}.json")


class RateLimiter:
    """Per-IP sliding window and a global daily cap, bounded memory (an LRU of addresses)."""

    def __init__(self, per_ip: int, window_s: int, daily: int, max_ips: int = 10_000) -> None:
        self.per_ip, self.window_s, self.daily, self.max_ips = per_ip, window_s, daily, max_ips
        self.hits: OrderedDict[str, deque[float]] = OrderedDict()
        self.day, self.count = date.today(), 0
        self.lock = threading.Lock()

    def allow(self, ip: str, now: float | None = None) -> str | None:
        now = time.time() if now is None else now
        with self.lock:
            if date.today() != self.day:
                self.day, self.count = date.today(), 0
            if self.count >= self.daily:
                return "The daily limit of live triage is reached. Try again tomorrow."
            q = self.hits.pop(ip, deque())
            while q and now - q[0] > self.window_s:
                q.popleft()
            self.hits[ip] = q
            while len(self.hits) > self.max_ips:
                self.hits.popitem(last=False)
            if len(q) >= self.per_ip:
                return "Too many requests in a short time. Try again in a few minutes."
            q.append(now)
            self.count += 1
            return None


def excerpt_view(row: Row) -> list[dict[str, Any]]:
    """The excerpt as numbered lines, cited lines marked, gaps between kept fragments shown."""
    cited = {s.line for s in row.final.evidence} | {s.line for s in row.rules.evidence}
    out: list[dict[str, Any]] = []
    prev = None
    for n, text in sorted(lines_of(row.f.log).items()):
        if prev is not None and n > prev + 1:
            out.append({"gap": n - prev - 1})
        out.append({"n": n, "text": text, "cited": n in cited})
        prev = n
    return out


def chart_days(days: list[dict[str, Any]], holdout: str, width: int = 960, height: int = 240) -> dict[str, Any]:
    """Geometry of the daily chart (bars drawn in the template, so the CSP needs no inline style)."""
    pad_l, pad_r, pad_t, pad_b = 52, 8, 12, 34
    top = max((d["blind_min"] for d in days), default=0)
    step = 500 if top <= 2500 else 1000
    hi = max(step, math.ceil(top / step) * step)
    n = max(len(days), 1)
    slot = (width - pad_l - pad_r) / n
    bw = max(2.0, slot * 0.72)
    ph = height - pad_t - pad_b
    bars = []
    for i, d in enumerate(days):
        x = pad_l + i * slot + (slot - bw) / 2
        hb = ph * d["blind_min"] / hi
        hw = ph * d["wasted_min"] / hi
        bars.append(
            {
                "x": round(x, 1),
                "w": round(bw, 1),
                "yb": round(pad_t + ph - hb, 1),
                "hb": round(hb, 1),
                "yw": round(pad_t + ph - hw, 1),
                "hw": round(hw, 1),
                "day": d["day"],
                "label": d["day"][5:].replace("-", "/") if i % max(1, n // 9) == 0 else "",
                "holdout": d["day"] >= holdout[:10],
                "title": f"{d['day']}: {d['blind_min']} min on retries that failed again; {d['wasted_min']} min with the triage",
            }
        )
    ticks = [{"y": round(pad_t + ph - ph * v / hi, 1), "v": v} for v in range(0, hi + 1, step)]
    cut = next((b["x"] - (slot - bw) / 2 for b in bars if b["holdout"]), None)
    return {
        "w": width,
        "h": height,
        "bars": bars,
        "ticks": ticks,
        "x0": pad_l,
        "x1": width - pad_r,
        "base": pad_t + ph,
        "cut": cut,
    }


def next_step(row: Row) -> dict[str, Any]:
    """What a person does after reading the verdict, from the data of the job itself: the command that
    re-runs it, or the log line and the tests to start the fix from."""
    d, f = row.final, row.f
    created = datetime.fromisoformat(f.created_at)
    kind = "other_job" if d.rule == "dependent" else {"retry": "rerun", "no_retry": "fix"}.get(d.decision, "choose")
    return {
        "kind": kind,
        "job_url": cli.job_address(f.url),
        "run_url": cli.run_address(f.url),
        "command": cli.rerun_command(f.url) if kind in ("rerun", "choose") else None,
        "too_old": datetime.now(UTC) - created > timedelta(days=RERUN_DAYS),
        "days": RERUN_DAYS,
        "quote": d.evidence[0] if d.evidence else None,
        "tests": d.tests[:3],
        "more_tests": max(0, len(d.tests) - 3),
        "touched": [c for c in f.changed_files if triage.TEST_FILE.search(c)][:3] if d.rule == "change_touches_test" else [],
    }


def create_app(store: Store | None = None, marks: Marks | None = None) -> FastAPI:
    llm.load_local_env()
    app = FastAPI(title="Flake triage", docs_url=None, redoc_url=None, openapi_url=None)
    app.mount("/static", StaticFiles(directory=str(HERE / "static")), name="static")
    st = store or Store()
    mk = marks or marks_for(st)
    live = os.environ.get("FLAKE_LIVE") == "1" and bool(os.environ.get("GITHUB_TOKEN"))
    live_repos = {
        r.strip().lower() for r in os.environ.get("FLAKE_LIVE_REPOS", "OpenAEV-Platform/openaev").split(",") if r.strip()
    }
    live_model = live and bool(os.environ.get("ANTHROPIC_API_KEY")) and os.environ.get("FLAKE_REPLAY_ONLY") != "1"
    secure_cookie = os.environ.get("FLAKE_COOKIE_SECURE", "1") == "1"
    live_max_usd = float(os.environ.get("FLAKE_LIVE_MAX_USD", "1.0"))  # model spend of live triage per process
    limiter = RateLimiter(int(os.environ.get("FLAKE_LIVE_PER_IP", "5")), 3600, int(os.environ.get("FLAKE_LIVE_DAILY", "100")))
    recent: OrderedDict[int, Row] = OrderedDict()  # live triage results, kept in memory only

    @app.middleware("http")
    async def headers(request: Request, call_next: Any) -> Any:
        resp = await call_next(request)
        resp.headers["X-Content-Type-Options"] = "nosniff"
        resp.headers["Referrer-Policy"] = "same-origin"
        resp.headers["X-Frame-Options"] = "DENY"
        if request.url.path == "/report":  # a self-contained file: inline styles and an embedded font, no script
            resp.headers["Content-Security-Policy"] = (
                "default-src 'none'; style-src 'unsafe-inline'; font-src data:; img-src data:; "
                "frame-ancestors 'none'; base-uri 'none'"
            )
        else:
            resp.headers["Content-Security-Policy"] = (
                "default-src 'self'; img-src 'self' data:; style-src 'self'; script-src 'none'; "
                "frame-ancestors 'none'; base-uri 'none'; form-action 'self'"
            )
        # Static assets carry a content-hash `?v=`, so a one-year immutable cache
        # is safe: when a file changes its URL changes, and the browser refetches.
        if request.url.path.startswith("/static/"):
            resp.headers["Cache-Control"] = "public, max-age=31536000, immutable"
        return resp

    def page(request: Request, name: str, status: int = 200, **ctx: Any) -> HTMLResponse:
        base = {
            "path": request.url.path,
            "live": live,
            "version": __version__,
            "data_until": st.rows[0].f.created_at if st.rows else "",
            "data_span": span(st.rows[-1].f.created_at, st.rows[0].f.created_at) if st.rows else "",
            "repo": st.repo,
            "repo_short": "OpenAEV" if st.own else st.repo.rsplit("/", 1)[-1],
            "own": st.own,
            "problem": st.problem,
            "has_rows": bool(st.rows),
            "marks_on": mk.on,
        }
        return templates.TemplateResponse(request, name, {**base, **ctx}, status_code=status)

    def row_of(job_id: int) -> Row:
        row = st.by_id.get(job_id) or recent.get(job_id)
        if row is None:
            raise HTTPException(404, "No failure with this job id in the collected data.")
        return row

    def csrf_token(request: Request) -> str:
        """The token of this browser's forms: the one it already has, so a second open tab keeps working."""
        return request.cookies.get(CSRF_COOKIE, "") or secrets.token_urlsafe(24)

    def with_token(resp: Response, token: str) -> Response:
        resp.set_cookie(CSRF_COOKIE, token, httponly=True, samesite="strict", secure=secure_cookie, max_age=3600)
        return resp

    def forged(request: Request, csrf: str) -> str:
        """Why a posted form is refused, or '' when its token is the one this browser was given."""
        cookie = request.cookies.get(CSRF_COOKIE, "")
        if not cookie or not hmac.compare_digest(cookie.encode(), csrf.encode()):
            return "The form had expired (it is kept for an hour)."
        return ""

    def filters(q: Mapping[str, str]) -> dict[str, Any]:
        """The filters of the failures list, cleaned. The same set travels to a failure's page and back,
        so "next" and "all failures" stay inside the list the person was working through."""
        run = q.get("run", "")
        return {
            "period": q.get("period", "all") if q.get("period", "all") in PERIODS else "all",
            "decision": q.get("decision", "") if q.get("decision", "") in DECISION_LABEL else "",
            "kind": q.get("kind", "") if q.get("kind", "") in KIND_LABEL else "",
            "outcome": q.get("outcome", "") if q.get("outcome", "") in OUTCOME_LABEL else "",
            "rule": q.get("rule", "") if q.get("rule", "") in triage.RULES else "",
            "job": q.get("job", "")[:200],
            "q": q.get("q", "")[:120],
            "run": int(run) if run.isascii() and run.isdigit() and len(run) < 19 else 0,
            "mark": q.get("mark", "") if q.get("mark", "") in (*MARK_LABEL, "none") else "",
        }

    def listed(f: dict[str, Any]) -> list[Row]:
        rows = st.filter(**{k: v for k, v in f.items() if k != "mark"})
        if f["mark"] == "none":
            return [r for r in rows if mk.get(r.f.job_id) is None]
        if f["mark"]:
            return [r for r in rows if (mk.get(r.f.job_id) or {}).get("mark") == f["mark"]]
        return rows

    def query(f: dict[str, Any], **more: Any) -> str:
        """'?decision=no_retry&period=holdout' for the filters that are set, '' when none is."""
        params = {k: v for k, v in {**f, **more}.items() if v and v != "all"}
        return "?" + urlencode(params) if params else ""

    def around(row: Row, f: dict[str, Any]) -> dict[str, Any]:
        """The neighbours of a failure in the filtered list it was opened from (newest first)."""
        rows = listed(f)
        ids = [r.f.job_id for r in rows]
        key = (row.f.created_at, row.f.job_id)
        if row.f.job_id in ids:
            i = ids.index(row.f.job_id)
            newer, older, at = (rows[i - 1] if i else None), (rows[i + 1] if i + 1 < len(rows) else None), i + 1
        else:  # it is not in this list (a mark moved it out, or it was opened from elsewhere): step by time
            after = [r for r in rows if (r.f.created_at, r.f.job_id) < key]
            before = [r for r in rows if (r.f.created_at, r.f.job_id) > key]
            newer, older, at = (before[-1] if before else None), (after[0] if after else None), 0
        return {
            "next": older,
            "prev": newer,
            "at": at,
            "of": len(rows),
            "qs": query(f),
            "back": "/failures" + query(f, page_n=(at - 1) // PAGE + 1 if at > PAGE else 0),
            "filtered": bool(query(f)),
        }

    @app.exception_handler(StarletteHTTPException)
    async def http_error(request: Request, exc: StarletteHTTPException) -> Response:
        message = exc.detail if exc.status_code != 404 or exc.detail != "Not Found" else "There is no page at this address."
        if request.url.path.startswith("/api/"):
            return JSONResponse({"error": message}, status_code=exc.status_code)
        return page(request, "error.html", status=exc.status_code, code=exc.status_code, message=message)

    @app.exception_handler(RequestValidationError)
    async def bad_input(request: Request, exc: RequestValidationError) -> Response:
        if request.url.path.startswith("/api/"):
            return JSONResponse({"error": "invalid parameter"}, status_code=400)
        return page(request, "error.html", status=404, code=404, message="There is no page at this address.")

    @app.get("/", response_class=HTMLResponse)
    def home(request: Request) -> HTMLResponse:
        hold = st.summary("holdout")
        attention: list[Row] = []
        seen: set[str] = set()
        for r in st.rows:  # newest first, one row per test
            if r.final.decision == "no_retry" and r.final.tests and r.final.tests[0] not in seen:
                seen.add(r.final.tests[0])
                attention.append(r)
            if len(attention) == 6:
                break
        # one verdict as a person meets it: the newest scored "do not retry" of the check period with a log line
        example = next(
            (r for r in st.rows if r.period == "holdout" and r.scored and r.final.decision == "no_retry" and r.final.evidence),
            None,
        )
        days = sorted(r.f.created_at[:10] for r in st.rows if r.period == "holdout" and r.scored)
        return page(
            request,
            "home.html",
            s=hold,
            dev=st.summary("dev"),
            chart=chart_days(st.daily(), st.holdout_from),
            flaky=st.flaky_tests(3)[:6],
            attention=attention,
            report=st.report,
            example=example,
            example_h=verdict.headline(example.final, st.track) if example else None,
            check_span=span(days[0], days[-1]) if days else "",
            total_rows=len(st.rows),
        )

    @app.get("/failures", response_class=HTMLResponse)
    def failures(request: Request, page_n: int = 1) -> HTMLResponse:
        f = filters(request.query_params)
        rows = listed(f)
        pages = max(1, math.ceil(len(rows) / PAGE))
        page_n = min(max(1, page_n), pages)
        return page(
            request,
            "failures.html",
            rows=rows[(page_n - 1) * PAGE : page_n * PAGE],
            total=len(rows),
            counts=Counter(r.final.decision for r in rows),
            page_n=page_n,
            pages=pages,
            f=f,
            families=st.families(),
            qs=lambda **kw: query(f, **kw),
            row_qs=query(f),
            marks=mk.data,
        )

    @app.get("/failures/{job_id}", response_class=HTMLResponse)
    def failure(request: Request, job_id: int, saved: str = "") -> Response:
        row = row_of(job_id)
        history = [
            {
                "test": t,
                "flaked": st.history.flaked.get(t, 0),
                "persisted": st.history.persisted.get(t, 0),
                "known": t in st.tests,
            }
            for t in row.final.tests[:10]
        ]
        token = csrf_token(request)
        resp = page(
            request,
            "failure.html",
            r=row,
            h=verdict.headline(row.final, st.track),
            step=next_step(row),
            nav=around(row, filters(request.query_params)),
            mark=mk.get(job_id),
            not_saved=saved == "no",
            same_run=sum(r.f.run_id == row.f.run_id for r in st.rows) - (job_id in st.by_id),
            csrf=token,
            lines=excerpt_view(row),
            history=history,
            markdown=cli.as_markdown(row.f, row.final, st.track),
            live_row=job_id in recent and job_id not in st.by_id,
        )
        return with_token(resp, token)

    @app.post("/failures/{job_id}/mark")
    def mark_post(request: Request, job_id: int, mark: str = Form(""), csrf: str = Form("")) -> Response:
        """A person's own conclusion about one failure; "clear" takes it back."""
        row_of(job_id)
        if why := forged(request, csrf):
            raise HTTPException(403, why + " Open the failure again and repeat.")
        if not mk.on:
            raise HTTPException(404, "Marking is switched off on this server.")
        if mark not in (*MARK_LABEL, "clear"):
            raise HTTPException(400, "A mark is one of: it was a flake, real failure.")
        ok = mk.set(job_id, None if mark == "clear" else mark)
        qs = query(filters(request.query_params), saved="" if ok else "no")
        return Response(status_code=303, headers={"Location": f"/failures/{job_id}{qs}"})

    @app.get("/tests", response_class=HTMLResponse)
    def tests(request: Request, min_flakes: int = 2) -> HTMLResponse:
        min_flakes = min(max(1, min_flakes), 50)
        return page(request, "tests.html", tests=st.flaky_tests(min_flakes), min_flakes=min_flakes)

    @app.get("/test", response_class=HTMLResponse)
    def test(request: Request, name: str) -> HTMLResponse:
        t = st.tests.get(name)
        if t is None:
            raise HTTPException(404, "This test never failed in the collected data.")
        rows = [st.by_id[i] for i in t.rows]
        # a draft is offered from the second pass on a re-run: one pass is an observation, not a flaky test
        drafts = [d for d in cli.issue_drafts_from([(r.f, r.final) for r in reversed(rows)], 2) if d["test"] == name]
        return page(request, "test.html", t=t, rows=rows, draft=drafts[0] if drafts else None)

    def triage_page(request: Request, status: int = 200, error: str | None = None, url: str = "") -> Response:
        token = csrf_token(request)
        resp = page(
            request,
            "triage.html",
            status=status,
            csrf=token,
            error=error,
            url=url,
            examples=examples(),
            live_repos=sorted(live_repos),
            total_rows=len(st.rows),
        )
        return with_token(resp, token)

    @app.get("/triage", response_class=HTMLResponse)
    def triage_form(request: Request) -> Response:
        return triage_page(request)

    def examples() -> list[Row]:
        picks: dict[str, Row] = {}
        for r in st.rows:
            if r.scored and r.period == "holdout":
                picks.setdefault(f"{r.final.rule}:{r.f.label}", r)
        order = ("flaked_before:flake", "build:persists", "model:persists", "infra:flake", "change_touches_test:persists")
        return [picks[k] for k in order if k in picks]

    @app.post("/triage", response_class=HTMLResponse)
    def triage_post(request: Request, url: str = Form(""), csrf: str = Form("")) -> Response:
        url = url.strip()[:300]
        if why := forged(request, csrf):
            # refused, but nothing typed is lost: the same form comes back with the address and a fresh token
            return triage_page(request, 403, why + " It is fresh now: press the button again.", url)

        def again(error: str, status: int = 400) -> Response:
            return triage_page(request, status, error, url)

        parsed = cli.parse_job_url(url)
        if not parsed:
            return again("Paste the address of a job: https://github.com/OWNER/REPO/actions/runs/RUN/job/JOB")
        repo, _run_id, job_id = parsed
        if job_id in st.by_id or job_id in recent:
            return Response(status_code=303, headers={"Location": f"/failures/{job_id}"})
        if not live:
            until = f" (it ends on {when(st.rows[0].f.created_at)} UTC)" if st.rows else ""
            return again(
                f"This job is not in the collected data{until}, and live triage is off on this server. "
                "Pick one from the collected failures, or check this one from a terminal: flake-triage job URL",
                404,
            )
        if repo.lower() not in live_repos:
            return again(f"Live triage covers {', '.join(sorted(live_repos))} only.")
        ip = request.client.host if request.client else "?"
        if blocked := limiter.allow(ip):
            return again(blocked, 429)
        try:
            f = cli.fetch_failure(url, os.environ["GITHUB_TOKEN"], patient=False)
        except (SystemExit, KeyError, OSError, RuntimeError, ValueError, httpx.HTTPError) as exc:
            return again(f"GitHub did not return this job ({type(exc).__name__}). Is it public, finished, and in this run?", 502)
        row = st.triage_live(f, model=live_model, max_usd=live_max_usd)
        recent[job_id] = row
        while len(recent) > 200:
            recent.popitem(last=False)
        return Response(status_code=303, headers={"Location": f"/failures/{job_id}"})

    @app.get("/quality", response_class=HTMLResponse)
    def quality(request: Request) -> HTMLResponse:
        return page(
            request,
            "quality.html",
            rep=st.report,
            rules_hold=st.by_rule("holdout"),
            rules_dev=st.by_rule("dev"),
            sim=st.simulation,
            fresh=st.fresh,
            cassette=st.cassette,
            track=st.track,
            split=sorted((k, r) for k, r in st.track.records.items() if ":" in k),
        )

    @app.get("/status", response_class=HTMLResponse)
    def status(request: Request) -> HTMLResponse:
        kinds = Counter(r.final.kind for r in st.rows)
        labels = Counter(r.f.label for r in st.rows)
        return page(
            request,
            "status.html",
            st=st,
            kinds=kinds,
            labels=labels,
            live_model=live_model,
            live_repos=sorted(live_repos),
            marks_n=len(mk.data),
            marks_path=str(mk.path) if mk.path else "",
        )

    @app.get("/report")
    def report() -> FileResponse:
        path = HOME / "docs" / "report.html"
        if not path.exists():
            raise HTTPException(404, "The report has not been built.")
        return FileResponse(path, media_type="text/html")

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {"ok": True, "failures": len(st.rows), "version": __version__}

    # ── JSON API: the same data for scripts and dashboards ──────────────────────────────────────

    def as_json(row: Row) -> dict[str, Any]:
        d = row.final
        return {
            "job_id": row.f.job_id,
            "job": row.f.job,
            "url": row.f.url,
            "created_at": row.f.created_at,
            "decision": d.decision,
            "headline": verdict.headline(d, st.track).title,
            "kind": d.kind,
            "rule": d.rule,
            "reason": d.reason,
            "source": d.source,
            "tests": d.tests,
            "evidence": [{"line": s.line, "text": s.text} for s in d.evidence],
            "outcome": row.f.label,
            "rules_decision": row.rules.decision,
            "period": row.period,
        }

    @app.get("/api/summary")
    def api_summary(period: str = "holdout") -> dict[str, Any]:
        if period not in ("all", "dev", "holdout"):
            raise HTTPException(400, "period is all, dev or holdout")
        return st.summary(period)

    @app.get("/api/failures/{job_id}")
    def api_failure(job_id: int) -> dict[str, Any]:
        return as_json(row_of(job_id))

    @app.get("/api/tests")
    def api_tests(min_flakes: int = 2) -> list[dict[str, Any]]:
        return [
            {
                "test": t.name,
                "flaked": t.flaked,
                "failed_again": t.persisted,
                "not_rerun": t.not_rerun,
                "first": t.first,
                "last": t.last,
                "jobs": dict(t.jobs),
            }
            for t in st.flaky_tests(min(max(1, min_flakes), 50))
        ]

    return app


def main() -> None:
    import uvicorn

    uvicorn.run("flaketriage.web:create_app", factory=True, host="127.0.0.1", port=int(os.environ.get("PORT", "8070")))


if __name__ == "__main__":
    main()
