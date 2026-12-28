"""Preview and run one local Discovery comparison at a time."""

from functools import partial
import secrets
from threading import Lock, Thread

from discovery import Comparison, read_piles
from discovery_engine import capture, run_comparison
from discovery_moments import new_moment_capture
from discovery_moment_web import compare_moments, moment_options, push_view, run_moment_push


class Discovery:
    def __init__(self, args, recording_class, command_builder):
        self.load_capture = partial(capture, args, recording_class=recording_class, command_builder=command_builder)
        self.load_moments = partial(new_moment_capture, args, recording_class=recording_class,
                                    command_builder=command_builder)
        self.moment_push = partial(run_moment_push, args, command_builder=command_builder)
        self.lock = Lock()
        self.preview_id = None
        self.question = ""
        self.comparison = None
        self.subsets = {}
        self.cached = None
        self.moments = None
        self.moment_cache = None
        self.job = None
        self.push_job = None

    def preview(self, data):
        if not isinstance(data, dict):
            raise ValueError("Enter the question and prompts as text.")
        fields = [data.get(key, "") for key in ("question", "a", "b", "query", "scope")]
        if not all(isinstance(value, str) for value in fields):
            raise ValueError("Enter the question and prompts as text.")
        question, a, b, query, scope = fields
        if not question.strip():
            raise ValueError("Enter a question first.")
        examples = read_piles(a, b)
        moments = moment_options(data, examples)
        with self.lock:
            if self.job and self.job["phase"] == "running":
                raise ValueError("A comparison is already running.")
            if self.comparison is None or self.comparison.examples != examples:
                self.comparison = Comparison(examples)
                self.cached = None
                self.moment_cache = None
            if self.moments != moments:
                self.moment_cache = None
            self.moments = moments
            self.subsets = self.comparison.subsets(query, scope or "both")
            self.question = question.strip()
            self.preview_id = secrets.token_hex(12)
            return {
                "id": self.preview_id,
                "kind": "moments" if self.moments else "prompts",
                "sets": {name: self.comparison.describe(rows) for name, rows in self.subsets.items()},
            }

    def start(self, data):
        with self.lock:
            if not isinstance(data, dict) or not self.preview_id or data.get("id") != self.preview_id:
                raise ValueError("Inspect the current piles before comparing them.")
            if self.job and self.job["phase"] == "running":
                raise ValueError("A comparison is already running.")
            job_id = secrets.token_hex(12)
            self.job = {"id": job_id, "phase": "running"}
        Thread(target=self.run, args=(job_id,), daemon=True).start()
        return {"id": job_id}

    def run(self, job_id):
        def progress(done, total):
            with self.lock:
                self.job.update(done=done, total=total)

        try:
            if self.moments:
                metadata, current = compare_moments(self.comparison, self.subsets, self.load_moments, self.moments,
                                                    self.moment_cache, progress, self.question)
            else:
                metadata, current = run_comparison(self.comparison, self.subsets, self.load_capture, self.cached,
                                                   progress, question=self.question)
        except Exception as exc:
            with self.lock:
                self.job.update(phase="error", error=str(exc))
            return
        with self.lock:
            if self.moments:
                self.moment_cache = current
            elif current:
                self.cached = current
            self.job = {"id": job_id, "previewId": self.preview_id, "phase": "done", **metadata}

    def status(self, job_id):
        with self.lock:
            if self.push_job and self.push_job["id"] == job_id:
                return dict(self.push_job)
            if not self.job or self.job["id"] != job_id:
                raise ValueError("This comparison is no longer active.")
            return dict(self.job)

    def start_push(self, data):
        with self.lock:
            job = self.job
            if (not isinstance(data, dict) or not job or job["phase"] != "done"
                    or data.get("id") != job["id"] or job.get("previewId") != self.preview_id
                    or not self.moments or not self.moment_cache):
                raise ValueError("Compare the current moment piles before trying a push.")
            name, scope = data.get("set"), data.get("scope")
            if not job.get("results", {}).get(name, {}).get("canPush"):
                raise ValueError("Choose a comparison with enough reply moments to try a push.")
            job_id = secrets.token_hex(12)
            recording, replies, _, _ = self.moment_cache
            request = (self.comparison, self.subsets[name], recording, replies, self.moments, scope)
            self.job = {"id": job_id, "phase": "running"}
        Thread(target=self.run_push, args=(job, job_id, request), daemon=True).start()
        return {"id": job_id}

    def run_push(self, previous, job_id, request):
        def progress(done, total):
            with self.lock:
                self.job.update(done=done, total=total)
        try:
            report = self.moment_push(*request, progress)
            result = {"id": job_id, "phase": "done", "push": push_view(report)}
        except Exception as exc:
            result = {"id": job_id, "phase": "error", "error": str(exc)}
        with self.lock:
            # Keep the completed comparison available for another push.
            self.push_job = result
            self.job = previous
