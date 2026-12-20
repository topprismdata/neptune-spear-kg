#!/usr/bin/env python3
"""Metaculus API v2/v3 Client for ONSO v4.3 Forecasting Bot.
Reads METACULUS_TOKEN from environment or project .env (never hardcoded)."""

from pathlib import Path
import os
import time
import requests


def load_dotenv(env_path=None):
    """Lightweight stdlib .env loader (does not overwrite existing env vars)."""
    candidates = []
    if env_path:
        candidates.append(Path(env_path))
    else:
        here = Path(__file__).resolve()
        candidates.extend([here.parent / ".env", here.parents[2] / ".env"])
    for p in candidates:
        if p.is_file():
            for raw in p.read_text(encoding="utf-8").splitlines():
                line = raw.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                k, v = line.split("=", 1)
                k = k.strip()
                v = v.strip().strip('"').strip("'")
                if k and k not in os.environ:
                    os.environ[k] = v
            return str(p)
    return None


class MetaculusClient:
    BASE_URL = "https://www.metaculus.com/api"

    def __init__(self, token=None, timeout=25):
        load_dotenv()
        self.token = token or os.getenv("METACULUS_TOKEN")
        if not self.token:
            raise ValueError("Missing METACULUS_TOKEN in environment or .env")
        self.timeout = timeout
        self.session = requests.Session()
        self.session.headers.update(
            {
                "Authorization": f"Token {self.token}",
                "User-Agent": "ONSO-Forecasting-Bot/4.3",
                "Accept": "application/json",
            }
        )

    def _request(self, method, path, retries=4, **kwargs):
        url = path if path.startswith("http") else f"{self.BASE_URL}{path}"
        last_err = None
        for attempt in range(retries):
            try:
                resp = self.session.request(method, url, timeout=self.timeout, **kwargs)
                if resp.status_code in (429, 502, 503, 504) and attempt < retries - 1:
                    retry_after = resp.headers.get("Retry-After")
                    wait_s = float(retry_after) if retry_after and retry_after.isdigit() else 5.0 * (attempt + 1)
                    time.sleep(min(60.0, max(2.0, wait_s)))
                    continue
                resp.raise_for_status()
                return resp.json() if resp.content else {}
            except requests.RequestException as exc:
                last_err = exc
                if attempt < retries - 1:
                    time.sleep(2.0 * (attempt + 1))
        raise RuntimeError(f"Metaculus API {method} {url} failed: {last_err}")

    def whoami(self):
        return self._request("GET", "/users/me/")

    def list_open_posts(self, tournament_slug, question_types=("binary",), limit=50):
        data = self._request(
            "GET",
            "/posts/",
            params={
                "tournaments": tournament_slug,
                "statuses": "open",
                "limit": limit,
            },
        )
        posts = []
        for p in data.get("results", []):
            q = p.get("question")
            if not q:
                continue
            if question_types and q.get("type") not in question_types:
                continue
            posts.append(p)
        return posts

    def get_post(self, post_id):
        return self._request("GET", f"/posts/{int(post_id)}/")

    @staticmethod
    def build_binary_payload(question_id, probability_yes):
        p = round(max(0.01, min(0.99, float(probability_yes))), 4)
        return [{"question": int(question_id), "probability_yes": p}]

    def submit_binary_forecast(self, question_id, probability_yes):
        payload = self.build_binary_payload(question_id, probability_yes)
        return self._request("POST", "/questions/forecast/", json=payload)

    def post_comment(self, post_id, text, is_private=True):
        payload = {
            "on_post": int(post_id),
            "text": text,
            "is_private": bool(is_private),
            "included_forecast": True,
        }
        return self._request("POST", "/comments/create/", json=payload)
