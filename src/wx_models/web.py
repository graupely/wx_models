"""Web requests that are tried again after a brief failure."""

from __future__ import annotations

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

WORKERS = 32


def session(tries: int = 4) -> requests.Session:
    """Return a session that repeats a request if the server is busy or does not answer."""
    result = requests.Session()
    retries = Retry(
        tries, backoff_factor=1, status_forcelist=[429, 500, 502, 503, 504], raise_on_status=False
    )
    for scheme in ("https://", "http://"):
        result.mount(scheme, HTTPAdapter(max_retries=retries, pool_maxsize=WORKERS))
    return result


_shared = session()
get, head = _shared.get, _shared.head
