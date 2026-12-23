import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from wx_models import web


@pytest.fixture
def server():
    """Answer with each status in turn, and note how many requests came."""
    statuses = []

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(statuses.pop(0))
            self.send_header("Content-Length", "0")
            self.end_headers()

        def log_message(self, *args):
            pass

    http = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=http.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{http.server_port}/", statuses
    http.shutdown()


def test_a_brief_failure_is_tried_again(server):
    url, statuses = server
    statuses += [503, 200]
    assert web.get(url, timeout=10).ok


def test_a_missing_file_is_not_tried_again(server):
    url, statuses = server
    statuses += [404, 200]
    assert web.get(url, timeout=10).status_code == 404
    assert statuses == [200]
