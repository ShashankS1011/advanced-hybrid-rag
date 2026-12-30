"""Check structured logs without configuring the test runner's own handlers."""

import json
import logging
import sys
from unittest.mock import patch

from src.logging_utils import JsonFormatter, configure_logging


def test_json_log_formats_message_and_preserves_zero_elapsed_time():
    record = logging.LogRecord("index", logging.INFO, "index.py", 1, "Indexed %s", ("sample",), None)
    record.created = 0
    record.request_id = "req-7"
    record.doc_id = "doc-2"
    record.elapsed_ms = 0
    record.path = None

    assert json.loads(JsonFormatter().format(record)) == {
        "timestamp": "1970-01-01T00:00:00+00:00",
        "level": "INFO",
        "logger": "index",
        "message": "Indexed sample",
        "request_id": "req-7",
        "doc_id": "doc-2",
        "elapsed_ms": 0,
    }


def test_exception_is_part_of_a_single_json_line():
    try:
        raise ValueError("missing document")
    except ValueError:
        record = logging.LogRecord("index", logging.ERROR, "index.py", 1, "Index failed", (), sys.exc_info())

    line = JsonFormatter().format(record)
    assert len(line.splitlines()) == 1
    payload = json.loads(line)
    assert payload["message"] == "Index failed"
    assert "Traceback" in payload["exception"]
    assert payload["exception"].endswith("ValueError: missing document")
    assert "request_id" not in payload


def test_switching_formats_reuses_the_root_handler(capsys):
    root = logging.RootLogger(logging.WARNING)
    with patch("src.logging_utils.logging.getLogger", return_value=root):
        configure_logging("json")
        (handler,) = root.handlers
        root.info("first")
        configure_logging("text", level=logging.DEBUG)
        root.debug("second")
        configure_logging("json")
        root.info("third")

    assert root.handlers == [handler]
    first, second, third = capsys.readouterr().err.splitlines()
    assert json.loads(first)["message"] == "first"
    assert second.endswith("DEBUG [root] second")
    assert json.loads(third)["message"] == "third"
