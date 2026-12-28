"""Reading the request log in tests."""

import sqlite3


def request_log_rows(db_path):
    """The rows in a request-log file, oldest first."""
    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        return [dict(row) for row in conn.execute("SELECT * FROM api_request_logs ORDER BY timestamp")]
