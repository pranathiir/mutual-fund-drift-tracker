"""TLS verification must stay enabled."""

import inspect

from src import http_client, ingest


def test_http_get_forces_verify_true():
    source = inspect.getsource(http_client.http_get)
    assert "verify=True" in source
    assert "verify=False" not in source


def test_ingest_does_not_disable_ssl():
    source = inspect.getsource(ingest)
    assert "disable_warnings" not in source
    assert "_create_unverified_context" not in source
    assert "verify=False" not in source
