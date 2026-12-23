from unittest.mock import Mock

import pytest
import requests

from src.api_client import APIError, BaseAPIClient


@pytest.fixture
def client(monkeypatch):
    client = BaseAPIClient("https://example.invalid/", timeout=4)
    monkeypatch.setattr(client.session, "get", Mock())
    yield client
    client.session.close()


def set_response(client, content, status=200):
    response = requests.Response()
    response.status_code = status
    response.url = "https://example.invalid/observations"
    response._content = content
    client.session.get.return_value = response


def test_get_json_returns_an_object_and_forwards_request_options(client):
    set_response(client, b'{"results": []}')

    assert client.get_json("/observations", {"limit": 3}) == {"results": []}
    client.session.get.assert_called_once_with(
        "https://example.invalid/observations",
        params={"limit": 3},
        headers={"Accept": "application/json"},
        timeout=4,
    )


@pytest.mark.parametrize(
    ("content", "status", "message"),
    [
        (b"<html>unavailable</html>", 200, "Invalid JSON returned by"),
        (b"[]", 200, "Unexpected response shape from"),
        (b'{"results": []}', 503, "Unable to fetch data from"),
    ],
)
def test_get_json_reports_response_failures(client, content, status, message):
    set_response(client, content, status)

    with pytest.raises(APIError, match=message):
        client.get_json("/observations")


def test_get_json_reports_a_timeout(client):
    client.session.get.side_effect = requests.Timeout

    with pytest.raises(APIError, match="timed out"):
        client.get_json("/observations")
