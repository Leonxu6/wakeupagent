import pytest

from network_validation import decode_safe_url_path


def test_decode_safe_url_path_accepts_valid_percent_encoded_utf8():
    assert decode_safe_url_path("/notes/%E4%B8%AD") == "/notes/中"


@pytest.mark.parametrize("path", ["/%", "/%2", "/%GG", "/%FF"])
def test_decode_safe_url_path_rejects_malformed_percent_encoding(path):
    with pytest.raises(ValueError, match="percent encoding"):
        decode_safe_url_path(path)


@pytest.mark.parametrize("path", ["/%252", "/%252G", "/%25252G"])
def test_decode_safe_url_path_rejects_nested_malformed_percent_encoding(path):
    with pytest.raises(ValueError, match="percent encoding"):
        decode_safe_url_path(path)


@pytest.mark.parametrize("path", ["/safe/%5Csecret", "/safe/%0Aheader", "/safe%2Fadmin"])
def test_decode_safe_url_path_rejects_encoded_controls_and_backslashes(path):
    with pytest.raises(ValueError, match="unsafe encoded characters|encoded slash"):
        decode_safe_url_path(path)


@pytest.mark.parametrize(
    "path",
    [
        "/safe/%2e%2e/secret",
        "/safe/./item",
        "/safe/%252e%252e/secret",
    ],
)
def test_decode_safe_url_path_rejects_dot_segments_after_decoding(path):
    with pytest.raises(ValueError, match="dot segments"):
        decode_safe_url_path(path)


@pytest.mark.parametrize(
    "path",
    [
        "/safe%252Fadmin",
        "/safe/%255Csecret",
        "/safe/%250Aheader",
    ],
)
def test_decode_safe_url_path_rejects_nested_encoded_boundaries(path):
    with pytest.raises(ValueError, match="unsafe encoded characters|encoded slash"):
        decode_safe_url_path(path)


def test_decode_safe_url_path_bounds_direct_callers():
    with pytest.raises(ValueError, match="at most 4096"):
        decode_safe_url_path("/" + "a" * 4096)
