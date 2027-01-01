from visionops_events.diagnostics import latest_check


def test_pending(tmp_path):
    assert latest_check(tmp_path) == {"status": "pending"}


def test_invalid(tmp_path):
    folder = tmp_path / "audit101_1"
    folder.mkdir()
    (folder / "audit.json").write_text("{}", encoding="utf-8")
    assert latest_check(tmp_path) == {"status": "invalid"}
