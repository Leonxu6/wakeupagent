import os

import diagnostics


def test_model_check_rejects_regular_file_swap_after_metadata_check(tmp_path, monkeypatch):
    model = tmp_path / "model.task"
    replacement = tmp_path / "replacement.task"
    model.write_bytes(b"expected model")
    replacement.write_bytes(b"replacement model")
    original_open = diagnostics.os.open

    def swap_then_open(path, flags):
        model.unlink()
        replacement.replace(model)
        return original_open(path, flags)

    monkeypatch.setattr(diagnostics.os, "open", swap_then_open)

    check = diagnostics._model_check("model", model)

    assert check.ok is False
    assert check.detail == f"model file changed while checking: {model}"
    assert os.path.exists(model)
