import pytest


@pytest.fixture(autouse=True)
def discard_unsaved_annotations(request, monkeypatch):
    if not request.node.path.name.startswith("test_gui"):
        return
    from qtpy import QtWidgets

    # Allow Qt to close modified test windows during teardown.
    warning = QtWidgets.QMessageBox.warning

    def respond(parent, title, *args, **kwargs):
        if title == "Unsaved annotations":
            return QtWidgets.QMessageBox.Discard
        return warning(parent, title, *args, **kwargs)

    monkeypatch.setattr(QtWidgets.QMessageBox, "warning", respond)
