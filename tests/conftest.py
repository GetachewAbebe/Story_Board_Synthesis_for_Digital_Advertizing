import pytest
from PIL import Image


@pytest.fixture
def make(tmp_path):
    def _make(name, size, color, mode="RGB"):
        path = tmp_path / name
        Image.new(mode, size, color).save(path)
        return str(path)
    return _make
