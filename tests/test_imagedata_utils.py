"""Coordinate conversions and image loading helpers in imagedata_utils."""

import os

import numpy as np
import pytest

try:
    import invesalius_rs  # noqa: F401
except ImportError:
    pytest.skip("invesalius_rs is not built in this checkout", allow_module_level=True)

from invesalius.data import imagedata_utils


class _FakeSlice:
    def __init__(self, affine, matrix):
        self.affine = affine
        self.matrix = matrix
        self.spacing = (1.0, 2.0, 3.0)


def test_world_to_invesalius_is_the_inverse_of_invesalius_to_world(monkeypatch):
    # A translation makes a wrong matrix order visible.
    affine = np.eye(4)
    affine[:3, 3] = (10.0, 20.0, 30.0)
    fake = _FakeSlice(affine, np.zeros((20, 24, 16)))
    monkeypatch.setattr(imagedata_utils.sl, "Slice", lambda: fake)

    position = np.array([12.5, -4.0, 7.0])
    orientation = np.array([10.0, 20.0, 30.0])

    world_position, world_orientation = imagedata_utils.convert_invesalius_to_world(
        position, orientation
    )
    back_position, back_orientation = imagedata_utils.convert_world_to_invesalius(
        world_position, world_orientation
    )

    np.testing.assert_allclose(back_position, position)
    np.testing.assert_allclose(back_orientation, orientation, atol=1e-6)


def test_world_conversion_needs_a_project_affine(monkeypatch):
    fake = _FakeSlice(None, np.zeros((20, 24, 16)))
    monkeypatch.setattr(imagedata_utils.sl, "Slice", lambda: fake)
    assert imagedata_utils.convert_world_to_invesalius([0.0, 0.0, 0.0], [0.0, 0.0, 0.0]) == (
        None,
        None,
    )


def test_world_conversion_needs_a_loaded_matrix(monkeypatch):
    fake = _FakeSlice(np.eye(4), None)
    monkeypatch.setattr(imagedata_utils.sl, "Slice", lambda: fake)
    assert imagedata_utils.convert_world_to_invesalius([0.0, 0.0, 0.0], [0.0, 0.0, 0.0]) == (
        None,
        None,
    )


@pytest.mark.parametrize("columns", [4, 6])
@pytest.mark.parametrize("orientation", ["AXIAL", "CORONAL", "SAGITTAL"])
def test_dcm2memmap_keeps_every_pixel(monkeypatch, orientation, columns):
    # Rows and columns differ in one case, so swapping them can't go unnoticed.
    n_slices, rows = 3, 4
    volume = np.arange(n_slices * rows * columns, dtype=np.int16).reshape(n_slices, rows, columns)
    monkeypatch.setattr(
        imagedata_utils, "read_dcm_slice_as_np2", lambda index, resolution: volume[index]
    )
    monkeypatch.setattr(imagedata_utils.vtk_utils, "ShowProgress", lambda *args: lambda *args: None)

    matrix, scalar_range, filename = imagedata_utils.dcm2memmap(
        range(n_slices), (columns, rows), orientation, 1.0
    )
    result = np.array(matrix)
    del matrix
    os.remove(filename)

    # Images are stored bottom row first; coronal slices are also stored in reverse order.
    upside_down = volume[:, ::-1, :]
    expected = {
        "AXIAL": upside_down,
        "CORONAL": upside_down[::-1].transpose(1, 0, 2),
        "SAGITTAL": upside_down.transpose(1, 2, 0),
    }[orientation]
    np.testing.assert_array_equal(result, expected)
    assert scalar_range == (volume.min(), volume.max())
