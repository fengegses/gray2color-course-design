import numpy as np

from gray2color.color.rgb_xyz_lab import rgb_to_lab, lab_to_rgb
from gray2color.canvas.blend import alpha_over
from gray2color.canvas.selection import Selection
from gray2color.canvas.undo import UndoStack, ArrayCommand
from gray2color.canvas.layers import Layer, composite_layers
from gray2color.canvas.project_io import save_project, load_project
from gray2color.canvas.flood_fill import flood_fill


def test_lab_roundtrip():
    rgb = np.random.default_rng(0).random((16, 16, 3)).astype(np.float32)
    lab = rgb_to_lab(rgb)
    back = lab_to_rgb(lab)
    assert np.abs(back - rgb).mean() < 0.02


def test_blend_normal_formula():
    src = np.ones((2, 2, 3), np.float32)
    dst = np.zeros((2, 2, 3), np.float32)
    out, a = alpha_over(src, dst, 0.5, 0.5)
    assert np.allclose(a, 0.75)
    assert np.allclose(out, 2.0 / 3.0)


def test_selection_ops():
    h, w = 10, 10
    a = Selection.rectangle(h, w, 0, 0, 5, 5)
    b = Selection.rectangle(h, w, 3, 3, 8, 8)
    assert a.add(b).mask.sum() > a.mask.sum()
    assert a.intersect(b).mask.sum() > 0
    assert a.subtract(b).mask.sum() > 0
    assert a.invert().mask.sum() == h * w - a.mask.sum()


def test_undo_boundary():
    arr = np.zeros(3)
    stack = UndoStack()
    assert stack.undo() is None
    assert stack.redo() is None

    cmd = ArrayCommand(arr, arr.copy(), np.ones(3))
    stack.push(cmd)
    stack.undo()
    assert np.allclose(arr, 0)
    stack.redo()
    assert np.allclose(arr, 1)

    stack.push(ArrayCommand(arr, arr.copy(), np.full(3, 2)))
    assert not stack.can_redo()


def test_flood_fill():
    img = np.zeros((5, 5, 3), np.float32)
    img[0, 0] = 1.0
    out, mask = flood_fill(
        img, (0, 0), np.array([1, 0, 0], np.float32),
        tolerance=0.1, connectivity=4
    )
    assert mask.sum() == 1
    assert np.allclose(out[0, 0], [1, 0, 0])


def test_project_roundtrip(tmp_path):
    l = Layer(
        np.random.rand(8, 8, 3).astype(np.float32),
        np.ones((8, 8), np.float32),
        "L1"
    )
    p = tmp_path / "a.g2c"
    save_project(p, 8, 8, [l], selection_mask=np.ones((8, 8), bool))
    data = load_project(p)
    assert data["width"] == 8
    assert data["height"] == 8
    assert len(data["layers"]) == 1
    assert np.allclose(data["layers"][0].rgb, l.rgb, atol=1 / 255)