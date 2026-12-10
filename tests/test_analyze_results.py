import cv2
import numpy as np

import analyze_results


def test_infix_subtraction_renders_intermediate_and_output_images(
    tmp_path, monkeypatch
):
    x4 = np.tile(np.arange(32, dtype=np.uint8), (24, 1)) + 100
    x3 = np.tile(np.arange(24, dtype=np.uint8)[:, None], (1, 32))
    monkeypatch.setattr(
        analyze_results,
        "_load_sample_channels",
        lambda _dataset, _split: ({4: x4, 3: x3}, "fixture.png"),
    )
    graph_path = tmp_path / "subtraction.png"

    ok = analyze_results._draw_expression(
        "(X4) - (X3)", graph_path, "fixture", "fixture",
        sample_split="testing",
    )

    assert ok
    assert graph_path.is_file()
    output_path = tmp_path / "subtraction_output.png"
    output = cv2.imread(str(output_path), cv2.IMREAD_GRAYSCALE)
    assert output is not None
    assert output.min() < output.max()
