import csv
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "study_runners"))
import common
import prepare_w2s
import run_studies
import posttune_de


def test_rank_weighted_is_descending_and_higher_is_better():
    assert common.rank_weighted([1.0, 0.0]) == 0.2
    assert common.rank_weighted([0.0, 1.0]) == 0.2
    assert common.rank_weighted([]) == 0.0


def test_reconstruction_metrics_identity():
    image = np.arange(64 * 64, dtype=np.uint8).reshape(64, 64)
    assert common.recon_score(image, image) == 1.0
    assert common.psnr(image, image) == float("inf")
    assert common.ssim(image, image) == 1.0


def test_load_w2s_pair_manifest(tmp_path):
    root = tmp_path / "w2s"
    root.mkdir()
    (root / "inputs").mkdir()
    (root / "targets").mkdir()
    image = np.full((16, 16), 10, np.uint8)
    target = np.full((16, 16), 20, np.uint8)
    assert cv2.imwrite(str(root / "inputs" / "a.png"), image)
    assert cv2.imwrite(str(root / "targets" / "a.png"), target)
    with open(root / "dataset.csv", "w", newline="") as fh:
        writer = csv.writer(fh, delimiter=";")
        writer.writerow(["set", "input", "target"])
        writer.writerow(["training", "inputs/a.png", "targets/a.png"])
        writer.writerow(["testing", "inputs/a.png", "targets/a.png"])

    train, test = common.load_w2s(str(root))
    assert len(train) == len(test) == 1
    assert len(train[0][0]) == 1
    assert np.array_equal(train[0][0][0], image)
    assert np.array_equal(test[0][1], target)


def test_prepare_w2s_groups_related_samples_into_same_split(tmp_path, monkeypatch):
    source = tmp_path / "normalized"
    for subset in ("avg1", "avg400"):
        (source / subset).mkdir(parents=True)
    for stem in ("001_0", "001_1", "002_0", "003_0", "004_0"):
        arr = np.zeros((12, 12), np.float32)
        np.save(source / "avg1" / f"{stem}.npy", arr)
        np.save(source / "avg400" / f"{stem}.npy", arr + 1.0)

    output = tmp_path / "export"
    monkeypatch.setattr(sys, "argv", [
        "prepare_w2s.py", "--source", str(source), "--output", str(output),
        "--test-fraction", "0.25",
    ])
    prepare_w2s.main()

    with open(output / "dataset.csv", newline="") as fh:
        rows = list(csv.DictReader(fh, delimiter=";"))
    assert len(rows) == 5
    split_by_group = {}
    for row in rows:
        group = os.path.basename(row["input"]).split("_", 1)[0]
        assert group not in split_by_group or split_by_group[group] == row["set"]
        split_by_group[group] = row["set"]
        image = cv2.imread(str(output / row["input"]), cv2.IMREAD_GRAYSCALE)
        assert image is not None
        assert int(image.mean()) == 155
        assert cv2.imread(str(output / row["target"]), cv2.IMREAD_GRAYSCALE) is not None
    assert {row["set"] for row in rows} == {"training", "testing"}


def test_parse_seed_ranges():
    assert run_studies.parse_ints("0-2,5,7-8") == [0, 1, 2, 5, 7, 8]


def test_posttune_prefers_final_model_records(tmp_path):
    log = tmp_path / "run.log"
    log.write_text(
        ">> 1 Add(X0, X1)\n"
        "iteration 10\n"
        "FINAL_MODEL {\"output\": 0, \"expr\": \"Threshold(X0)\", "
        "\"params\": [10, 128]}\n"
        "FINAL_MODEL {\"output\": 1, \"expr\": \"X1\", \"params\": []}\n"
    )
    models = posttune_de.parse_log_models(str(log), expected_count=2)
    assert [m["expr"] for m in models] == ["Threshold(X0)", "X1"]
    assert models[0]["params"] == [10, 128]


def test_posttune_legacy_parser_uses_last_complete_block(tmp_path):
    log = tmp_path / "old.log"
    log.write_text(
        ">> 1 X0\n>> 2 X1\nstep\n"
        ">> 3 X2\n>> 4 X3\n>> 5 X4\n"
    )
    models = posttune_de.parse_log_models(str(log), expected_count=2)
    assert [m["expr"] for m in models] == ["X0", "X1"]
