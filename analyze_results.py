#!/usr/bin/env python3
"""Summarize experiment results and create plots from a results directory.

Supports legacy ``run_*.csv`` histories and aggregate study ``results.csv``
files. Inputs are read from CSV files only. Scores are assumed to be maximized.

Examples:
    python analyze_results.py results
    python analyze_results.py reports/studies/20261207T001932Z_123bb4
    python analyze_results.py results --dataset dent_Epithelium
"""

from __future__ import annotations

import argparse
import ast
import csv
import json
import math
import os
import re
import statistics
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class Run:
    method: str
    dataset: str
    run_id: str
    score: float
    train_score: float | None = None
    test_score: float | None = None
    best_evolution_score: float | None = None
    parameters: list[int] | None = None
    task: str = "default"
    history: list[tuple[float, float]] = field(default_factory=list)
    expression: str | None = None
    source: str = ""


@dataclass
class DETuning:
    dataset: str
    run_id: str
    output: str
    expression: str
    constants_before: list[int]
    constants_after: list[int]
    train_loss_before: float
    train_loss_after: float
    test_loss_before: float
    test_loss_after: float
    seed: str
    budget: str
    curve: list[tuple[float, float]] = field(default_factory=list)


def _float(value: Any) -> float | None:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def _safe_name(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", value).strip("_") or "unknown"


def _read_legacy_run(
    path: Path, root: Path, default_method: str, maximize: bool
) -> Run | None:
    """Read alternating expression / evaluation rows from a legacy run file."""
    lines = path.read_text(errors="replace").splitlines()
    parent = path.parent.name
    # Legacy results/<dataset>/run_N.csv files do not encode the method.
    method = default_method
    dataset = parent
    rel_parts = path.relative_to(root).parts
    known_method = next(
        (part for part in rel_parts[:-1]
         if part.lower() in {
             "pyegg", "pyeggsr", "pycgp", "cgp",
             "paper", "sat", "more_functions",
         }),
        None,
    )
    if known_method:
        method = known_method
        dataset = next(
            (part for part in rel_parts[:-1] if part != known_method), parent
        )

    history: list[tuple[float, float]] = []
    current_expression: str | None = None
    best_expression: str | None = None
    best_score: float | None = None
    final_model: dict[str, Any] | None = None
    train_score: float | None = None
    test_score: float | None = None
    best_evolution_score: float | None = None
    for line in lines:
        stripped = line.strip()
        if stripped.startswith("FINAL_MODEL "):
            try:
                model = json.loads(stripped[len("FINAL_MODEL "):])
            except json.JSONDecodeError:
                model = None
            if isinstance(model, dict):
                final_model = model
            continue
        if stripped.lower().startswith("best evolution score:"):
            best_evolution_score = _float(stripped.split(":", 1)[1])
            continue
        if stripped.startswith(">>"):
            current_expression = re.sub(r"^>>\s*(?:\d+\s+)?", "", stripped)
            continue
        match = re.match(
            r"^\s*(?:(\d+)\s*,\s*)?([-+]?(?:\d+(?:\.\d*)?|\.\d+)"
            r"(?:[eE][-+]?\d+)?)\s*$",
            stripped,
        )
        if match:
            x = float(match.group(1)) if match.group(1) else len(history) + 1
            score = float(match.group(2))
            history.append((x, score))
            if best_score is None or (score > best_score if maximize else score < best_score):
                best_score, best_expression = score, current_expression
        elif stripped.lower().startswith("score:"):
            score = _float(stripped.split(":", 1)[1])
            if score is not None and (
                best_score is None or
                (score > best_score if maximize else score < best_score)
            ):
                best_score, best_expression = score, current_expression
        elif stripped.lower().startswith("final training score:"):
            train_score = _float(stripped.split(":", 1)[1])
            if train_score is not None:
                best_score = train_score
        elif stripped.lower().startswith("final test score:"):
            test_match = re.search(
                r"Final test score:\s*([-+]?(?:\d+(?:\.\d*)?|\.\d+)"
                r"(?:[eE][-+]?\d+)?)",
                stripped,
                re.IGNORECASE,
            )
            test_score = _float(test_match.group(1)) if test_match else None

    if best_score is None:
        return None
    if final_model:
        best_expression = final_model.get("expr", best_expression)
        parameter_values = final_model.get("params")
    else:
        parameter_values = None
    if train_score is None:
        train_score = best_score
    reported_score = test_score if test_score is not None else best_score
    run_id = path.stem.removeprefix("run_")
    return Run(
        method, dataset, run_id, reported_score, train_score=train_score,
        test_score=test_score, best_evolution_score=best_evolution_score,
        parameters=(
            [int(value) for value in parameter_values]
            if isinstance(parameter_values, list) else None
        ),
        history=history, expression=best_expression, source=str(path),
    )


def _csv_result_run(row: dict[str, Any], source: Path,
                    default_method: str) -> Run | None:
    if str(row.get("status", "ok")).lower() not in {"ok", "success", "succeeded"}:
        return None
    score = _float(row.get("test_fitness"))
    if score is None:
        score = _float(row.get("final_fitness", row.get("score")))
    if score is None:
        return None

    method = str(row.get("method") or default_method)
    dataset = str(row.get("dataset") or source.parent.name)
    run_id = str(row.get("seed", row.get("run", row.get("run_id", "1"))))
    raw_params = row.get("parameters", row.get("params"))
    try:
        parameters = json.loads(raw_params) if isinstance(raw_params, str) else raw_params
        parameters = [int(value) for value in parameters] if parameters is not None else None
    except (TypeError, ValueError, json.JSONDecodeError):
        parameters = None
    return Run(
        method=method,
        dataset=dataset,
        run_id=run_id,
        score=score,
        train_score=_float(row.get("train_fitness")),
        test_score=_float(row.get("test_fitness")),
        best_evolution_score=_float(row.get("best_evolution_score")),
        parameters=parameters,
        task=str(row.get("task", "default")),
        expression=(row.get("best_expression") or row.get("expression") or None),
        source=str(source),
    )


def load_runs(
    root: Path, default_method: str = "pyeggSR", maximize: bool = True
) -> list[Run]:
    runs: list[Run] = []

    for csv_path in root.rglob("results.csv"):
        with csv_path.open(newline="", errors="replace") as fh:
            for row in csv.DictReader(fh):
                run = _csv_result_run(row, csv_path, default_method)
                if run:
                    runs.append(run)

    for path in root.rglob("run_*.csv"):
        run = _read_legacy_run(path, root, default_method, maximize)
        if run:
            runs.append(run)
    return runs


def _parse_constants(value: str) -> list[int]:
    try:
        parsed = json.loads(value)
        return [int(item) for item in parsed]
    except (TypeError, ValueError, json.JSONDecodeError):
        return []


def load_de_tunings(root: Path) -> list[DETuning]:
    """Load DE tuning summaries and companion evaluation-history CSVs."""
    records: list[DETuning] = []
    for path in root.rglob("*_tuned.csv"):
        if path.stem.endswith("_convergence"):
            continue
        conv_path = path.with_name(f"{path.stem}_convergence.csv")
        curves: dict[str, list[tuple[float, float]]] = {}
        if conv_path.is_file():
            with conv_path.open(newline="", errors="replace") as fh:
                for row in csv.DictReader(fh):
                    output = str(row.get("output", "0"))
                    step, loss = _float(row.get("evaluation")), _float(
                        row.get("best_train_loss")
                    )
                    if step is not None and loss is not None:
                        curves.setdefault(output, []).append((step, loss))

        with path.open(newline="", errors="replace") as fh:
            for row in csv.DictReader(fh):
                required = (
                    "train_loss_before", "train_loss_after",
                    "test_loss_before", "test_loss_after",
                )
                vals = {key: _float(row.get(key)) for key in required}
                if any(value is None for value in vals.values()):
                    continue
                dataset = str(row.get("dataset") or path.parent.name)
                source_run = str(row.get("source_run") or path.stem)
                run_id = os.path.splitext(source_run)[0].removeprefix("run_")
                output = str(row.get("output", "0"))
                records.append(DETuning(
                    dataset=dataset,
                    run_id=run_id,
                    output=output,
                    expression=str(row.get("expression", "")),
                    constants_before=_parse_constants(row.get("constants_before", "")),
                    constants_after=_parse_constants(row.get("constants_after", "")),
                    train_loss_before=vals["train_loss_before"],
                    train_loss_after=vals["train_loss_after"],
                    test_loss_before=vals["test_loss_before"],
                    test_loss_after=vals["test_loss_after"],
                    seed=str(row.get("seed", "")),
                    budget=str(row.get("budget", "")),
                    curve=curves.get(output, []),
                ))
    return records


def _load_sample_channels(
    dataset: str, split: str
) -> tuple[dict[int, Any] | None, str | None]:
    """Load the first sample in a split as the six X0..X5 channels."""
    dataset_dir = Path(__file__).resolve().parent / "datasets" / dataset
    manifest = dataset_dir / "dataset.csv"
    if not manifest.is_file():
        return None, None
    with manifest.open(newline="") as fh:
        rows = list(csv.DictReader(fh, delimiter=";"))
    row = next(
        (item for item in rows if item.get("set", "").lower() == split),
        None,
    )
    if row is None:
        return None, None
    image_path = dataset_dir / row["input"]
    try:
        import readimage
        old_scale = readimage.TRAIN_SCALE
        old_test_scale = readimage.TEST_SCALE
        try:
            readimage.TRAIN_SCALE = 0.25
            readimage.TEST_SCALE = 1.0
            channels, _ = readimage._read_inputs(
                str(image_path), isTest=(split == "testing")
            )
        finally:
            readimage.TRAIN_SCALE = old_scale
            readimage.TEST_SCALE = old_test_scale
    except (ImportError, OSError, ValueError):
        return None, None
    return {i: channel for i, channel in enumerate(channels)}, row["input"]


def _preview_image(value: Any):
    """Convert an intermediate evaluator value to a displayable image."""
    import numpy as np

    if value is None:
        return None
    array = np.asarray(value)
    if array.ndim == 0:
        return None
    if array.ndim == 3:
        array = array[..., 0]
    if array.ndim != 2 or not array.size:
        return None
    source_dtype = array.dtype
    array = np.nan_to_num(array.astype(float), nan=0.0, posinf=0.0, neginf=0.0)
    low, high = float(array.min()), float(array.max())
    if high <= low:
        return np.zeros(array.shape, dtype=np.uint8)
    if source_dtype == np.uint8 and low >= 0 and high <= 255:
        return array.astype(np.uint8)
    if low >= 0 and high <= 1:
        array = array * 255
    else:
        array = (array - low) * (255.0 / (high - low))
    return np.clip(array, 0, 255).astype(np.uint8)


def _draw_expression(
    expression: str,
    output: Path,
    title: str,
    dataset: str,
    parameters: list[int] | None = None,
    sample_split: str = "testing",
    standalone_only: bool = False,
    save_standalone: bool = True,
) -> bool:
    """Render an expression as a left-to-right CGP-style node graph."""
    try:
        tree = ast.parse(expression, mode="eval").body
    except (SyntaxError, ValueError):
        return False

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyBboxPatch, Patch, Rectangle

    nodes: list[dict[str, Any]] = []
    edges: list[tuple[int, int]] = []
    input_nodes: dict[str, tuple[int, Any, Any]] = {}
    shared_subexpressions: dict[str, tuple[int, Any, Any]] = {}
    leaf_order: list[int] = []
    sample_data, sample_name = _load_sample_channels(dataset, sample_split)
    try:
        import expr as expr_mod
    except ImportError:
        expr_mod = None
    evaluator = None
    if sample_data is not None:
        try:
            import find_equivalences as evaluator
        except ImportError:
            evaluator = None
    binop_names = {
        ast.Add: ("Add", "Add"),
        ast.Sub: ("Subtract", "Sub"),
        ast.Mult: ("Multiply", "Mul"),
        ast.Div: ("Divide", "Div"),
        ast.Pow: ("Power", "Pow"),
        ast.BitAnd: ("BitwiseAnd", "BitwiseAnd"),
        ast.BitOr: ("BitwiseOr", "BitwiseOr"),
        ast.BitXor: ("BitwiseXor", "BitwiseXor"),
    }

    def apply_operator(expr_node: Any, values: list[Any]):
        parameter_count = (
            expr_mod.number_of_consts(expr_node) if expr_mod is not None else 0
        )
        used_params = (parameters or [])[:parameter_count]
        if parameter_count and len(used_params) < parameter_count:
            return None, used_params, parameter_count, (
                f"needs {parameter_count} parameters; "
                f"only {len(used_params)} available"
            )
        if evaluator is None:
            return None, used_params, parameter_count, "evaluator unavailable"
        if any(value is None for value in values):
            return None, used_params, parameter_count, "an input preview is unavailable"
        function = evaluator.FUNCTIONS.get(type(expr_node))
        if function is None:
            return None, used_params, parameter_count, "operator has no evaluator"
        try:
            return function(values, used_params), used_params, parameter_count, None
        except Exception as exc:
            return None, used_params, parameter_count, (
                f"{type(exc).__name__}: {exc}"
            )

    def add_node(
        label: str,
        kind: str,
        children: list[int] | None = None,
        preview: Any = None,
        params: list[int] | None = None,
        required_params: int = 0,
        preview_error: str | None = None,
    ) -> int:
        index = len(nodes)
        nodes.append({
            "label": label,
            "kind": kind,
            "children": children or [],
            "preview": _preview_image(preview),
            "params": params or [],
            "required_params": required_params,
            "preview_error": preview_error,
        })
        for child in children or []:
            edges.append((child, index))
        return index

    def build(node: ast.AST) -> tuple[int, Any, Any]:
        if isinstance(node, ast.Name):
            if node.id not in input_nodes:
                match = re.fullmatch(r"X(\d+)", node.id)
                input_value = (
                    sample_data.get(int(match.group(1)))
                    if sample_data is not None and match else None
                )
                expr_node = (
                    expr_mod.Var(int(match.group(1)))
                    if expr_mod is not None and match else None
                )
                input_error = None if input_value is not None else (
                    "sample channel unavailable"
                )
                idx = add_node(
                    node.id, "input", preview=input_value,
                    preview_error=input_error,
                )
                input_nodes[node.id] = (idx, expr_node, input_value)
                leaf_order.append(idx)
            return input_nodes[node.id]
        if isinstance(node, ast.Constant):
            label = str(node.value)
            if label not in input_nodes:
                idx = add_node(label, "constant")
                input_nodes[label] = (idx, None, node.value)
                leaf_order.append(idx)
            return input_nodes[label]
        if isinstance(node, ast.Call):
            key = ast.dump(node, include_attributes=False)
            if key in shared_subexpressions:
                return shared_subexpressions[key]
            label = ast.unparse(node.func)
            children = [build(child) for child in node.args]
            class_name = {"exp": "Exp", "log": "Log"}.get(label, label)
            cls = getattr(expr_mod, class_name, None) if expr_mod else None
            expr_node = (
                cls(*[child[1] for child in children])
                if cls and all(child[1] is not None for child in children)
                else None
            )
            value, used_params, required_params, preview_error = (
                apply_operator(expr_node, [child[2] for child in children])
                if expr_node is not None else (
                    None, [], 0, f"{class_name} is not in the expression grammar"
                )
            )
            idx = add_node(
                label, "function", [child[0] for child in children],
                preview=value, params=used_params,
                required_params=required_params,
                preview_error=preview_error,
            )
            result = (idx, expr_node, value)
            shared_subexpressions[key] = result
            return result
        if isinstance(node, ast.BinOp):
            key = ast.dump(node, include_attributes=False)
            if key in shared_subexpressions:
                return shared_subexpressions[key]
            label, class_name = binop_names.get(
                type(node.op), (type(node.op).__name__, type(node.op).__name__)
            )
            children = [build(node.left), build(node.right)]
            cls = getattr(expr_mod, class_name, None) if expr_mod else None
            expr_node = (
                cls(children[0][1], children[1][1])
                if cls and all(child[1] is not None for child in children)
                else None
            )
            value, used_params, required_params, preview_error = (
                apply_operator(expr_node, [child[2] for child in children])
                if expr_node is not None else (
                    None, [], 0, f"{class_name} is not in the expression grammar"
                )
            )
            idx = add_node(
                label, "function", [child[0] for child in children],
                preview=value, params=used_params,
                required_params=required_params,
                preview_error=preview_error,
            )
            result = (idx, expr_node, value)
            shared_subexpressions[key] = result
            return result
        if isinstance(node, ast.UnaryOp):
            label = "Negate" if isinstance(node.op, ast.USub) else type(node.op).__name__
            child = build(node.operand)
            idx = add_node(
                label, "function", [child[0]],
                preview_error=f"unsupported syntax: {ast.unparse(node)}",
            )
            return idx, None, None
        # Keep unusual syntax visible as a terminal rather than dropping it.
        label = ast.unparse(node)
        if label not in input_nodes:
            idx = add_node(label, "constant")
            input_nodes[label] = (idx, None, None)
            leaf_order.append(idx)
        return input_nodes[label]

    root = build(tree)[0]
    final_image = nodes[root].get("preview")

    def save_output_image(image: Any, image_path: Path) -> bool:
        if image is None:
            return False
        image_fig, image_ax = plt.subplots(figsize=(6, 6))
        image_ax.imshow(image, cmap="gray", vmin=0, vmax=255,
                        interpolation="nearest")
        image_ax.axis("off")
        image_fig.subplots_adjust(left=0, right=1, top=1, bottom=0)
        image_fig.savefig(
            image_path, dpi=200, bbox_inches="tight", pad_inches=0,
        )
        plt.close(image_fig)
        return True

    if standalone_only:
        return save_output_image(final_image, output)

    # Assign columns by dependency depth. Repeated inputs are shared, so the
    # graph shows the expression's DAG structure instead of a syntax tree.
    levels: dict[int, int] = {}

    def get_level(index: int) -> int:
        if index not in levels:
            children = nodes[index]["children"]
            levels[index] = 0 if not children else 1 + max(
                get_level(child) for child in children
            )
        return levels[index]

    for index in range(len(nodes)):
        get_level(index)
    max_level = max(levels.values(), default=0)
    column_spacing = 2.15
    for index, node in enumerate(nodes):
        node["x"] = float(levels[index] * column_spacing)
    output_x = float((max_level + 1) * column_spacing)

    # Distribute leaves vertically and center each operation over its inputs.
    y_by_node: dict[int, float] = {}
    leaf_spacing = 2.5
    for row, index in enumerate(leaf_order):
        y_by_node[index] = ((len(leaf_order) - 1) / 2 - row) * leaf_spacing
    for level in range(1, max_level + 1):
        level_nodes = [i for i in range(len(nodes)) if levels[i] == level]
        for index in level_nodes:
            children = nodes[index]["children"]
            y_by_node[index] = sum(y_by_node[c] for c in children) / len(children)
        ordered = sorted(level_nodes, key=lambda i: y_by_node[i])
        original_mean = statistics.mean(y_by_node[i] for i in ordered) if ordered else 0
        for pos in range(1, len(ordered)):
            previous, current = ordered[pos - 1], ordered[pos]
            if y_by_node[current] - y_by_node[previous] < 2.5:
                y_by_node[current] = y_by_node[previous] + 2.5
        adjusted_mean = statistics.mean(y_by_node[i] for i in ordered) if ordered else 0
        for index in ordered:
            y_by_node[index] += original_mean - adjusted_mean
    for index, node in enumerate(nodes):
        node["y"] = y_by_node[index]

    output_node = len(nodes)
    max_y = max((abs(n["y"]) for n in nodes), default=0)
    fig_w = max(18, min(28, 12.0 + output_x * 0.8))
    fig_h = max(10, min(16, 8.0 + output_x * 0.32))
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))
    ax.set_facecolor("#f7f7f7")
    ax.add_patch(Rectangle(
        (-0.55, -max_y - 1.85), output_x + 1.1, 2 * max_y + 3.0,
        facecolor="#f5f6f6", edgecolor="none", zorder=0,
    ))

    for source, target in edges:
        a, b = nodes[source], nodes[target]
        input_colors = ["#1683d8", "#e58b24", "#13a538", "#9a62bd", "#d34b4b"]
        input_match = re.fullmatch(r"X(\d+)", a["label"])
        if input_match:
            color = input_colors[int(input_match.group(1)) % len(input_colors)]
        elif a["kind"] == "constant":
            color = "#555555"
        else:
            color = "#1683d8"
        ax.annotate(
            "", (b["x"] - 0.58, b["y"]), (a["x"] + 0.58, a["y"]),
            arrowprops={
                "arrowstyle": "-|>", "lw": 1.45, "color": color,
                "linestyle": ":" if a["kind"] == "constant" else "-",
                "connectionstyle": "arc3,rad=0.08" if abs(a["y"] - b["y"]) > 0.6 else "arc3",
            },
            zorder=1,
        )

    # Final expression hand-off to a distinct output terminal.
    ax.annotate(
        "", (output_x - 0.58, nodes[root]["y"]),
        (nodes[root]["x"] + 0.58, nodes[root]["y"]),
        arrowprops={"arrowstyle": "-|>", "lw": 1.4, "color": "#222",
                    "linestyle": ":"},
        zorder=1,
    )
    nodes.append({
        "label": "OUT 0", "kind": "output", "x": output_x,
        "y": nodes[root]["y"], "children": [],
        "preview": nodes[root]["preview"], "params": [],
        "required_params": 0,
        "preview_error": nodes[root].get("preview_error"),
    })

    facecolors = {
        "input": "#d9efff",
        "constant": "#fff4d1",
        "function": "#e4f3e5",
        "output": "#fff0b8",
    }
    for index, node in enumerate(nodes):
        x, y = node["x"], node["y"]
        preview = node.get("preview")
        if preview is not None:
            thumb_width, thumb_height = 0.92, 0.68
            thumb_extent = (
                x - thumb_width / 2, x + thumb_width / 2,
                y - 1.48, y - 1.48 + thumb_height,
            )
            ax.imshow(
                preview, cmap="gray", vmin=0, vmax=255, interpolation="nearest",
                aspect="auto", extent=thumb_extent, zorder=2,
            )
            ax.add_patch(Rectangle(
                (thumb_extent[0], thumb_extent[2]), thumb_width, thumb_height,
                facecolor="none", edgecolor="#555", linewidth=0.8, zorder=3,
            ))
        elif node["kind"] in {"input", "function", "output"}:
            thumb_width, thumb_height = 0.92, 0.68
            thumb_extent = (
                x - thumb_width / 2, x + thumb_width / 2,
                y - 1.48, y - 1.48 + thumb_height,
            )
            ax.add_patch(Rectangle(
                (thumb_extent[0], thumb_extent[2]), thumb_width, thumb_height,
                facecolor="#ffe6e6", edgecolor="#b22", linewidth=0.9, zorder=2,
            ))
            ax.text(
                x, y - 1.14, "PREVIEW\nUNAVAILABLE",
                ha="center", va="center", fontsize=5.5, color="#922",
                zorder=3,
            )
        if node["kind"] == "input":
            label = f"{index}:0\nIN {node['label']}"
        elif node["kind"] == "constant":
            label = f"{index}:0\n{node['label']}"
        elif node["kind"] == "function":
            if node["required_params"]:
                parameter_text = (
                    f"p[0:{node['required_params']}]={node['params']}"
                    if len(node["params"]) == node["required_params"]
                    else "p=not recorded"
                )
                label = f"{index}:0\n{node['label']}\n{parameter_text}"
            else:
                label = f"{index}:0\n{node['label']}"
        else:
            label = node["label"]
        if node.get("preview_error") and node["kind"] == "function":
            label += "\npreview failed"
        longest_line = max(map(len, label.splitlines()))
        width = min(2.6, max(0.88, 0.105 * longest_line + 0.5))
        height = (
            0.48 if node["kind"] in {"input", "output", "constant"}
            else 0.72 if node["required_params"] else 0.58
        )
        box = FancyBboxPatch(
            (x - width / 2, y - height / 2), width, height,
            boxstyle="round,pad=0.07,rounding_size=0.07",
            facecolor=facecolors[node["kind"]], edgecolor="#303030",
            linewidth=1.0, zorder=2,
        )
        ax.add_patch(box)
        ax.text(x, y, label, ha="center", va="center", fontsize=8.5,
                weight="medium", zorder=3)

    result_title = f"Result: {title}"
    ax.set_title(result_title, color="#16832b", fontsize=13, weight="bold", pad=17)
    panel_label = "1 · Image CGP"
    if parameters is not None:
        panel_label += f"  |  parameters: {parameters}"
        used_prefix = max(
            (node["required_params"] for node in nodes), default=0
        )
        unused_slots = list(range(used_prefix, len(parameters)))
        if unused_slots:
            panel_label += f"  |  unused parameter slots: {unused_slots}"
    if sample_name:
        panel_label += f"  |  {sample_split} sample: {sample_name}"
    ax.text(output_x / 2, max_y + 1.05, panel_label,
            ha="center", va="center", fontsize=10, weight="bold")
    ax.legend(
        handles=[
            Patch(facecolor=facecolors["input"], edgecolor="#303030", label="input node"),
            Patch(facecolor=facecolors["function"], edgecolor="#303030", label="function node"),
            Patch(facecolor=facecolors["constant"], edgecolor="#303030", label="constant"),
            Patch(facecolor=facecolors["output"], edgecolor="#303030", label="output node"),
        ],
        loc="lower center", bbox_to_anchor=(0.5, -0.05), ncol=4, frameon=False,
    )
    ax.set_xlim(-0.8, output_x + 0.8)
    ax.set_ylim(-max_y - 2.05, max_y + 1.5)
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)
    fig.tight_layout()
    fig.savefig(output, dpi=170, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    if final_image is not None and save_standalone:
        save_output_image(
            final_image, output.with_name(f"{output.stem}_output.png")
        )
    return True


def _save_plots(
    runs: list[Run],
    output_dir: Path,
    maximize: bool,
    de_tunings: list[DETuning] | None = None,
) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    output_dir.mkdir(parents=True, exist_ok=True)
    methods = sorted({r.method for r in runs})
    values = [[r.score for r in runs if r.method == method] for method in methods]
    fig, ax = plt.subplots(figsize=(max(7, len(methods) * 1.25), 5))
    try:
        ax.boxplot(values, tick_labels=methods, showmeans=True)
    except TypeError:  # Matplotlib < 3.9
        ax.boxplot(values, labels=methods, showmeans=True)
    ax.set_ylabel("Test fitness when available; otherwise final fitness")
    ax.set_title("Final results by method")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_dir / "boxplot.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 5))
    plotted = False
    for method in methods:
        curves = [r.history for r in runs if r.method == method and r.history]
        if not curves:
            continue
        max_x = max(x for curve in curves for x, _ in curve)
        xs = np.linspace(0, max_x, 200)
        aligned = []
        for curve in curves:
            curve = sorted(curve)
            cx, cy = zip(*curve)
            aligned.append(np.interp(xs, cx, cy))
        matrix = np.asarray(aligned)
        median = np.median(matrix, axis=0)
        lower, upper = np.percentile(matrix, [25, 75], axis=0)
        ax.plot(xs, median, label=method)
        ax.fill_between(xs, lower, upper, alpha=0.18)
        plotted = True
    if plotted:
        ax.set_xlabel("Evaluation / generation")
        ax.set_ylabel("Fitness")
        ax.set_title("Training convergence (median and IQR)")
        ax.legend()
        ax.grid(alpha=0.25)
    else:
        ax.text(0.5, 0.5, "No per-run training histories were found",
                ha="center", va="center", transform=ax.transAxes)
        ax.set_axis_off()
    fig.tight_layout()
    fig.savefig(output_dir / "convergence.png", dpi=160)
    plt.close(fig)

    _save_de_convergence_plot(de_tunings or [], output_dir / "de_convergence.png")
    _save_cd_plot(runs, output_dir / "critical_difference.png", maximize)


def _save_de_convergence_plot(tunings: list[DETuning], path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    by_dataset: dict[str, list[list[tuple[float, float]]]] = {}
    for record in tunings:
        if record.curve:
            by_dataset.setdefault(record.dataset, []).append(record.curve)

    fig, ax = plt.subplots(figsize=(8, 5))
    if not by_dataset:
        ax.text(
            0.5, 0.5,
            "No DE evaluation histories found.\n"
            "Run posttune_de.py on a FINAL_MODEL run file in this folder "
            "to write the history CSV.",
            ha="center", va="center", transform=ax.transAxes,
        )
        ax.set_axis_off()
    else:
        for dataset, curves in sorted(by_dataset.items()):
            max_x = max(x for curve in curves for x, _ in curve)
            xs = np.linspace(1, max_x, 200)
            aligned = []
            for curve in curves:
                curve = sorted(curve)
                cx, cy = zip(*curve)
                aligned.append(np.interp(xs, cx, cy))
            matrix = np.asarray(aligned)
            median = np.median(matrix, axis=0)
            lower, upper = np.percentile(matrix, [25, 75], axis=0)
            ax.plot(xs, median, label=dataset)
            ax.fill_between(xs, lower, upper, alpha=0.2)
        ax.set_xlabel("DE fitness evaluation")
        ax.set_ylabel("Best training loss (lower is better)")
        ax.set_title("Differential Evolution tuning convergence")
        ax.legend()
        ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def _average_ranks(scores: list[float], maximize: bool) -> list[float]:
    order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=maximize)
    ranks = [0.0] * len(scores)
    i = 0
    while i < len(order):
        j = i + 1
        while j < len(order) and math.isclose(
            scores[order[i]], scores[order[j]], rel_tol=1e-10, abs_tol=1e-12
        ):
            j += 1
        rank = (i + 1 + j) / 2
        for k in range(i, j):
            ranks[order[k]] = rank
        i = j
    return ranks


def _save_cd_plot(runs: list[Run], path: Path, maximize: bool) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    methods = sorted({r.method for r in runs})
    blocks: dict[tuple[str, str], dict[str, list[float]]] = {}
    for run in runs:
        blocks.setdefault((run.task, run.dataset), {}).setdefault(run.method, []).append(run.score)
    # Treat dataset/task combinations as blocks, not repeated seeds.
    complete = {
        key: {method: statistics.mean(vals) for method, vals in methods_map.items()}
        for key, methods_map in blocks.items()
        if len(methods_map) == len(methods)
    }

    fig, ax = plt.subplots(figsize=(max(7, len(methods) * 1.4), 3.2))
    if len(methods) < 2 or len(complete) < 2:
        ax.text(
            0.5, 0.5,
            "Critical-difference diagram needs ≥2 methods and ≥2 complete "
            "dataset/task blocks.\nUse comparable datasets and methods.",
            ha="center", va="center", transform=ax.transAxes,
        )
        ax.set_axis_off()
    else:
        rank_rows = [
            _average_ranks([block[m] for m in methods], maximize)
            for block in complete.values()
        ]
        mean_ranks = np.mean(rank_rows, axis=0)
        n = len(rank_rows)
        cd: float | None = None
        try:
            from scipy.stats import studentized_range
            q = float(studentized_range.ppf(0.95, len(methods), np.inf)) / math.sqrt(2)
            cd = q * math.sqrt(len(methods) * (len(methods) + 1) / (6 * n))
        except (ImportError, ValueError, AttributeError):
            # Approximate Nemenyi q values (alpha=.05, infinite d.f.) keep the
            # diagram useful when SciPy is not installed.
            q_approx = {2: 1.96, 3: 2.34, 4: 2.57, 5: 2.73, 6: 2.85,
                        7: 2.95, 8: 3.03, 9: 3.10, 10: 3.16}
            if len(methods) in q_approx:
                cd = q_approx[len(methods)] * math.sqrt(
                    len(methods) * (len(methods) + 1) / (6 * n)
                )

        order = np.argsort(mean_ranks)
        y = 0.45
        ax.scatter(mean_ranks, np.full(len(methods), y), color="#222", zorder=3)
        ax.hlines(y, 1, len(methods), color="#777", linewidth=1)
        for pos, index in enumerate(order):
            ax.text(mean_ranks[index], y + (0.13 if pos % 2 == 0 else -0.18),
                    f"{methods[index]} ({mean_ranks[index]:.2f})",
                    ha="center", va="center", fontsize=9)
        if cd is not None:
            ax.plot([1, 1 + cd], [0.05, 0.05], color="#c44e52", linewidth=3)
            ax.text(1 + cd / 2, -0.04, f"CD={cd:.2f}", ha="center", fontsize=9)
        ax.set_xlim(0.7, len(methods) + 0.3)
        ax.set_ylim(-0.12, 0.75)
        ax.set_xticks(range(1, len(methods) + 1))
        ax.set_xlabel("Average rank (1 = best)")
        ax.set_yticks([])
        ax.set_title(f"Nemenyi critical-difference diagram (N={n} blocks)")
        ax.spines[["left", "right", "top"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def _format_number(value: float | None) -> str:
    return f"{value:.8g}" if value is not None else "n/a"


def _score_stats(values: list[float]) -> dict[str, Any]:
    return {
        "n": len(values),
        "mean": statistics.mean(values) if values else None,
        "std": statistics.stdev(values) if len(values) > 1 else (
            0.0 if values else None
        ),
    }


def _format_mean_std(stats: dict[str, Any]) -> str:
    if stats["mean"] is None:
        return "--"
    return f"{stats['mean']:.5f} $\\pm$ {stats['std']:.5f}"


def _format_image_table_cell(values: list[float]) -> str:
    stats = _score_stats(values)
    if stats["mean"] is None:
        return "--"
    return f"{stats['mean']:.3f} ({stats['std']:.3f})"


def write_reports(
    runs: list[Run], output_dir: Path, de_tunings: list[DETuning] | None = None
) -> None:
    de_tunings = de_tunings or []
    output_dir.mkdir(parents=True, exist_ok=True)
    lines = ["Final results", "==============", ""]
    for run in sorted(runs, key=lambda r: (r.task, r.dataset, r.method, r.run_id)):
        lines.append(
            f"task={run.task} | dataset={run.dataset} | method={run.method} | "
            f"run={run.run_id} | "
            f"train_fitness={run.train_score if run.train_score is not None else 'n/a'} | "
            f"test_fitness={run.test_score if run.test_score is not None else 'n/a'} | "
            f"best_evolution_score="
            f"{run.best_evolution_score if run.best_evolution_score is not None else 'n/a'} | "
            f"source={run.source}"
        )
    if de_tunings:
        lines += ["", "Differential Evolution tuning", "-----------------------------"]
        for tuning in de_tunings:
            lines.append(
                f"dataset={tuning.dataset} | run={tuning.run_id} | "
                f"output={tuning.output} | constants="
                f"{tuning.constants_before} -> {tuning.constants_after} | "
                f"train_loss={tuning.train_loss_before:.8g} -> "
                f"{tuning.train_loss_after:.8g} | "
                f"test_loss={tuning.test_loss_before:.8g} -> "
                f"{tuning.test_loss_after:.8g} | "
                f"train_fitness={1.0 - tuning.train_loss_before:.8g} -> "
                f"{1.0 - tuning.train_loss_after:.8g} | "
                f"test_fitness={1.0 - tuning.test_loss_before:.8g} -> "
                f"{1.0 - tuning.test_loss_after:.8g} | seed={tuning.seed} | "
                f"budget={tuning.budget}"
            )
    (output_dir / "final_results.txt").write_text("\n".join(lines) + "\n")

    groups = sorted({(r.dataset, r.method) for r in runs})
    stats_by_group: dict[tuple[str, str], dict[str, Any]] = {}
    for dataset, method in groups:
        rows = [r for r in runs if r.dataset == dataset and r.method == method]
        stats_by_group[(dataset, method)] = {}
        for field_name in ("train_score", "test_score"):
            values = [
                getattr(run, field_name) for run in rows
                if getattr(run, field_name) is not None
            ]
            stats_by_group[(dataset, method)][field_name] = {
                "n": len(values),
                "mean": statistics.mean(values) if values else None,
                "std": statistics.stdev(values) if len(values) > 1 else (
                    0.0 if values else None
                ),
            }

    datasets = sorted({r.dataset for r in runs})
    methods = sorted({r.method for r in runs})
    column_spec = "l" + "c" * len(datasets)
    latex = [
        rf"\begin{{tabular}}{{{column_spec}}}",
        r"\toprule",
        "Metric & " + " & ".join(
            r"\texttt{\detokenize{" + dataset + "}}" for dataset in datasets
        ) + r" \\",
        r"\midrule",
    ]
    summary_csv = output_dir / "summary.csv"
    with summary_csv.open("w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow([
            "dataset", "method", "runs", "train_n", "train_mean", "train_std",
            "test_n", "test_mean", "test_std",
        ])
        for dataset, method in groups:
            train = stats_by_group[(dataset, method)]["train_score"]
            test = stats_by_group[(dataset, method)]["test_score"]
            writer.writerow([
                dataset, method,
                sum(r.dataset == dataset and r.method == method for r in runs),
                train["n"], train["mean"],
                train["std"], test["n"], test["mean"], test["std"],
            ])
    for method in methods:
        for field_name, label in (
            ("train_score", f"{method} (train)"),
            ("test_score", f"{method} (test)"),
        ):
            cells = [
                _format_image_table_cell([
                    getattr(run, field_name) for run in runs
                    if run.dataset == dataset and run.method == method
                    and getattr(run, field_name) is not None
                ])
                for dataset in datasets
            ]
            latex.append(f"{label} & " + " & ".join(cells) + r" \\")
    latex += [r"\bottomrule", r"\end{tabular}", ""]
    text = [
        "Dataset/method summary (sample standard deviation; n=1 uses 0)",
        "dataset\tmethod\truns\ttrain_n\ttrain_mean\ttrain_std\t"
        "test_n\ttest_mean\ttest_std",
    ]
    for dataset, method in groups:
        train = stats_by_group[(dataset, method)]["train_score"]
        test = stats_by_group[(dataset, method)]["test_score"]
        count = sum(r.dataset == dataset and r.method == method for r in runs)
        text.append(
            f"{dataset}\t{method}\t{count}\t{train['n']}\t"
            f"{_format_number(train['mean'])}\t"
            f"{_format_number(train['std'])}\t{test['n']}\t"
            f"{_format_number(test['mean'])}\t{_format_number(test['std'])}"
        )
    (output_dir / "summary.txt").write_text("\n".join(text) + "\n")

    if de_tunings:
        de_fields = [
            "dataset", "run", "output", "seed", "budget",
            "constants_before", "constants_after",
            "train_loss_before", "train_loss_after",
            "train_fitness_before", "train_fitness_after",
            "test_loss_before", "test_loss_after",
            "test_fitness_before", "test_fitness_after", "evals",
        ]
        with (output_dir / "de_tuning_summary.csv").open("w", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=de_fields)
            writer.writeheader()
            for record in de_tunings:
                writer.writerow({
                    "dataset": record.dataset,
                    "run": record.run_id,
                    "output": record.output,
                    "seed": record.seed,
                    "budget": record.budget,
                    "constants_before": json.dumps(record.constants_before),
                    "constants_after": json.dumps(record.constants_after),
                    "train_loss_before": record.train_loss_before,
                    "train_loss_after": record.train_loss_after,
                    "train_fitness_before": 1.0 - record.train_loss_before,
                    "train_fitness_after": 1.0 - record.train_loss_after,
                    "test_loss_before": record.test_loss_before,
                    "test_loss_after": record.test_loss_after,
                    "test_fitness_before": 1.0 - record.test_loss_before,
                    "test_fitness_after": 1.0 - record.test_loss_after,
                    "evals": len(record.curve),
                })
        de_datasets = sorted(
            {record.dataset for record in de_tunings} & set(datasets)
        )

        def make_de_phase_table(phase: str) -> list[str]:
            phase_title = "Before tuning" if phase == "before" else "After tuning"
            if not de_datasets:
                return [
                    rf"\noindent\textbf{{DE results {phase_title.lower()}}}",
                    "No DE-tuned dataset overlaps the result datasets.",
                    "",
                ]
            tex = [
                rf"\noindent\textbf{{DE results {phase_title.lower()} "
                r"(fitness = $1-\mathrm{loss}$)}\par",
                rf"\begin{{tabular}}{{l{'c' * len(de_datasets)}}}",
                r"\toprule",
                "Metric & " + " & ".join(
                    r"\texttt{\detokenize{" + dataset + "}}"
                    for dataset in de_datasets
                ) + r" \\",
                r"\midrule",
            ]
            counts = [
                sum(record.dataset == dataset for record in de_tunings)
                for dataset in de_datasets
            ]
            tex.append(
                "DE runs & " + " & ".join(str(count) for count in counts)
                + r" \\"
            )
            for label, field_name in (
                ("DE (train)", "train_loss"),
                ("DE (test)", "test_loss"),
            ):
                cells = []
                for dataset in de_datasets:
                    loss_values = [
                        getattr(record, f"{field_name}_{phase}")
                        for record in de_tunings if record.dataset == dataset
                    ]
                    fitness_values = [1.0 - loss for loss in loss_values]
                    cells.append(_format_image_table_cell(fitness_values))
                tex.append(f"{label} & " + " & ".join(cells) + r" \\")
            tex += [r"\bottomrule", r"\end{tabular}", ""]
            return tex

        before_tex = make_de_phase_table("before")
        after_tex = make_de_phase_table("after")
        (output_dir / "de_tuning_before.tex").write_text(
            "\n".join(before_tex) + "\n"
        )
        (output_dir / "de_tuning_after.tex").write_text(
            "\n".join(after_tex) + "\n"
        )
        de_tex = before_tex + [r"\medskip"] + after_tex
        (output_dir / "de_tuning_summary.tex").write_text(
            "\n".join(de_tex) + "\n"
        )
        latex += [
            r"\medskip",
            r"\noindent\textbf{DE tuning results}\par",
            *de_tex,
        ]
        text.extend([
            "",
            "DE tuning per run (constants before -> after; loss before -> after)",
            "dataset\trun\tconstants_before\tconstants_after\t"
            "train_loss_before\ttrain_loss_after\ttrain_fitness_before\t"
            "train_fitness_after\ttest_loss_before\ttest_loss_after\t"
            "test_fitness_before\ttest_fitness_after",
        ])
        for record in de_tunings:
            text.append(
                f"{record.dataset}\t{record.run_id}\t"
                f"{record.constants_before}\t{record.constants_after}\t"
                f"{record.train_loss_before:.8g}\t{record.train_loss_after:.8g}\t"
                f"{1.0 - record.train_loss_before:.8g}\t"
                f"{1.0 - record.train_loss_after:.8g}\t"
                f"{record.test_loss_before:.8g}\t{record.test_loss_after:.8g}\t"
                f"{1.0 - record.test_loss_before:.8g}\t"
                f"{1.0 - record.test_loss_after:.8g}"
            )
        (output_dir / "summary.txt").write_text("\n".join(text) + "\n")

    (output_dir / "summary_table.tex").write_text("\n".join(latex))

    with (output_dir / "training_results.csv").open("w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["task", "dataset", "method", "run", "step", "fitness"])
        for run in sorted(runs, key=lambda r: (r.task, r.dataset, r.method, r.run_id)):
            for step, fitness in run.history:
                writer.writerow([
                    run.task, run.dataset, run.method, run.run_id, step, fitness
                ])

    expressions_dir = output_dir / "best_expressions"
    expressions_dir.mkdir(exist_ok=True)
    expression_index = ["Best expressions", "================="]
    for run in runs:
        if not run.expression:
            continue
        stem = "__".join(map(_safe_name, (run.task, run.dataset, run.method, run.run_id)))
        (expressions_dir / f"{stem}.txt").write_text(run.expression + "\n")
        ok = _draw_expression(
            run.expression,
            expressions_dir / f"{stem}.png",
            f"{run.method} | {run.dataset} | run {run.run_id} | "
            f"fitness {run.score:.5g}",
            run.dataset,
            run.parameters,
            "testing" if run.test_score is not None else "training",
        )
        matching_de = [
            item for item in de_tunings
            if item.dataset == run.dataset
            and item.run_id == run.run_id
            and item.expression == run.expression
        ]
        de_image_status = None
        if matching_de:
            tuning = matching_de[0]
            sample_split = (
                "testing" if run.test_score is not None else "training"
            )
            if run.parameters != tuning.constants_before:
                de_image_status = (
                    "DE before/after output images skipped: DE baseline "
                    f"{tuning.constants_before} does not match FINAL_MODEL "
                    f"parameters {run.parameters}"
                )
            else:
                before_path = expressions_dir / f"{stem}_output_before.png"
                after_path = expressions_dir / f"{stem}_output_after.png"
                before_pipeline = expressions_dir / f"{stem}_pipeline_before.png"
                after_pipeline = expressions_dir / f"{stem}_pipeline_after.png"
                before_ok = _draw_expression(
                    run.expression, before_path, "", run.dataset,
                    tuning.constants_before, sample_split, standalone_only=True,
                )
                after_ok = _draw_expression(
                    run.expression, after_path, "", run.dataset,
                    tuning.constants_after, sample_split, standalone_only=True,
                )
                before_pipeline_ok = _draw_expression(
                    run.expression,
                    before_pipeline,
                    f"{run.method} | {run.dataset} | run {run.run_id} | before DE",
                    run.dataset,
                    tuning.constants_before,
                    sample_split,
                    save_standalone=False,
                )
                after_pipeline_ok = _draw_expression(
                    run.expression,
                    after_pipeline,
                    f"{run.method} | {run.dataset} | run {run.run_id} | after DE",
                    run.dataset,
                    tuning.constants_after,
                    sample_split,
                    save_standalone=False,
                )
                de_image_status = (
                    "DE output images: "
                    f"{before_path.name} ({'ok' if before_ok else 'unavailable'}), "
                    f"{after_path.name} ({'ok' if after_ok else 'unavailable'}); "
                    f"pipelines: {before_pipeline.name} "
                    f"({'ok' if before_pipeline_ok else 'unavailable'}), "
                    f"{after_pipeline.name} "
                    f"({'ok' if after_pipeline_ok else 'unavailable'}); "
                    f"parameters {tuning.constants_before} -> "
                    f"{tuning.constants_after}"
                )
        expression_index.append(
            f"{run.method}/{run.dataset}/run={run.run_id}: "
            + (
                "graph and standalone output image generated"
                if ok and (expressions_dir / f"{stem}_output.png").is_file()
                else "graph generated; output image unavailable"
                if ok else "expression saved; unsupported syntax"
            )
        )
        if de_image_status:
            expression_index.append(de_image_status)
    no_expr = [r for r in runs if not r.expression]
    if no_expr:
        expression_index.append(
            f"{len(no_expr)} runs had no expression in their CSV data; "
            "no expression image was generated for those runs."
        )
    (expressions_dir / "README.txt").write_text("\n".join(expression_index) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results_dir", type=Path, help="directory to scan")
    parser.add_argument("--out", type=Path, help="output directory (default: results_dir)")
    parser.add_argument("--method", default="pyeggSR",
                        help="method label for legacy run_*.csv files")
    parser.add_argument("--dataset", help="include only this dataset")
    parser.add_argument("--task", help="include only this task")
    parser.add_argument("--minimize", action="store_true",
                        help="lower fitness is better (default: higher is better)")
    args = parser.parse_args()

    root = args.results_dir.expanduser().resolve()
    if not root.is_dir():
        parser.error(f"not a directory: {root}")
    runs = load_runs(root, args.method, maximize=not args.minimize)
    de_tunings = load_de_tunings(root)
    if args.dataset:
        runs = [r for r in runs if r.dataset == args.dataset]
        de_tunings = [r for r in de_tunings if r.dataset == args.dataset]
    if args.task:
        runs = [r for r in runs if r.task == args.task]
    if not runs:
        parser.error(f"no usable result runs found under {root}")

    output_dir = (args.out or root).expanduser().resolve()
    write_reports(runs, output_dir, de_tunings)
    _save_plots(runs, output_dir, not args.minimize, de_tunings)
    print(f"Analyzed {len(runs)} runs; reports written to {output_dir}")


if __name__ == "__main__":
    main()
