"""Randomized semantic checks for rules_image against evaluate.py."""

from __future__ import annotations

import random
from functools import lru_cache
from dataclasses import fields

import numpy as np
import cv2
import pandas as pd
import pytest

from db import DataBase, Pattern, ematch, runEqSat
from db import eqSat
from egraph import EGraph, expr_to_egraph
from evaluate import evaluate_egraph
from expr import *
from find_equivalences import eval_tree as search_eval_tree
import ceggp as cegg
from readimage import _read_inputs
from rules_image import BINARY_ONLY_RULES, EXACT_RULES


@lru_cache(maxsize=None)
def _compiled(expr):
    graph = EGraph()
    return graph, expr_to_egraph(expr, graph)


def _evaluate(expr, params, image, other):
    graph, root = _compiled(expr)
    output, _ = evaluate_egraph(
        root,
        graph,
        list(params),
        {0: image, 1: other},
        False,
    )
    return np.asarray(output)


def _variables(pattern):
    if isinstance(pattern, str):
        return {pattern}
    return set().union(*(_variables(c) for c in children(pattern))) if children(pattern) else set()


def _instantiate(pattern, substitutions):
    if isinstance(pattern, str):
        return substitutions[pattern]
    cs = children(pattern)
    if not cs:
        return pattern
    return replaceChildren(
        pattern, [_instantiate(child, substitutions) for child in cs]
    )


def _random_expr(rng, depth):
    if depth <= 0 or rng.random() < 0.3:
        return Var(rng.randrange(2))
    _, operators = get_terminals_and_operators(Expr)
    op = rng.choice(operators)
    return op(*[_random_expr(rng, depth - 1) for _ in fields(op)])


def _image_cases(seed):
    rng = np.random.default_rng(seed)
    cases = []
    for size in (7, 16, 31):
        cases.extend(
            [
                (
                    f"gray-random-{size}",
                    rng.integers(0, 256, (size, size), dtype=np.uint8),
                    rng.integers(0, 256, (size, size), dtype=np.uint8),
                ),
                (
                    f"binary-random-{size}",
                    rng.integers(0, 2, (size, size), dtype=np.uint8) * 255,
                    rng.integers(0, 2, (size, size), dtype=np.uint8) * 255,
                ),
            ]
        )
    cases.extend(
        [
            ("gray-zero", np.zeros((7, 7), np.uint8), np.ones((7, 7), np.uint8)),
            ("gray-255", np.full((16, 16), 255, np.uint8), np.zeros((16, 16), np.uint8)),
            (
                "gradient",
                np.tile(np.arange(16, dtype=np.uint8) * 17, (16, 1)),
                np.tile(np.arange(16, dtype=np.uint8)[::-1] * 17, (16, 1)),
            ),
            (
                "checkerboard",
                (np.indices((16, 16)).sum(0) % 2 * 255).astype(np.uint8),
                (np.indices((16, 16)).sum(0) % 2 * 255).astype(np.uint8),
            ),
        ]
    )
    for dataset in (
        "dent",
        "dent_Conjonctif",
        "dent_Dent",
        "dent_Desmodonte",
        "dent_Epithelium",
        "dent_os",
        "melanoma",
    ):
        manifest = f"datasets/{dataset}/dataset.csv"
        frame = pd.read_csv(manifest, sep=";")
        training = frame.loc[frame["set"] == "training", "input"].dropna()
        if training.empty:
            continue
        channels, _shape = _read_inputs(f"datasets/{dataset}/{training.iloc[0]}")
        image = channels[0]
        h, w = image.shape
        scale = min(1.0, 32 / max(h, w))
        if scale < 1:
            image = cv2.resize(
                image,
                (max(1, int(round(w * scale))), max(1, int(round(h * scale)))),
            )
        other = rng.integers(0, 256, image.shape, dtype=np.uint8)
        cases.append((f"real:{dataset}", image, other))
    return cases


def _parameter_vector(rng):
    # Legal CGP domain, including values outside the Stage-1 grid.
    anchors = [0, 1, 2, 17, 64, 127, 128, 191, 192, 253, 254]
    return [rng.choice(anchors) for _ in range(32)]


def _assert_same(name, lhs, rhs, params, case):
    case_name, image, other = case
    try:
        left = _evaluate(lhs, params, image, other)
        right = _evaluate(rhs, params, image, other)
    except Exception as exc:
        pytest.fail(
            f"rule={name}; params={params}; image={case_name}; "
            f"input={image.tolist()}; other={other.tolist()}; "
            f"evaluation_error={type(exc).__name__}: {exc}\n"
            f"lhs={showTree(lhs)}\nrhs={showTree(rhs)}"
        )
    if left.shape == right.shape and np.array_equal(left, right):
        return
    if left.shape != right.shape:
        detail = f"shape mismatch: {left.shape} != {right.shape}"
    else:
        diff = np.abs(left.astype(np.int16) - right.astype(np.int16))
        y, x = np.unravel_index(int(np.argmax(diff)), diff.shape)
        detail = (
            f"max_abs_diff={int(diff.max())} at ({y},{x}), "
            f"lhs={left[y, x]!r}, rhs={right[y, x]!r}"
        )
    pytest.fail(
        f"rule={name}; params={params}; image={case_name}; {detail}\n"
        f"input={image.tolist()}\nother={other.tolist()}\n"
        f"lhs={showTree(lhs)}\nrhs={showTree(rhs)}"
    )


def test_every_exact_rule_on_random_subtrees_and_images():
    rng = random.Random(20261203)
    cases = _image_cases(20261203)
    for rule_index, rule in enumerate(EXACT_RULES):
        variables = sorted(_variables(rule.source))
        for sample in range(4):
            substitutions = {
                name: _random_expr(rng, depth=2) for name in variables
            }
            lhs = _instantiate(rule.source, substitutions)
            rhs = _instantiate(rule.target, substitutions)
            params = _parameter_vector(rng)
            # Use edge cases and random cases, covering binary and grayscale.
            chosen = (
                sample,
                sample + 3,
                sample + 6,
                6 + sample % 4,
                len(cases) - 1 - (sample % 7),
            )
            for case_index in chosen:
                _assert_same(
                    f"exact[{rule_index}]",
                    lhs,
                    rhs,
                    params,
                    cases[case_index],
                )


def test_binary_only_rules_are_not_enabled_for_grayscale_project():
    # Project inputs are grayscale uint8 and no intermediate-domain guard
    # exists, so the category intentionally remains empty.
    assert BINARY_ONLY_RULES == []


def test_pattern_matcher_preserves_repeated_variables():
    same_graph = EGraph()
    same_root = expr_to_egraph(Min(Var(0), Var(0)), same_graph)
    pattern = Min("x", "x")
    same_matches = ematch(DataBase(same_graph), pattern)
    assert same_matches
    assert any(match_root.cid == same_root for _, match_root in same_matches)

    different_graph = EGraph()
    expr_to_egraph(Min(Var(0), Var(1)), different_graph)
    assert ematch(DataBase(different_graph), pattern) == []


def test_search_interpreter_matches_evaluate_egraph_parameter_flow():
    rng = np.random.default_rng(5501)
    cases = _image_cases(5501)
    sample = cases[0]
    params = [0, 5, 23, 41, 64, 127, 128, 191, 192, 253, 254] * 4
    expressions = [
        Add(ContourArea(Var(0)), GaussianBlur(Var(1))),
        Threshold(ContourArea(BitwiseNot(Var(0)))),
        Dilate(ContourArea(Open(Var(0)))),
        BitwiseAnd(ContourArea(Var(0)), RemoveSmallObjects(Var(1))),
    ]
    for expr in expressions:
        expected, expected_params = search_eval_tree(
            expr, {0: sample[1], 1: sample[2]}, params
        )
        graph = EGraph()
        root = expr_to_egraph(expr, graph)
        actual, actual_params = evaluate_egraph(
            root, graph, params, {0: sample[1], 1: sample[2]}
        )
        assert np.array_equal(expected, actual)
        assert expected_params == actual_params


def test_saturation_merges_each_exact_rule_without_changing_outputs():
    """Run each rewrite through the matcher and evaluate every root enode."""
    rng = random.Random(8191)
    cases = _image_cases(8191)
    for rule_index, rule in enumerate(EXACT_RULES):
        substitutions = {
            name: _random_expr(rng, 1) for name in sorted(_variables(rule.source))
        }
        source = _instantiate(rule.source, substitutions)
        target = _instantiate(rule.target, substitutions)
        graph = EGraph()
        root = expr_to_egraph(source, graph)
        target_id = expr_to_egraph(target, graph)
        runEqSat(graph, {}, [rule])
        root = graph.find(root)
        target_id = graph.find(target_id)
        assert root == target_id, f"rule {rule_index} did not merge its classes"

        case = cases[rule_index % len(cases)]
        params = _parameter_vector(rng)
        _assert_same(f"saturation-source[{rule_index}]", source, target, params, case)

        costs = {}
        changed = True
        while changed:
            changed = False
            for class_id, eclass in graph.map_class.items():
                for enode in eclass.enodes:
                    total = costFun(enode)
                    best_children = []
                    for child in children(enode):
                        child = graph.find(child)
                        if child not in costs:
                            break
                        child_cost, child_expr = costs[child]
                        total += child_cost
                        best_children.append(child_expr)
                    else:
                        candidate = replaceChildren(enode, best_children)
                        if class_id not in costs or total < costs[class_id][0]:
                            costs[class_id] = (total, candidate)
                            changed = True

        representatives = []
        for enode in graph.map_class[root].enodes:
            best_children = [costs[graph.find(c)][1] for c in children(enode)]
            representatives.append(replaceChildren(enode, best_children))
        outputs = [
            _evaluate(expr, params, case[1], case[2]) for expr in representatives
        ]
        assert outputs, f"rule {rule_index} left an empty root class"
        for representative in representatives[1:]:
            _assert_same(
                f"saturation-eclass[{rule_index}]",
                representatives[0],
                representative,
                params,
                case,
            )


def test_full_saturation_preserves_random_program_outputs():
    rng = random.Random(12031)
    cases = _image_cases(12031)
    expressions = [
        Add(BitwiseNot(BitwiseNot(Var(0))), Square(BinaryInRange(Var(0)))),
        Min(
            BitwiseNot(Max(BitwiseNot(Var(0)), BitwiseNot(Var(1)))),
            Max(Var(0), Var(1)),
        ),
        MorphBlackHat(BitwiseNot(Open(Var(0)))),
        Threshold(Threshold(BinaryInRange(Var(0)))),
    ]
    for expr in expressions:
        params = _parameter_vector(rng)
        case = cases[rng.randrange(len(cases))]
        extracted = eqSat({}, expr, EXACT_RULES, costFun)
        _assert_same("full-saturation", expr, extracted, params, case)


def test_ceggp_caches_by_saturated_representative(monkeypatch):
    """Equivalent CGP roots share one fitness evaluation under exact mode."""
    monkeypatch.setattr(cegg, "RULE_MODE", "exact")
    monkeypatch.setattr(cegg, "ACTIVE_RULES", EXACT_RULES)
    monkeypatch.setattr(cegg, "cache_fitness", [{}])
    monkeypatch.setattr(cegg, "cache_params", [{}])
    monkeypatch.setattr(cegg, "cache_equivalent_fitness", [{}])
    monkeypatch.setattr(cegg, "compiled_expr_cache", {})
    monkeypatch.setattr(cegg, "count", 0)
    monkeypatch.setattr(cegg, "SATURATION_SECONDS", 0.0)
    monkeypatch.setattr(cegg, "SATURATION_CALLS", 0)
    fitness_calls = []
    original_fitness = cegg.fitness

    def count_fitness_calls(*args, **kwargs):
        fitness_calls.append(1)
        return original_fitness(*args, **kwargs)

    monkeypatch.setattr(cegg, "fitness", count_fitness_calls)

    graph = EGraph()
    variable = graph.add(Var(0))
    inner_not = graph.add(BitwiseNot(variable))
    double_not = graph.add(BitwiseNot(inner_not))
    genome_nodes_before = set(graph.hashcon)
    genome_classes_before = {
        class_id: set(eclass.enodes)
        for class_id, eclass in graph.map_class.items()
    }
    images = [[np.full((7, 7), 255, np.uint8) for _ in range(cegg.DIM)]]
    masks = [[np.zeros((7, 7), np.uint8)]]

    first = cegg.calc_score(graph, [double_not], images, masks)
    assert cegg.count == 1
    second = cegg.calc_score(graph, [variable], images, masks)
    assert first == second
    assert cegg.count == 1
    assert len(fitness_calls) == 1
    assert variable in cegg.cache_fitness[0]
    assert cegg.SATURATION_CALLS == 2
    assert not cegg.compiled_expr_cache
    assert set(graph.hashcon) == genome_nodes_before
    assert {
        class_id: set(eclass.enodes)
        for class_id, eclass in graph.map_class.items()
    } == genome_classes_before

    cegg.calc_score(graph, [variable], images, masks, recalc=True)
    # Keep the existing behavior: recalc bypasses the root cache but still
    # allows the equivalence cache to reuse its score and parameters.
    assert len(fitness_calls) == 1
    assert cegg.count == 1


def test_fitness_clears_temporary_egraph_arrays(monkeypatch):
    """Evaluating a compiled phenotype must not retain image arrays."""
    monkeypatch.setattr(cegg, "compiled_expr_cache", {})
    graph = EGraph()
    image = np.full((7, 7), 255, np.uint8)
    cegg.fitness(
        graph,
        0,
        [],
        [image for _ in range(cegg.DIM)],
        np.zeros((7, 7), np.uint8),
        expr=BitwiseNot(Var(0)),
    )
    assert len(cegg.compiled_expr_cache) == 1
    eval_graph, _ = next(iter(cegg.compiled_expr_cache.values()))
    assert all(eclass.cache is None for eclass in eval_graph.map_class.values())


def test_mutation_falls_back_to_active_nodes_when_no_introns(monkeypatch):
    """The intron branch must not choose from an empty list."""
    graph = EGraph()
    variable = graph.add(Var(0))
    node = graph.add(BitwiseNot(variable))
    monkeypatch.setattr(cegg, "get_active_nodes", lambda *args: ([1], []))
    monkeypatch.setattr(cegg.random, "random", lambda: 0.0)
    monkeypatch.setattr(cegg, "cache_fitness", [{}])
    result_graph, result_eids, column, outs = cegg.mutation(
        graph, {0: [variable], 1: [node]}, [1]
    )
    assert result_graph is graph
    assert 1 in result_eids
    assert column == 1
    assert outs == [1]


def test_test_score_reports_outputs_without_training_fitness(monkeypatch):
    monkeypatch.setattr(cegg, "cache_fitness", [{}])
    monkeypatch.setattr(cegg, "cache_params", [{}])
    with pytest.raises(ValueError, match="output has no training fitness"):
        cegg.calc_test_score(EGraph(), [], [])


def test_load_datasets_accepts_lowercase_label_column(monkeypatch):
    frame = pd.DataFrame(
        [
            {"set": "training", "input": "train.png", "label": "train-mask.png"},
            {"set": "testing", "input": "test.png", "label": "test-mask.png"},
        ]
    )
    channels = [np.zeros((4, 4), np.uint8) for _ in range(cegg.DIM)]
    monkeypatch.setattr(cegg.pd, "read_csv", lambda *args, **kwargs: frame)
    monkeypatch.setattr(
        cegg, "_read_inputs", lambda path, isTest=False: (channels, (4, 4))
    )
    monkeypatch.setattr(
        cegg, "_read_mask", lambda path, size, isTest=False: np.zeros(size)
    )

    imgs, masks, test_imgs, test_masks, n_outputs = cegg.load_datasets("fake")

    assert n_outputs == 1
    assert len(imgs) == len(masks[0]) == 1
    assert len(test_imgs) == len(test_masks[0]) == 1


def test_novelty_checks_every_output_using_the_same_column(monkeypatch):
    graph = EGraph()
    variable = graph.add(Var(0))
    node = graph.add(BitwiseNot(variable))
    root = graph.add(BitwiseNot(node))
    eids = {0: [variable], 1: [node], 2: [root]}
    monkeypatch.setattr(cegg, "cache_fitness", [{root: [0.1]}, {}])

    # Both outputs use column 2. It is cached for output 0 but not output 1.
    assert cegg.check_novelty(
        graph,
        eids,
        1,
        [2, 2],
        BitwiseNot(variable),
        [1, 2],
    )

    monkeypatch.setattr(cegg, "cache_fitness", [{root: [0.1]}, {root: [0.2]}])
    assert not cegg.check_novelty(
        graph,
        eids,
        1,
        [2, 2],
        BitwiseNot(variable),
        [1, 2],
    )


def test_novelty_checks_later_outputs_after_a_cached_output(monkeypatch):
    graph = EGraph()
    variable = graph.add(Var(0))
    first = graph.add(BitwiseNot(variable))
    middle = graph.add(BitwiseNot(first))
    last = graph.add(BitwiseNot(middle))
    eids = {0: [variable], 1: [first], 2: [middle], 3: [last]}

    # The first output is already cached, but the changed node also feeds a
    # second output whose root has not been evaluated yet.
    monkeypatch.setattr(cegg, "cache_fitness", [{first: [0.1]}, {}])
    assert cegg.check_novelty(
        graph, eids, 1, [1, 3], BitwiseNot(variable), [1, 2, 3]
    )

    monkeypatch.setattr(
        cegg, "cache_fitness", [{first: [0.1]}, {last: [0.2]}]
    )
    assert not cegg.check_novelty(
        graph, eids, 1, [1, 3], BitwiseNot(variable), [1, 2, 3]
    )


def test_cegg_function_sets_select_old_and_new_grammars(monkeypatch):
    monkeypatch.setattr(cegg, "FUNCTION_SET", "old")
    _, old_operators = cegg.get_search_functions()
    monkeypatch.setattr(cegg, "FUNCTION_SET", "old_new")
    _, all_operators = cegg.get_search_functions()
    new_operators = {
        MedianBlur, GaussianBlur, Denoizing, CLAHE, AdaptiveThreshold,
        LocalBinaryPattern, ContourContrast, ContourDissimilarity,
        ContourHomogeneity, ContourASM, ContourEnergy,
        ContourCorrelation, BilateralFilter,
    }
    assert set(old_operators) == set(all_operators) - new_operators

    monkeypatch.setattr(cegg, "FUNCTION_SET", "new")
    _, new_operators = cegg.get_search_functions()
    assert set(new_operators) == set(all_operators)


def test_new_cv2_and_skimage_operators_preserve_image_shape_and_dtype():
    image = np.zeros((40, 48), dtype=np.uint8)
    cv2.rectangle(image, (3, 4), (20, 28), 170, -1)
    cv2.circle(image, (32, 18), 9, 255, -1)
    cv2.line(image, (0, 35), (47, 35), 90, 2)
    data = {0: image}
    cases = [
        (CLAHE(Var(0)), [32, 5]),
        (AdaptiveThreshold(Var(0)), [12, 4, 128]),
        (LocalBinaryPattern(Var(0)), [8, 24]),
        (ContourContrast(Var(0)), [2, 128]),
        (ContourDissimilarity(Var(0)), [2, 128]),
        (ContourHomogeneity(Var(0)), [2, 128]),
        (ContourASM(Var(0)), [2, 128]),
        (ContourEnergy(Var(0)), [2, 128]),
        (ContourCorrelation(Var(0)), [2, 128]),
        (BilateralFilter(Var(0)), [2, 24, 32]),
    ]

    for expr, params in cases:
        result, _ = search_eval_tree(expr, data, params)
        assert result.shape == image.shape, type(expr).__name__
        assert result.dtype == np.uint8, type(expr).__name__


def test_exact_saturation_can_rewrite_around_new_operator(monkeypatch):
    expr = FillHoles(FillHoles(CLAHE(Var(0))))
    graph = EGraph()
    root = expr_to_egraph(expr, graph)
    monkeypatch.setattr(cegg, "ACTIVE_RULES", EXACT_RULES)

    saturated = cegg.canonicalize_root(graph, root)

    assert showTree(saturated) == "FillHoles(CLAHE(X0))"


def test_training_scale_defaults_follow_dataset_collection():
    assert cegg.default_train_scale("melanoma") == 0.25
    for dataset in (
        "dent", "dent_Conjonctif", "dent_Dent",
        "dent_Desmodonte", "dent_Epithelium", "dent_os",
    ):
        assert cegg.default_train_scale(dataset) == 0.20
    assert cegg.default_train_scale("other_dataset") is None
