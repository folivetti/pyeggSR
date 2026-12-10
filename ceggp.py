"""
Test suite for the evaluate function.
This demonstrates how to use the evaluate function to evaluate expression trees.
"""

import numpy as np
import pandas as pd
from expr import *
from egraph import *
from db import eqSat
from evaluate import *
from readimage import _read_inputs, _read_mask
import readimage
from rules_image import APPROX_RULES, EXACT_RULES
import cv2 
import random
import argparse
import json
import time
from dataclasses import dataclass, fields, is_dataclass
from copy import copy 
import cProfile 
import io 
import sys
import pstats
from pstats import SortKey

DIM = 6  # number of input channels
cache_fitness = []
cache_params = []
cache_equivalent_fitness = []
canonical_expr_cache = {}
compiled_expr_cache = {}
RULE_MODE = "none"
ACTIVE_RULES = []
FUNCTION_SET = "old"
DATASET_NAME = None
SATURATION_SECONDS = 0.0
SATURATION_CALLS = 0
count = 0 
DEBUG = False 
P_INTRON = 0.25 # 0.25

def get_enode(egraph, eid):
    return next(iter(egraph.map_class[egraph.find(eid)].enodes))

def egraph_to_expr(egraph, root, memo=None):
    """Reify one unsaturated CGP root, preserving shared e-classes."""
    if memo is None:
        memo = {}
    root = egraph.find(root)
    if root in memo:
        return memo[root]
    enode = get_enode(egraph, root)
    new_children = [egraph_to_expr(egraph, child, memo) for child in children(enode)]
    expr = replaceChildren(enode, new_children)
    memo[root] = expr
    return expr

def count_expr_params(expr):
    return number_of_consts(expr) + sum(
        count_expr_params(child) for child in children(expr)
    )

def canonicalize_root(egraph, root):
    """Saturate an output phenotype without rewriting the CGP genotype.

    egraph_to_expr reifies the current root and eqSat builds a separate
    root-local e-graph. The original CGP nodes/edges stay intact for mutation;
    the extracted expression is the phenotype view used for fitness.
    """
    global SATURATION_SECONDS, SATURATION_CALLS
    root = egraph.find(root)
    cache_key = (id(egraph), root)
    if cache_key in canonical_expr_cache:
        return canonical_expr_cache[cache_key]

    expr = egraph_to_expr(egraph, root)
    if not ACTIVE_RULES:
        canonical_expr_cache[cache_key] = expr
        return expr

    started = time.perf_counter()
    result = eqSat({}, expr, ACTIVE_RULES, costFun)
    SATURATION_SECONDS += time.perf_counter() - started
    SATURATION_CALLS += 1
    canonical_expr_cache[cache_key] = result
    return result

def compiled_expr(expr):
    key = showTree(expr)
    if key not in compiled_expr_cache:
        eval_graph = EGraph()
        compiled_expr_cache[key] = (
            eval_graph,
            expr_to_egraph(expr, eval_graph),
        )
    return compiled_expr_cache[key]

def fitness(eg, eclass, params, image, target, useCache=False, expr=None):
    if expr is None:
        try:
            result, _ = evaluate_egraph(eclass, eg, params, image, useCache)
        finally:
            clean_cache(eg)
    else:
        eval_graph, root = compiled_expr(expr)
        try:
            result, _ = evaluate_egraph(root, eval_graph, params, image, useCache)
        finally:
            # Keep the compiled graph, but release its image-sized results.
            clean_cache(eval_graph)
    iou = compute_iou(target, result)
    return iou

def create_operator(op, children):
    field_values = {}
    for f, c in zip(fields(op), children):
        field_values[f.name] = c 
    return op(**field_values)

def default_train_scale(dataset):
    """Return the documented training scale for known dataset collections."""
    name = dataset.lower()
    if name == "melanoma":
        return 0.25
    if name == "dent" or name.startswith("dent_"):
        return 0.20
    return None

def get_search_functions():
    """Return terminals and operators for the selected function grammar."""
    terminals, operators = get_terminals_and_operators(Expr)
    if FUNCTION_SET == "old":
        new_operators = {
            MedianBlur, GaussianBlur, Denoizing, CLAHE, AdaptiveThreshold,
            LocalBinaryPattern, ContourContrast, ContourDissimilarity,
            ContourHomogeneity, ContourASM, ContourEnergy,
            ContourCorrelation, BilateralFilter,
        }
        operators = [
            operator for operator in operators
            if operator not in new_operators
        ]
    return terminals, operators

def get_fst_rnd_egraph(size, n_outputs, egraph=None):
    terminals, operators = get_search_functions()
    if egraph is None:
        egraph = EGraph()
    # insert all variables up to d
    eids = {}
    eids[0] = []
    for i in range(DIM):
        eid = egraph.add(Var(i))
        eids[0].append(eid)
    # choose an operator from Expr
    for h in range(1, size + 1):
        cs = np.random.choice([c for k, v in eids.items() for c in v], 2)
        op = create_operator(np.random.choice(operators), cs)
        eid = egraph.add(op)
        eids[h] = [eid]
    outs = [np.random.choice(size) + 1 for _ in range(n_outputs)]
    return egraph, eids, outs 

def get_active_nodes(egraph, eids, outs):
    active = set()
    inactive = set()
    for out in outs:
        active.add(out)
        if out in inactive:
            inactive.remove(out)
        for i in range(out+1, len(eids)):
            if i not in active:
                inactive.add(i)
        cs = children(get_enode(egraph, eids[out][0]))
        for i in range(out-1, 0, -1):
            eclass = eids[i][0]
            if eclass in cs:
                active.add(i)
                if i in inactive:
                    inactive.remove(i)
                enode = get_enode(egraph, eclass)
                cs += children(enode)
            else:
                if i not in active:
                    inactive.add(i)
    return list(active), list(inactive)

def check_novelty(egraph, old_eids, column, outs, new_enode, active):
    if new_enode not in egraph.hashcon:
        return True 
    old_eid = old_eids[column][0]
    new_eid = egraph.hashcon[new_enode]

    def output_is_new(output_column, output_root):
        indexes = [
            ix for ix, output in enumerate(outs) if output == output_column
        ]
        return any(
            output_root not in cache_fitness[ix] for ix in indexes
        )

    if column in outs and output_is_new(column, new_eid):
        return True

    replacements = {}
    replacements[old_eid] = new_eid 

    for d in range(column + 1, max(old_eids.keys()) + 1):
        if d not in active:
            continue
        
        enode = get_enode(egraph, old_eids[d][0])
        cs = children(enode)
        # replace any occurrence of eid with new_eid
        for i in range(len(cs)):
            if cs[i] in replacements:
                cs[i] = replacements[cs[i]]
        n = replaceChildren(enode, cs)
        if n not in egraph.hashcon:
            return True 
        old_eid = old_eids[d][0]
        new_eid = egraph.hashcon[n]
        if old_eid != new_eid:
            replacements[old_eid] = new_eid
        if d in outs:
            if output_is_new(d, new_eid):
                return True
    return False

def apply_change(egraph, old_eids, column, new_enode):
    eids = {k: v.copy() for k, v in old_eids.items()}
    eid = old_eids[column][0]
    new_eid = egraph.add(new_enode)
    eids[column] = [new_eid]

    replacements = {}
    replacements[eid] = new_eid 

    for d in range(column + 1, max(eids.keys()) + 1):
        enode = get_enode(egraph, eids[d][0])
        cs = children(enode)
        # replace any occurrence of eid with new_eid
        for i in range(len(cs)):
            if cs[i] in replacements:
                cs[i] = replacements[cs[i]]
        n = replaceChildren(enode, cs)
        updated_eid = egraph.add(n)
        if eids[d][0] != updated_eid:
            replacements[eids[d][0]] = updated_eid
        eids[d] = [updated_eid]
    return egraph, eids

def mutation(egraph, eids, outs, atNode=True):
    terminals, operators = get_search_functions()
    active, inactive = get_active_nodes(egraph, eids, outs)
    if random.random() < P_INTRON and inactive:
        column = np.random.choice(inactive)
        isActive = False
    else:
        column = np.random.choice(active)
        isActive = True
    eid = np.random.choice(eids[column])
    enode = get_enode(egraph, eid)
    cs = children(enode)
    csnew = [c for k, v in list(eids.items())[:column] for c in v]
    if atNode:
        cs += [np.random.choice(csnew)]  # add a new children in case the original node has only one and the replacement has two
    # choose a random operator
    candidates = []
    if atNode:
        candidates = [create_operator(op, cs) for op in operators]
    else:
        for c in csnew:
            for ix in range(len(cs)):
                cs_replace = copy(cs)
                cs_replace[ix] = c
                candidates.append(replaceChildren(enode, cs_replace))


    final_candidates = []

    for new_enode in candidates:
        if isActive: 
            if check_novelty(egraph, eids, column, outs, new_enode, active):
                final_candidates.append(new_enode)
        else:
            if new_enode not in egraph.hashcon:
                final_candidates.append(new_enode)
    if len(final_candidates) == 0:
        return egraph, eids, column, outs

    choice = np.random.choice(final_candidates)
    egraph, new_eids = apply_change(egraph, eids, column, choice)

    return egraph, new_eids, column, outs
    

def mutate_node(egraph, eids, outs):
    return mutation(egraph, eids, outs, atNode=True)

def mutate_edge(egraph, eids, outs):
    return mutation(egraph, eids, outs, atNode=False)
    
def mutate_out(egraph, eids, outs):
    # Preserve the original single-output RNG path; the historical code
    # selected an output column directly without first sampling its index.
    ix = 0 if len(outs) == 1 else np.random.choice(len(outs))
    outs[ix] = np.random.choice(len(eids)-1)+1
    root = eids[outs[ix]][0]
    if root in cache_fitness[ix] and DEBUG:
        print("out in cache")
    return egraph, eids, outs

def get_n_params(egraph, root):
    enode = next(iter(egraph.map_class[egraph.find(root)].enodes))
    c = number_of_consts(enode)
    for child in children(enode):
        c += get_n_params(egraph, child)
    return c

def calc_score(egraph, roots, imgs, masks, recalc=False):
    global count, cache_fitness, cache_params, cache_equivalent_fitness

    if not roots:
        raise ValueError("Cannot calculate fitness without output roots.")

    scores = []
    noeval = 0
    for ix, root in enumerate(roots):
        root = egraph.find(root)
        if root in cache_fitness[ix] and not recalc:
            scores += cache_fitness[ix][root]
            noeval += 1
            continue

        expr = canonicalize_root(egraph, root) if RULE_MODE != "none" else None
        expr_key = showTree(expr) if expr is not None else None
        if expr_key is not None and expr_key in cache_equivalent_fitness[ix]:
            local_scores, params = cache_equivalent_fitness[ix][expr_key]
            cache_fitness[ix][root] = local_scores
            cache_params[ix][root] = params
            scores += local_scores
            noeval += 1
            continue

        n_params = (
            count_expr_params(expr)
            if expr is not None
            else get_n_params(egraph, root)
        )
        local_scores = []

        params = np.random.randint(0, 255, size=(n_params,)).tolist()
        for img, mask in zip(imgs, masks[ix]):
            local_scores.append(
                fitness(egraph, root, params, img, mask, False, expr=expr)
            )
        cache_fitness[ix][root] = local_scores
        cache_params[ix][root] = params
        if expr_key is not None:
            cache_equivalent_fitness[ix][expr_key] = (local_scores, params)
        scores += local_scores
        if expr_key is not None:
            compiled_expr_cache.pop(expr_key, None)
    count += len(roots) - noeval
    return float(np.mean(scores))

def calc_test_score(egraph, imgs, masks):
    # root is the key of the greatest value in cache_fitness 
    if not cache_fitness:
        raise ValueError("Cannot score test data without output fitness.")
    ix = 0
    scores = []
    for c, p in zip(cache_fitness, cache_params):
        if not c:
            raise ValueError(
                "Cannot score test data: an output has no training fitness."
            )
        score = 0.0
        root = max(c, key=lambda k: sum(c.get(k)))
        params = p[root]
        expr = canonicalize_root(egraph, root) if RULE_MODE != "none" else None
        for i in range(len(imgs)):
            scores.append(
                fitness(
                    egraph,
                    root,
                    params,
                    imgs[i],
                    masks[ix][i],
                    False,
                    expr=expr,
                )
            )
        if expr is not None:
            compiled_expr_cache.pop(showTree(expr), None)
        ix += 1
    return float(np.mean(scores))

def step(egraph, eids, outs, imgs, masks, best_score, it, p_node = 0.25, p_edge = 0.5, p_accept = 0.0):
    global count
    orig_eids = {k: v.copy() for k, v in eids.items()}
    orig_outs = outs.copy()
    r = random.random()
    recalc = False 
    if r < p_node:
        if DEBUG:
            print("mut node")
        egraph, eids, d, outs = mutate_node(egraph, eids, outs)
    elif r < p_node + p_edge:
        if DEBUG:
            print("mut edge")
        egraph, eids, d, outs = mutate_edge(egraph, eids, outs)
    else:
        if DEBUG:
            print("mut out")
        egraph, eids, outs = mutate_out(egraph, eids, outs)
        recalc = True

    roots = [eids[out][0] for out in outs] # [v[0] for k,v in eids.items() if len(v)>0 and k <= d]
    score = calc_score(egraph, roots, imgs, masks, recalc)
    if score >= best_score and outs != orig_outs:
        print(f"{count},{score}")
        for root in roots:
            print(">>", root, showEGraph(egraph, root))
        best_score = score
    if score < best_score and np.random.random() >= p_accept:
        return egraph, orig_eids, best_score, orig_outs
    return egraph, eids, best_score, outs

def load_datasets(dirname):
    manifest = f"datasets/{dirname}/dataset.csv"
    df = pd.read_csv(manifest, sep=";")
    labels = [c for c in df.columns if c.lower().startswith("label")]
    if not labels:
        raise ValueError(f"Dataset '{dirname}' has no label columns.")

    training = df[df["set"] == "training"]
    testing = df[df["set"] == "testing"]
    if training.empty or testing.empty:
        raise ValueError(f"Dataset '{dirname}' needs training and testing rows.")

    training_data = [
        _read_inputs(f"datasets/{dirname}/{path}")
        for path in training["input"].to_list()
    ]
    imgs = [channels for channels, _ in training_data]
    training_sizes = [size for _, size in training_data]
    masks = [
        [
            _read_mask(f"datasets/{dirname}/{path}", training_sizes[i])
            for i, path in enumerate(training[label].to_list())
        ]
        for label in labels
    ]

    testing_data = [
        _read_inputs(f"datasets/{dirname}/{path}", True)
        for path in testing["input"].to_list()
    ]
    test_imgs = [channels for channels, _ in testing_data]
    testing_sizes = [size for _, size in testing_data]
    test_masks = [
        [
            _read_mask(f"datasets/{dirname}/{path}", testing_sizes[i], True)
            for i, path in enumerate(testing[label].to_list())
        ]
        for label in labels
    ]

    return imgs, masks, test_imgs, test_masks, len(labels)

def test_evo(n_nodes, p_node, p_edge, n_evals, max_iter, dataset=None):
    global count, cache_fitness, cache_params, cache_equivalent_fitness
    global canonical_expr_cache, compiled_expr_cache
    global SATURATION_SECONDS, SATURATION_CALLS
    dataset = dataset or DATASET_NAME
    count = 0
    canonical_expr_cache = {}
    compiled_expr_cache = {}
    SATURATION_SECONDS = 0.0
    SATURATION_CALLS = 0
    imgs, masks, test_imgs, test_masks, n_outputs = load_datasets(dataset)

    cache_fitness = [{} for _ in range(n_outputs)]
    cache_params = [{} for _ in range(n_outputs)]
    cache_equivalent_fitness = [{} for _ in range(n_outputs)]

    best_score = 0.0
    egraph, eids, outs = get_fst_rnd_egraph(n_nodes, n_outputs)
    roots = [eids[out][0] for out in outs] # [v[0] for k,v in eids.items() if len(v)>0]
    score = calc_score(egraph, roots, imgs, masks)

    print(f"score: {score}")
    if score >= best_score:
        for root in roots:
            print(">>", root, showEGraph(egraph, root))
        best_score = score

    # for iteration in range(1000):
    iteration = 0 
    #while count < 5000 and iteration < 5550:
    while count < n_evals and iteration < max_iter:
        egraph, eids, best_score, outs = step(egraph, eids, outs, imgs, masks, best_score, iteration, p_node, p_edge)
        iteration += 1
        if iteration % 1000 == 0:
            print(iteration, count)
    final_roots = [
        max(output_cache, key=lambda root: sum(output_cache[root]))
        for output_cache in cache_fitness
    ]
    for ix, root in enumerate(final_roots):
        expr = (
            canonicalize_root(egraph, root)
            if RULE_MODE != "none"
            else egraph_to_expr(egraph, root)
        )
        print("FINAL_MODEL " + json.dumps({
            "output": ix,
            "root": int(root),
            "expr": showTree(expr),
            "params": list(map(int, cache_params[ix][root])),
            "function_set": FUNCTION_SET,
            "train_scale": readimage.TRAIN_SCALE,
        }))
    # Must stay above the two score lines: parse.sh reads the last line as the
    # test score and the second-to-last as the training score.
    if RULE_MODE != "none":
        print(
            f"Equality saturation: {SATURATION_CALLS} roots, "
            f"{SATURATION_SECONDS:.3f}s total ({RULE_MODE})"
        )
    print(f"Final training score: {best_score}")
    test_score = calc_test_score(egraph, test_imgs, test_masks)
    print(f"Final test score: {test_score} with {count} evaluations")
    return best_score

def objective(trial):
    global cache_fitness, cache_params, count 
    count = 0 
    p_node = trial.suggest_categorical('p_node', list(np.arange(0.1, 0.9,0.1)))
    p_out = trial.suggest_categorical('p_edge', list(np.arange(0.1, 0.3, 0.1)))
    p_edge = min(0.1, 1.0 - p_node - p_out)
    n_nodes = trial.suggest_categorical('n_nodes', [20, 30, 50, 100])
    return test_evo(n_nodes, p_node, p_edge, 2000, 4000, DATASET_NAME)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run CGP image segmentation.")
    parser.add_argument("dataset", help="dataset directory under datasets/")
    parser.add_argument("mode", nargs="?", choices=("optuna",))
    parser.add_argument(
        "--rules",
        choices=("none", "exact", "exact+approx"),
        default="none",
        help="rewrite rules to use (default: none, matching the original runs)",
    )
    parser.add_argument(
        "--functions", "--function-set",
        dest="function_set",
        choices=("old", "new", "old_new"),
        default="old",
        help=(
            "old uses the established arithmetic/image operators (default); "
            "new/old_new also enables denoising, CLAHE, adaptive threshold, "
            "LBP/GLCM, and bilateral filtering"
        ),
    )
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--nodes", type=int, default=20)
    parser.add_argument("--p-node", type=float, default=0.5)
    parser.add_argument("--p-edge", type=float, default=0.3)
    parser.add_argument("--evals", type=int, default=50000)
    parser.add_argument("--max-iter", type=int, default=200000)
    parser.add_argument(
        "--train-scale", type=float,
        help="override training resize scale (defaults: melanoma 0.25, dent* 0.20)",
    )
    args = parser.parse_args()

    DATASET_NAME = args.dataset
    RULE_MODE = args.rules
    FUNCTION_SET = "old_new" if args.function_set == "new" else args.function_set
    selected_train_scale = (
        args.train_scale
        if args.train_scale is not None
        else default_train_scale(args.dataset)
    )
    if selected_train_scale is not None:
        if not 0 < selected_train_scale <= 1:
            parser.error("--train-scale must be in (0, 1]")
        readimage.TRAIN_SCALE = selected_train_scale
    ACTIVE_RULES = (
        []
        if RULE_MODE == "none"
        else EXACT_RULES
        if RULE_MODE == "exact"
        else EXACT_RULES + APPROX_RULES
    )
    if args.seed is not None:
        random.seed(args.seed)
        np.random.seed(args.seed)
    print(f"Function set: {FUNCTION_SET}")
    print(f"Training image scale: {readimage.TRAIN_SCALE}")

    if args.mode == "optuna":
        try:
            import optuna
        except ImportError as exc:
            raise SystemExit("Optuna mode requires the 'optuna' package.") from exc
        study = optuna.create_study(direction="maximize")
        study.optimize(objective, n_trials=100)
        print(study.best_params)
    else:
        test_evo(
            args.nodes,
            args.p_node,
            args.p_edge,
            args.evals,
            args.max_iter,
            args.dataset,
        )
