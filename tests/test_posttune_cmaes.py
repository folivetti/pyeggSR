import posttune_cmaes


def test_cmaes_posttune_uses_cma_optimizer_and_keeps_best_params(monkeypatch):
    observed = {}

    def fake_loss(_expr, params, _images):
        return sum(params) / 1000.0

    def fake_make_objective(_expr, _base, _dims, _lo, _hi):
        state = {
            "n": 0, "failed": 0, "violations": 0,
            "best": float("inf"), "best_x": None,
        }
        curve = []

        def objective(candidate):
            candidate = [int(value) for value in candidate]
            state["n"] += 1
            loss = sum(candidate) / 1000.0
            if loss < state["best"]:
                state["best"] = loss
                state["best_x"] = candidate
            curve.append([state["n"], state["best"]])
            return loss

        return objective, state, curve

    def fake_cmaes(objective, x0, lo, hi, seed):
        observed.update(x0=x0, lo=lo, hi=hi, seed=seed)
        objective([10, 20])
        objective([8, 12])

    monkeypatch.setattr(posttune_cmaes.sens, "_loss_on", fake_loss)
    monkeypatch.setattr(
        posttune_cmaes.B, "make_objective", fake_make_objective
    )
    monkeypatch.setattr(posttune_cmaes.B, "run_cmaes", fake_cmaes)

    result = posttune_cmaes.tune_one(
        "Threshold(X0)", 0, 1, "dummy", 42, 2,
        train_split=[object()], test_split=[object()],
        initial_params=[100, 100],
    )

    assert observed["seed"] == 42
    assert result["optimizer"] == "cmaes"
    assert result["constants_before"] == [100, 100]
    assert result["constants_after"] == [8, 12]
    assert result["train_loss_after"] == 0.02
    assert result["curve"] == [[1, 0.03], [2, 0.02]]
