"""Serial, fixed comparisons with a separate, one-shot development examination."""

import numpy as np

from . import data, device, engine, inspectors, metrics, plan, records as r


def _load(path, package, role):
    split = data.load(path, package["inputs"][role], plan.task(package["recipe"]))
    plan.bounds(split)
    return split


def _splits(folder, package):
    train, val = (_load(folder / (k + ".npz"), package, k) for k in ("train", "val"))
    data.disjoint(train, val)
    return train, val


def _restore(folder, row, split, task, epoch):
    file = folder / row["id"] / f"epoch-{epoch}.pt"
    if file.is_symlink() or r.digest(file) != row["epochs"][epoch - 1]["sha256"]:
        raise ValueError("checkpoint changed")
    return engine.restore(split, task, row["config"], file)


def _predict(path, model, split, config):
    # Keep identifiers and the complete denominator alongside the predictions.
    pred = engine.predict(model, split, config)
    pred[~split["available"]] = 0
    fields = (
        "case",
        "group",
        "site",
        "issue",
        "time",
        "arrival",
        "available",
        "known",
        "night",
        "y",
    )
    with path.open("xb") as f:
        np.savez(f, pred=pred, **{k: split[k] for k in fields})
    with np.load(path, allow_pickle=False) as saved:
        if not all(np.array_equal(saved[k], split[k]) for k in fields):
            raise ValueError("roster changed")
        return saved["pred"]


def _trial(win, row, train, val, control, anchors):
    folder = win.folder / row["id"]
    folder.mkdir()
    config = row["config"]
    spec = win.state["plan"]["recipe"]
    task, tol = plan.task(spec), spec["tolerance_m"]
    row["health"] = data.health(train, task)
    row["status"] = "running"
    np.save(folder / "membership.npy", train["case"], allow_pickle=False)
    win.emit("fitting", trial=row["id"])

    def record(log):
        log["sha256"] = r.digest(folder / f"epoch-{log['epoch']}.pt")
        row["epochs"].append(log)
        win.emit("epoch", trial=row["id"], **log)

    reference = {}

    def initialized(model):
        snapshot, grams = inspectors.snapshot(model, train, val, task, config, {})
        reference.update(grams)
        r.save(folder / "probe-0.json", r.encode(snapshot))
        row["initial_sha256"] = r.digest(folder / "initial.pt")
        win.emit("initialized", trial=row["id"], sha256=row["initial_sha256"])

    selected = engine.fit(train, val, task, config, folder, record, before=initialized)
    if len(row["epochs"]) != config["epochs"]:
        raise RuntimeError("incomplete training trace")
    row["best"] = selected
    row["loss"] = row["epochs"][selected - 1]["val_loss"]
    win.emit("diagnostics", trial=row["id"], best=selected)
    for e in sorted({1, selected, config["epochs"]}):
        model = _restore(win.folder, row, train, task, e)
        if e == selected:
            chosen = model
        snapshot, grams = inspectors.snapshot(
            model, train, val, task, config, reference
        )
        if e == selected:
            # One last-layer Gram matrix per width, freed at the next fraction.
            final = grams[snapshot["neighbour_layer"]]
            first = anchors.setdefault(config["width"], final)
            if (
                config["seed"] != spec["seeds"][0]
                and first is not None
                and final is not None
            ):
                row["cka_to_first_seed"] = float((first * final).sum())
        r.save(folder / f"probe-{e}.json", r.encode(snapshot))
        if e == selected:
            row["probe"] = dict(
                masking=snapshot["masking"],
                cases=snapshot["val_cases"],
                layers={
                    name: {k: v for k, v in stats.items() if k != "singular_values"}
                    for name, stats in snapshot["layers"].items()
                },
            )
    pred = _predict(folder / "val.npz", chosen, val, config)
    row["score"] = metrics.score(val, pred, tol)
    row["examples"] = metrics.audit(val, pred, tol)
    row["runtime"] = inspectors.runtime(chosen, val, config)
    if control is not None:
        row["paired"] = metrics.paired(val, pred, control, tol)
    row["status"] = "complete"
    win.emit("scored", trial=row["id"])
    return pred


def compare(rows):
    """Aggregate trials by scale. Lower mean validation loss wins on full data."""
    summary = []
    for f, w in sorted({(arm["fraction"], arm["config"]["width"]) for arm in rows}):
        members = [
            arm for arm in rows if arm["fraction"] == f and arm["config"]["width"] == w
        ]
        scores = [m["score"]["score"] for m in members]
        loss = [m["loss"] for m in members]
        summary.append(
            dict(
                fraction=f,
                width=w,
                mean_loss=float(np.mean(loss)),
                mean_score=float(np.mean(scores)),
                min_score=min(scores),
                max_score=max(scores),
                trials=[m["id"] for m in members],
            )
        )
    winner = min(
        (s for s in summary if s["fraction"] == 1),
        key=lambda s: (s["mean_loss"], s["width"]),
    )
    return summary, winner["trials"]


def train(win, package, inputs, approval):
    state = win.state
    if approval is None:
        if package["synthetic"] is not True:
            raise ValueError("missing approval")
    else:
        plan.approve(package, approval)
    plan.check(package)
    spec = package["recipe"]
    task = plan.task(spec)
    state.update(plan=package, approval=approval, plan_sha256=r.sha(package))
    win.emit("checking training and validation")
    train, val = _splits(inputs, package)
    state["health"] = dict(train=data.health(train, task), val=data.health(val, task))
    groups = state["health"]["train"]["groups"]
    configs = list(plan.matrix(spec, groups))
    state["trials"] = [
        dict(id=f"run-{i:03d}", fraction=f, config=config, epochs=[], status="queued")
        for i, (f, config) in enumerate(configs, 1)
    ]
    state["skipped_fractions"] = [
        f for f in spec["fractions"] if f not in {p for p, _ in configs}
    ]
    win.emit("checking budget")
    exposure = 0
    for row in state["trials"]:
        s = data.subset(train, row["fraction"], row["config"]["seed"])
        exposure += int((s["available"] & s["known"]).sum()) * spec["epochs"]
    state["train_examples"] = exposure
    if exposure > spec["max_train_examples"]:
        raise ValueError("training exposure budget exceeded")
    state["devices"] = []
    win.emit("checking accelerator support")
    backend = device.choose(spec["device"], train, task, configs, state["devices"])
    state["device"] = backend
    for row in state["trials"]:
        row["config"]["device"] = backend
    control = None
    anchors = {}
    for row in state["trials"]:
        cfg = row["config"]
        baseline = cfg["model"] == "linear"
        try:
            sample = data.subset(train, row["fraction"], cfg["seed"])
            if baseline and cfg["seed"] == spec["seeds"][0]:
                anchors.clear()
            pred = _trial(win, row, sample, val, None if baseline else control, anchors)
            if baseline:
                control = pred
        except BaseException:
            row["status"] = "failed"
            raise
    state["summary"], state["selected"] = compare(state["trials"])
    plan.check(package)
    win.emit("selection frozen", selected=state["selected"])


def examine(root, inputs, test_path, lock, release=None):
    """Consume the local test slot before opening the test split, even on failure."""
    source = root / "fit"
    state = r.verify(source, lock)
    if state["status"] != "complete" or state["phase"] != "fit":
        raise ValueError("incomplete fit")
    package = state["plan"]
    plan.check(package)
    if release is None:
        if package["synthetic"] is not True:
            raise ValueError("missing release")
    else:
        plan.approve(package, state["approval"])
        if (
            release.get("fit") != lock
            or release.get("test") != package["inputs"]["test"]
            or release.get("release") is not True
            or not isinstance(release.get("custodian"), str)
            or not release["custodian"].strip()
        ):
            raise ValueError("invalid test release")
    with r.Window(root / "exam", "exam") as win:
        s = win.state
        s.update(
            plan=package,
            fit_sha256=lock,
            release=release,
            selected=state["selected"],
            device=state["device"],
        )
        win.emit("checking test inputs")
        train, val = _splits(inputs, package)
        test = _load(test_path, package, "test")
        data.disjoint(train, val, test)
        spec = package["recipe"]
        task = plan.task(spec)
        s["health"]["test"] = data.health(test, task)
        win.emit("checking test coverage")
        for row in state["trials"]:
            if row["id"] in state["selected"]:
                model = _restore(source, row, train, task, row["best"])
                pred = _predict(
                    win.folder / (row["id"] + ".npz"), model, test, row["config"]
                )
                score = metrics.score(test, pred, spec["tolerance_m"])
                s["trials"].append(
                    dict(
                        id=row["id"],
                        config=row["config"],
                        best=row["best"],
                        score=score,
                    )
                )
        if [row["id"] for row in s["trials"]] != state["selected"]:
            raise ValueError("incomplete selection")
        s["mean_score"] = float(np.mean([row["score"]["score"] for row in s["trials"]]))
        win.emit("scored fixed selection")
