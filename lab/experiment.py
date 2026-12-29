"""Serial, fixed comparisons with a separate, one-shot development examination."""

from time import monotonic
import numpy as np

from . import data, device, engine, health, inspectors, metrics, plan, records as r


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
    started = monotonic()
    row["health"] = data.health(train, task)
    row["support"] = health.support(train, win.state["plan"]["criteria"], "train")
    row["step"] = {}
    row["status"] = "running"
    np.save(folder / "membership.npy", train["case"], allow_pickle=False)
    win.track(folder / "membership.npy")
    win.emit("fitting", trial=row["id"])

    def record(log):
        log["sha256"] = win.track(folder / f"epoch-{log['epoch']}.pt")
        row["epochs"].append(log)
        model = _restore(win.folder, row, train, task, log["epoch"])
        for label, split in (("fit", train), ("validation", val)):
            log[label] = metrics.curve(split, engine.predict(model, split, config), tol)
        log.update(
            seconds=monotonic() - started,
            exposures=log["train_cases"] * log["epoch"],
            tokens=log["train_cases"] * log["epoch"] * train["x"].shape[1],
        )
        win.emit("epoch", trial=row["id"], **log)

    reference = {}

    def initialized(model):
        snapshot, grams = inspectors.snapshot(model, train, val, task, config, {})
        reference.update(grams)
        r.save(folder / "probe-0.json", r.encode(snapshot))
        win.track(folder / "probe-0.json")
        row["initial_sha256"] = win.track(folder / "initial.pt")
        win.emit("initialized", trial=row["id"], sha256=row["initial_sha256"])

    selected = engine.fit(
        train,
        val,
        task,
        config,
        folder,
        record,
        before=initialized,
        progress=row["step"],
    )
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
        win.track(folder / f"probe-{e}.json")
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
    win.track(folder / "val.npz")
    row["score"] = metrics.score(val, pred, tol)
    row["probe"]["trace"] = []
    for e in sorted({0, 1, selected, config["epochs"]}):
        item = r.read(folder / f"probe-{e}.json")
        layer = item["layers"][item["neighbour_layer"]]
        row["probe"]["trace"].append(
            dict(
                epoch=e,
                layer=item["neighbour_layer"],
                rank=layer["effective_rank"],
                concept=layer["concept"]["accuracy"],
                nuisance=layer["nuisance"]["accuracy"],
                loss_delta=item["masking"]["target_minus_sham"],
                examples=item["interventions"][:8],
            )
        )
    row["examples"] = metrics.audit(val, pred, tol)
    row["runtime"] = inspectors.runtime(chosen, val, config)
    if control is not None:
        row["paired"] = metrics.paired(val, pred, control, tol)
    row["elapsed_s"] = monotonic() - started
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


def _transfer(win, inputs, train, val):
    state = win.state
    p = state["plan"]
    spec, c = p["recipe"], p["criteria"]
    task = plan.task(spec)
    split = _load(inputs / "transfer.npz", p, "transfer")
    data.disjoint(train, val, split)
    state["health"]["transfer"] = data.health(split, task)
    state["support"]["transfer"] = health.support(split, c, "transfer")
    results, files = [], []
    cache = {}

    def predict(row):
        if row["id"] not in cache:
            model = _restore(win.folder, row, train, task, row["best"])
            name = row["id"] + "/transfer.npz"
            cache[row["id"]] = _predict(win.folder / name, model, split, row["config"])
            win.track(win.folder / name)
            files.append(name)
        return cache[row["id"]]

    full = [m for m in state["trials"] if m["fraction"] == 1]
    for row in full:
        if row["id"] not in state["selected"]:
            continue
        control = next(
            x
            for x in full
            if not x["config"]["width"] and x["config"]["seed"] == row["config"]["seed"]
        )
        report = health.transfer(
            split, predict(row), predict(control), spec["tolerance_m"], row["score"], c
        )
        results.append(dict(trial=row["id"], control=control["id"], **report))
    state["transfer"] = dict(
        files=files,
        results=results,
        mean_score=float(np.mean([x["pooled"]["score"] for x in results])),
    )
    state["checks"] = health.combine(
        [v["status"] for v in state["support"].values()]
        + [x["status"] for x in results]
    )
    win.emit("transfer checked", checks=state["checks"])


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
    state["support"] = {
        k: health.support(v, package["criteria"], k)
        for k, v in (("train", train), ("val", val))
    }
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
        s = data.subset(train, row["fraction"], row["config"]["draw"])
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
            sample = data.subset(train, row["fraction"], cfg["draw"])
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
    _transfer(win, inputs, train, val)
    plan.check(package)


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
        if state["checks"] != "PASS":
            raise ValueError("development evidence did not pass")
        r.check_hash(release.get("readiness"))
        r.check_hash(release.get("evidence_review"))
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
        data.disjoint(
            train, val, _load(inputs / "transfer.npz", package, "transfer"), test
        )
        spec = package["recipe"]
        task = plan.task(spec)
        s["health"]["test"] = data.health(test, task)
        s["support"] = {"test": health.support(test, package["criteria"], "test")}
        s["checks"] = s["support"]["test"]["status"]
        win.emit("checking test coverage")
        if not package["synthetic"] and s["checks"] != "PASS":
            raise ValueError("insufficient test evidence")
        for row in state["trials"]:
            if row["id"] in state["selected"]:
                model = _restore(source, row, train, task, row["best"])
                pred = _predict(
                    win.folder / (row["id"] + ".npz"), model, test, row["config"]
                )
                win.track(win.folder / (row["id"] + ".npz"))
                score = metrics.score(test, pred, spec["tolerance_m"])
                s["trials"].append(
                    dict(
                        id=row["id"],
                        config=row["config"],
                        best=row["best"],
                        score=score,
                        absolute=health.absolute(
                            test, pred, spec["tolerance_m"], score, package["criteria"]
                        ),
                    )
                )
        if [row["id"] for row in s["trials"]] != state["selected"]:
            raise ValueError("incomplete selection")
        s["mean_score"] = float(np.mean([row["score"]["score"] for row in s["trials"]]))
        s["checks"] = health.combine(
            [s["checks"]] + [arm["absolute"]["status"] for arm in s["trials"]]
        )
        win.emit("scored fixed selection")
