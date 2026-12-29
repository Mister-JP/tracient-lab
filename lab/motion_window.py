"""Bounded diagnostics and frozen evidence for the two motion tasks."""

import numpy as np
from . import engine, health, inspectors, metrics, records


class Window(records.Window):
    """Validate every trial independently and again under the top-level seal."""

    def required(self):
        if self.state["phase"] == "motion":
            need = {"fit.json", "tune.json"}
            for stage in ("S2", "S6"):
                need.update(f"{role}-{stage}.npz" for role in ("fit", "tune"))
            for job in self.state["queue"]:
                name = job["id"] + "/manifest.json"
                child = records.verify(self.folder / job["id"], self.writes[name])
                if child["status"] != "complete" or job["status"] != "complete":
                    raise ValueError("incomplete comparison")
                need.add(name)
            return need
        (row,) = self.state["trials"]
        last = row["config"]["epochs"]
        files = ["initial.pt", "membership.npy", "val.npz"]
        files += [f"epoch-{e}.pt" for e in range(1, last + 1)]
        files += [f"probe-{e}.json" for e in {0, 1, row["best"], last}]
        return {row["id"] + "/" + name for name in files}

    def archive(self, name, **arrays):
        path = self.folder / name
        with path.open("xb") as f:
            np.savez(f, allow_pickle=False, **arrays)
        return self.track(path)

    def save(self, name, obj):
        path = self.folder / name
        records.save(path, records.encode(obj) + "\n")
        return self.track(path)


def subset(split, rows):
    return {key: values[rows] for key, values in split.items()}


def panel(split):
    return subset(split, health.sample(split, limit=256))


def probe(win, row, net, train, val, epoch, reference):
    cfg = row["config"]
    data, grams = inspectors.snapshot(net, train, val, net.task, cfg, reference)
    dev = engine._usable(val, 256)
    features = {}
    output = engine._forward(net, val["x"][dev], cfg, features)
    plain = engine._forward(net, val["x"][dev], cfg)
    if not np.array_equal(output.numpy(), plain.numpy()):
        raise ValueError("instrumentation changed predictions")
    for name, blocks in features.items():
        a = np.concatenate(blocks).astype(float)
        data["layers"][name].update(
            constant_channels=np.flatnonzero(a.var(0) <= 1e-12).tolist(),
            zero_channels=np.flatnonzero((a == 0).all(0)).tolist(),
            q01_q50_q99=np.quantile(a, [0.01, 0.5, 0.99]).tolist(),
        )
    win.save(f"checkpoints/probe-{epoch}.json", data)
    return data, grams


def curve(net, panel, config, tol):
    pred = engine.predict(net, panel, config)
    hits = metrics.hits(panel, pred, tol)

    def stat(mask):
        n = int(mask.sum())
        h = int(hits[mask].sum())
        return dict(known=n, hits=h, score=h / n if n else None)

    return dict(
        overall=stat(panel["known"]),
        sites={
            str(site): stat(panel["site"] == site) for site in np.unique(panel["site"])
        },
    )


def report(row, val, pred, tol):
    """Full validation scores and traceable unpooled checks. No assignment here."""
    row["score"] = metrics.score(val, pred, tol)
    hard = val["hard"]
    masks = dict(
        hard=hard,
        ordinary=(val["status"] == 4) & ~hard,
        absent=val["status"] == 1,
        broken=val["broken"],
    )
    slices = {
        k: metrics.score(subset(val, mask), pred[mask], tol) if mask.any() else None
        for k, mask in masks.items()
    }
    hit = metrics.hits(val, pred, tol)
    audit = {}
    for name, mask in dict(
        hit=hit, miss=~hit, hard=hard, absent=masks["absent"]
    ).items():
        audit[name] = [
            dict(
                case=str(val["case"][i]),
                frame_us=str(val["frame_us"][i]),
                history=val["history"][i].tolist(),
                point=val["point"][i].tolist(),
                target=val["y"][i].tolist(),
                prediction=pred[i].tolist(),
            )
            for i in np.flatnonzero(mask)[:3]
        ]
    row["motion"] = dict(slices=slices, audit=audit)


def diagnostics(win, row, train, val, panels, tol, reference, anchors, check):
    best = row["best"]
    cfg = row["config"]
    files = win.folder / "checkpoints"
    trace = []
    for e in sorted({0, 1, best, cfg["epochs"]}):
        check()
        if not e:
            data = records.read(files / "probe-0.json")
        else:
            path = files / f"epoch-{e}.pt"
            if records.digest(path) != row["epochs"][e - 1]["sha256"]:
                raise ValueError("checkpoint changed")
            net = engine.restore(train, row["task"], cfg, path)
            data, grams = probe(win, row, net, *panels, e, reference)
        name = data["neighbour_layer"]
        layer = data["layers"][name]
        trace.append(
            dict(
                epoch=e,
                layer=name,
                rank=layer["effective_rank"],
                concept=layer["concept"]["accuracy"],
                nuisance=layer["nuisance"]["accuracy"],
                loss_delta=data["masking"]["target_minus_sham"],
                examples=data["interventions"][:8],
            )
        )
        if e == best:
            chosen = net
            anchor = anchors.setdefault(cfg["width"], grams[name])
            if cfg["seed"] != 7 and anchor is not None and grams[name] is not None:
                row["cka_to_first_seed"] = float((anchor * grams[name]).sum())
            row["probe"] = dict(
                masking=data["masking"],
                cases=data["val_cases"],
                layers=data["layers"],
                trace=trace,
            )
    pred = engine.predict(chosen, val, cfg)
    report(row, val, pred, tol)
    win.archive("checkpoints/val.npz", case=val["case"], pred=pred, y=val["y"])
    row["runtime"] = inspectors.runtime(chosen, val, cfg)
