"""Run one recipe or a serial, seven-stage matrix. See README for input custody."""

import argparse
import os
from pathlib import Path
import torch

from lab import experiment, fixtures, plan, records as r


def fit(inputs, out, stage=None, device=None):
    """The only review exemption generates all its own inputs inside a fresh directory."""
    out.mkdir(mode=0o700, parents=True)
    with r.Window(out / "fit", "fit") as win:
        if stage:
            spec = r.read(r.ROOT / "plans" / f"{stage}.json")
            if device:
                spec["device"] = device
            inputs = out / "fixtures"
            fixtures.write(stage, inputs)
            package = plan.freeze(
                spec,
                inputs,
                r.digest(inputs / "test.npz"),
                "Generated examples. No field evidence or promotion.",
                synthetic=True,
            )
            approval = None
        else:
            package = r.read(inputs / "plan.json")
            approval = r.read(inputs / "approval.json")
            if approval is None:
                raise ValueError("approval required")
        experiment.train(win, package, inputs, approval)
    if stage:
        experiment.examine(
            out, inputs, inputs / "test.npz", r.digest(out / "fit/manifest.json")
        )


def suite(out, stages, inputs=None, device=None):
    """One stage at a time. A failure leaves all unstarted stages visible."""
    with r.Window(out, "suite") as win:
        win.state.update(
            stages={s: dict(status="queued") for s in stages}, demo=inputs is None
        )
        for s in stages:
            row = win.state["stages"][s]
            row.update(status="running")
            win.emit("running stage", stage=s)
            try:
                if inputs is None:
                    fit(None, out / s, s, device)
                else:
                    if r.read(inputs / s / "plan.json")["recipe"]["stage"] != s:
                        raise ValueError("stage directory mismatch")
                    fit(inputs / s, out / s)
                win.track(out / s / "fit/manifest.json")
                if inputs is None:
                    win.track(out / s / "exam/manifest.json")
                state = r.read(out / s / "fit/run.json")
                summary = next(
                    x for x in state["summary"] if x["trials"] == state["selected"]
                )
                row.update(
                    status="complete",
                    title=state["plan"]["recipe"]["title"],
                    device=state["device"],
                    width=summary["width"],
                    score=summary["mean_score"],
                    count=len(state["trials"]),
                    checks=state["checks"],
                    transfer=state["transfer"]["mean_score"],
                )
                if inputs is None:
                    row["exam"] = r.read(out / s / "exam/run.json")["mean_score"]
                win.emit("finished stage", stage=s)
            except BaseException:
                row["status"] = "failed"
                raise


def main():
    os.umask(0o077)
    torch.set_num_threads(1)
    cli = argparse.ArgumentParser(description=__doc__)
    modes = cli.add_subparsers(dest="mode", required=True)

    def command(name, description, paths):
        parser = modes.add_parser(name, help=description)
        for key in paths.split():
            parser.add_argument("--" + key, type=Path, required=True)
        return parser

    demo = command("demo", "train and check generated examples", "out")
    demo.add_argument("--stage", choices=plan.STAGES)
    demo.add_argument("--device", choices=("cpu", "cuda", "mps", "auto"))
    freeze = command(
        "freeze", "prepare a development study for review", "recipe protocol inputs"
    )
    freeze.add_argument("--test-sha", required=True)
    command("train", "fit a reviewed recipe", "inputs out")
    command("suite", "fit reviewed recipes S1 through S7 serially", "inputs out")
    command("examine", "evaluate a locked selection once", "run inputs test release")
    verify = command("verify", "verify an output folder", "folder")
    verify.add_argument("--sha", required=True)
    a = cli.parse_args()
    if a.mode == "demo":
        suite(a.out, [a.stage] if a.stage else plan.STAGES, device=a.device)
    elif a.mode == "freeze":
        package = plan.freeze(
            r.read(a.recipe),
            a.inputs,
            a.test_sha,
            a.protocol.read_text(encoding="utf8"),
        )
        with (a.inputs / "plan.json").open("x", encoding="utf8") as f:
            print(r.encode(package), file=f)
        print(r.sha(package))
    elif a.mode == "train":
        fit(a.inputs, a.out)
    elif a.mode == "suite":
        suite(a.out, plan.STAGES, a.inputs)
    elif a.mode == "examine":
        release = r.read(a.release)
        experiment.examine(a.run, a.inputs, a.test, release["fit"], release)
    elif a.mode == "verify":
        state = r.verify(a.folder, a.sha)
        print("Integrity verified. Recorded status", state["status"])


if __name__ == "__main__":
    main()
