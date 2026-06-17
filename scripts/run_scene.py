"""Run a Scene JSON file from the command line — the 'run a case' entry point.

Traditional-CAE-style usage:

    python scripts/run_scene.py examples/scenes/01_settle_box.json

Reads the declarative Scene JSON, runs the forward simulation, prints a
human-readable summary of the run report, and tells you where the output
(vtp frames + report.json) landed.  Add --view to open the result in the
interactive viewer when it finishes (needs pyvista).

This is the thin CLI over simtalks.forward.run_json — the same code path the
MCP run_scene tool uses, minus the agent plumbing.
"""
import argparse
import json
import os
import sys

from simtalks.forward import run_json


def _fmt_report(rep: dict) -> str:
    f = rep.get("final", {})
    lines = [
        f"  scene        : {rep.get('scene')}",
        f"  particles    : {rep.get('n_particles')} ({rep.get('n_active')} active at end)",
        f"  steps x dt   : {rep.get('steps')} x {rep.get('dt'):.3e} s  "
        f"= {rep.get('duration'):.4g} s",
        f"  final KE     : {f.get('ke'):.4e} J   (max speed {f.get('max_speed'):.4g} m/s)",
        f"  finite       : {f.get('finite')}",
    ]
    if rep.get("bonds_intact") is not None:
        lines.append(f"  bonds intact : {rep.get('bonds_intact')}")
    if rep.get("removed"):
        lines.append(f"  removed      : {rep.get('removed')}")
    if rep.get("output_dir"):
        lines.append(f"  output dir   : {rep.get('output_dir')}  "
                     f"({len(rep.get('frames', []))} frames)")
    for w in rep.get("warnings", []):
        lines.append(f"  ⚠ {w}")
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Run a Scene JSON case file.")
    ap.add_argument("scene", help="path to a Scene JSON file")
    ap.add_argument("--view", action="store_true",
                    help="open the result in the interactive viewer when done")
    ap.add_argument("--json", action="store_true",
                    help="dump the full machine-readable report as JSON")
    args = ap.parse_args(argv)

    if not os.path.isfile(args.scene):
        ap.error(f"scene file not found: {args.scene}")

    with open(args.scene, encoding="utf-8") as fh:
        scene_json = fh.read()

    print(f"running {args.scene} ...", flush=True)

    def _progress(step, total, e):
        pct = 100.0 * step / total
        print(f"\r  {pct:5.1f}%  t={e['time']:.4g}s  KE={e['ke']:.3e} J",
              end="", flush=True)

    report = run_json(scene_json, progress=_progress)
    print()  # newline after the progress line

    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print("done.\n" + _fmt_report(report))

    if args.view:
        out = report.get("output_dir")
        if not out:
            print("  (nothing to view: scene wrote no frames)", file=sys.stderr)
        else:
            from simtalks.io.viz import view
            view(out)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
