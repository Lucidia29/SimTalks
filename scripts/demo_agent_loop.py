"""Acceptance demo: the full agent-native loop, end to end.

    schema -> validate -> run -> query -> render(side) -> verdict data

An LLM agent drives the same six MCP tools; this script exercises them
in-process and prints a machine-readable transcript, so the loop can be
shown live (or replayed) on acceptance day.

    python scripts/demo_agent_loop.py [scene.json] [--device cuda]
"""

import argparse
import json
import sys

from simtalks import mcp_server as srv


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("scene", nargs="?",
                    default="examples/scenes/02_pour_heap.json")
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    print("== 1. schema discovery ==")
    js = srv.get_scene_schema()
    print(f"Scene schema: {len(json.dumps(js))} bytes, "
          f"{len(js.get('$defs', {}))} component models")

    scene = open(args.scene, encoding="utf-8").read()
    if args.device:
        d = json.loads(scene)
        d["solver"]["device"] = args.device
        scene = json.dumps(d)

    print("== 2. validate ==")
    v = srv.validate_scene(scene)
    print(json.dumps(v))
    if not v["valid"]:
        sys.exit(2)

    print("== 3. run ==")
    rep = srv.run_scene(scene)
    if "error" in rep:
        print(rep["error"])
        sys.exit(2)
    print(json.dumps({k: rep[k] for k in
                      ("n_particles", "n_active", "steps", "dt", "duration",
                       "final")}, default=str))
    for w in rep.get("warnings", []):
        print("WARNING:", w)

    print("== 4. query ==")
    print(json.dumps(srv.query_state("summary"), default=str))

    print("== 5. render (side view) ==")
    snap = srv.render_snapshot("agent_loop_demo.png", view="side")
    print(json.dumps(snap))

    print("== 6. verdict inputs ==")
    q = srv.query_state("summary")
    checks = {
        "finite": rep["final"]["finite"],
        "settled(mean_speed<0.2)": q["mean_speed"] < 0.2,
        "in_domain": srv.query_state("bounds"),
        "png_for_visual_check": snap.get("png"),
    }
    print(json.dumps(checks, default=str))
    print("(visual verdict belongs to the agent reading the PNG)")


if __name__ == "__main__":
    main()
