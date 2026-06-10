"""AutoDL container-instance power control (token-authenticated).

Token is read from %USERPROFILE%/.autodl_token (or $AUTODL_TOKEN), never
committed. Commands:
    python scripts/autodl_power.py list
    python scripts/autodl_power.py status <instance_uuid>
    python scripts/autodl_power.py on  <instance_uuid>
    python scripts/autodl_power.py off <instance_uuid>

Power state strings used by AutoDL: "running" / "shutdown" / "starting up" / ...
"""

import json
import os
import sys
import urllib.request

BASE = "https://api.autodl.com"


def _token():
    t = os.environ.get("AUTODL_TOKEN")
    if t:
        return t.strip()
    p = os.path.join(os.path.expanduser("~"), ".autodl_token")
    with open(p, encoding="ascii") as f:
        return f.read().strip()


def _post(path, body):
    req = urllib.request.Request(
        BASE + path, data=json.dumps(body).encode(),
        headers={"Authorization": _token(),
                 "Content-Type": "application/json",
                 "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)",
                 "Accept": "application/json"},
        method="POST")
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.loads(r.read().decode())


def list_instances():
    return _post("/api/v1/dev/instance/pro/list",
                 {"page_index": 1, "page_size": 100})


def power_on(uuid):
    return _post("/api/v1/dev/instance/pro/power_on",
                 {"instance_uuid": uuid, "payload": "gpu"})


def power_off(uuid):
    return _post("/api/v1/dev/instance/pro/power_off",
                 {"instance_uuid": uuid})


def release(uuid):
    return _post("/api/v1/dev/instance/pro/release",
                 {"instance_uuid": uuid})


def create(gpu_spec="4090D", image="base-image-l2t43iu6uk", cuda_from=121,
           name="demcore-auto", data_centers=None):
    body = {"req_gpu_amount": 1, "expand_system_disk_by_gb": 0,
            "gpu_spec_uuid": gpu_spec, "image_uuid": image,
            "cuda_v_from": cuda_from, "instance_name": name,
            "start_command": "sleep infinity"}
    if data_centers:
        body["data_center_list"] = data_centers
    return _post("/api/v1/dev/instance/pro/create", body)


def _rows(resp):
    data = resp.get("data") or {}
    return data.get("list", []) if isinstance(data, dict) else []


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "list"
    if cmd == "list":
        r = list_instances()
        print(json.dumps(r, ensure_ascii=False, indent=2)[:4000])
    elif cmd == "status":
        for it in _rows(list_instances()):
            if it.get("uuid") == sys.argv[2]:
                print(it.get("status"))
                break
        else:
            print("not found")
    elif cmd == "on":
        print(json.dumps(power_on(sys.argv[2]), ensure_ascii=False))
    elif cmd == "off":
        print(json.dumps(power_off(sys.argv[2]), ensure_ascii=False))
    else:
        print(__doc__)
