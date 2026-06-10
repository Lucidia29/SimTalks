"""One-shot: install local public key on the cloud instance (password auth once)."""
import pathlib
import sys

import paramiko

host, port, user, password = sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4]
pub = pathlib.Path.home().joinpath(".ssh", "id_ed25519.pub").read_text().strip()

c = paramiko.SSHClient()
c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
c.connect(host, port=port, username=user, password=password, timeout=30)
cmd = (
    "mkdir -p ~/.ssh && chmod 700 ~/.ssh && "
    f"grep -qF '{pub}' ~/.ssh/authorized_keys 2>/dev/null || echo '{pub}' >> ~/.ssh/authorized_keys; "
    "chmod 600 ~/.ssh/authorized_keys && echo KEY_INSTALLED && nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader"
)
stdin, stdout, stderr = c.exec_command(cmd)
print(stdout.read().decode().strip())
err = stderr.read().decode().strip()
if err:
    print("STDERR:", err)
c.close()
