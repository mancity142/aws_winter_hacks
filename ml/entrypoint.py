"""Container entrypoint for the Member B nightly image.

The container starts as root so it can fix ownership of the SageMaker mounts
(``/opt/ml/model`` and ``/opt/ml/output`` are root-owned at run time), then drops
to the unprivileged ``nightly`` user before it starts the nightly job.

SageMaker overrides the entrypoint with ``python -m jobs.train``. In that case
the entrypoint does not run and the process keeps root, which lets the training
job write its model files to ``/opt/ml/model``.
"""

from __future__ import annotations

import os
import sys

NIGHTLY_UID = 10001
NIGHTLY_GID = 10001
WRITABLE_MOUNTS = ("/opt/ml/model", "/opt/ml/output")


def _prepare_mounts() -> None:
    for path in WRITABLE_MOUNTS:
        if not os.path.exists(path):
            continue
        for root, dirs, files in os.walk(path):
            for name in [root, *(os.path.join(root, d) for d in dirs)]:
                try:
                    os.chown(name, NIGHTLY_UID, NIGHTLY_GID)
                except OSError:
                    pass
            for name in files:
                try:
                    os.chown(os.path.join(root, name), NIGHTLY_UID, NIGHTLY_GID)
                except OSError:
                    pass


def _is_root() -> bool:
    geteuid = getattr(os, "geteuid", None)
    return bool(geteuid is not None and geteuid() == 0)


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if not args:
        print("entrypoint: no command given", file=sys.stderr)
        return 2
    if _is_root():
        _prepare_mounts()
        os.setgroups([])
        os.setgid(NIGHTLY_GID)
        os.setuid(NIGHTLY_UID)
    os.execvp(args[0], args)
    return 0  # pragma: no cover


if __name__ == "__main__":
    raise SystemExit(main())
