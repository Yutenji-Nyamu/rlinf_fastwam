"""Reuse TOPPRA's installed-backend list throughout one pinned evaluation process."""
import hashlib
import inspect
import json
from pathlib import Path


def identity():
    import toppra.solverwrapper as solvers
    return hashlib.sha256(inspect.getsource(solvers.available_solvers).encode()).hexdigest()


def enable():
    import toppra.solverwrapper as solvers
    probe = solvers.available_solvers
    installed = probe(output_msg=False)

    def available_solvers(output_msg=True):
        if output_msg:
            print(installed)
        return installed

    solvers.available_solvers = available_solvers
    return installed


def enable_if_verified(receipt):
    if receipt.is_file():
        report = json.loads(receipt.read_bytes())
        if report["equivalent"] and report["probe_sha256"] == identity():
            enable()
