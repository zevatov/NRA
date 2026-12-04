"""Optional and required harvest adapters.

Import names are fixed by ADR Phase 2 §3. A missing optional module is a skip.
A present library that cannot return the fixture bytes is a failure.
"""

from __future__ import annotations

from bench.harvest.adapters.ffcv_adapter import FfcvAdapter
from bench.harvest.adapters.lance_adapter import LanceAdapter
from bench.harvest.adapters.litdata_adapter import LitdataAdapter
from bench.harvest.adapters.mds_adapter import MdsAdapter
from bench.harvest.adapters.nra_adapter import NraAdapter
from bench.harvest.adapters.webdataset_adapter import WebdatasetAdapter
from bench.harvest.adapters.wids_adapter import WidsAdapter

ADAPTERS = (
    NraAdapter(),
    WebdatasetAdapter(),
    WidsAdapter(),
    MdsAdapter(),
    LitdataAdapter(),
    FfcvAdapter(),
    LanceAdapter(),
)

__all__ = [
    "ADAPTERS",
    "FfcvAdapter",
    "LanceAdapter",
    "LitdataAdapter",
    "MdsAdapter",
    "NraAdapter",
    "WebdatasetAdapter",
    "WidsAdapter",
]
