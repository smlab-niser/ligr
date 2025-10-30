"""
Graph rewiring methods for heterophily.
"""
from .ligr import LIGR
from .incremental_ligr import IncrementalLIGR
from .baselines import REFine, DHGR, HomophilyMaximization
from .label_informativeness import (
    compute_label_informativeness,
    compute_homophily,
    get_label_distribution
)

__all__ = [
    'LIGR',
    'IncrementalLIGR',
    'REFine',
    'DHGR',
    'HomophilyMaximization',
    'compute_label_informativeness',
    'compute_homophily',
    'get_label_distribution'
]
