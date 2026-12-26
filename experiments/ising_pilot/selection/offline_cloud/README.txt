Offline checks of 2026-12-05 (cloud x86, no annealer jobs).
route_pool_recombination.csv   written by route_pool.py: set partitioning over annealer and savings routes
route_pool_marginal.csv        earlier notebook run: annealer routes vs the same number of extra savings solutions
coupled_selection_probe.csv    earlier notebook run: HiGHS on selection with a shared-street penalty, lam 0.1 and 0.5, 10 s
coupled_selection_heuristic.csv  same problem at lam 0.5 with run_selection.py's pool: HiGHS 10 s, LNS 10 s, LNS 5 s
The two notebook runs drew their savings routes with a slightly different generator, so their pools
and objective values differ a little from those of the scripts.
