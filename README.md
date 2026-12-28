# Path C-Lite v2.2 winter blind test

This CPU-only runner compares TP-0.7 (`tp07_round1` and `tp07_ext_t2m`) with all six frozen
TP-0.8 lag0 suites across the Tibetan Plateau. The three temperature suites are
`tp08_t2m_core_00z_24_72`, `tp08_t2m_ext_12_168` and `tp08_t2m_app_6_18_g1`.
The other suites are `tp08_tmax_official`, `tp08_tmin_official` and `tp08_wind10m`.
Scoring keeps calibrated baselines, official products and Class-4 references separate.

## Reproducibility

The `main` branch contains the runner, pinned dependencies, workflow and causal history seed.
`bundle/registry/model_registry.json` identifies the models. The artifact lock in
`bundle/registry/artifact_lock.json` pins both stored and raw SHA-256 digests.
The runner reads locked `.txt.gz` boosters in memory. Run
`PYTHONPATH=src python -B -m path_clite_v2.cli audit-registry` to check the bundle.

The `blind-test-ledger` branch holds immutable snapshots, observations, forecasts and rolling
verification reports. Its append-only v1/v2 cryptographic ledger (`ledger_chain.jsonl`)
links each entry to its predecessor by SHA-256. Upgrades preserve the v1 prefix and verify
the entire chain against a trusted historical entry before deploying main.

## Arrival-time cutoffs

Fast seals run at 05:45 and 17:45 UTC. Full seals run at 10:00 and 22:00 UTC.
Prospective scoring requires verified publication and receipt by the cutoff and a later
forecast valid time. The winter target is 56 nonempty, verified prospective days from
2026-12-25 through 2027-02-19 or later. Retrospective audits do not count toward this target.
