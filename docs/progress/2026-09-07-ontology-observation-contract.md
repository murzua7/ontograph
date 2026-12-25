# Ontology observation contract

The observation-contract checker and reassessment guards in `ontograph` have passed independent code review. This change updates measurement interpretation and report consumption. It establishes no forecasting gain, simulation improvement, or economic mechanism.

The checker distinguishes `agrees`, `flipped`, `no_response`, and `unknown`, with unavailable reasons retained in serialization and aggregation. Signed agreement requires an executed, finite observation with explicit applicability, conditions, quantity, units, intervention, measurement window, and a scoped tolerance. A declared null is judged only within that contract. Timing is evaluated separately, and unknown timing cannot confirm a timing prediction. Counts describe graph relation records, including distinct quotations mapped to the same ordered model edge.

Legacy reports retain their original buckets and acquire `legacy_unverified` provenance when loaded. They cannot trigger passage revision. Current reports are reassessed against the current graph, including sign, lag, conditions, measurement metadata, and passages. Invalid evidence, invalid confidence, and malformed responses cannot change the graph. The revision prompt uses verified timing from the reassessment.

The total derivative retains its initial-state intervention and cumulative target window. A later-state direct reading retains its own intervention and step. A lag is the first detectable response within the recorded search horizon, whose elasticity floor is retained. Failure to detect a response within that horizon establishes no claim about eventual response. Co-movement passages remain unsupported as directional mechanisms. The recorded elasticity floor is a caller-supplied scoped response tolerance (not statistical significance; any numeric level is untested by this contract note).

Local verification at the time of the `fix/ontology-observation-contract` branch recorded 545 passing ontology tests, with one failure when the optional `streamlit_agraph` package was absent (resolved in `v0.2.0-frozen` by guarding that test with `pytest.importorskip("streamlit_agraph")` and moving dashboard packages to optional extras). Independent review reproduced the defects before repair, rechecked the fixes, and reported no remaining correctness blocker.

Impact analysis traced ontology consumers through the command-line loader and passage recheck. This packet changes no model defaults, acceptance thresholds, or compute policy, and establishes no architectural mechanism or economic claim.

Historical provenance: developed on branch `fix/ontology-observation-contract` from ontology base commit `94c8daf3ba8a2c93f42d8382cc875a1e64d29a96` and merged into `master` for `v0.2.0-frozen`.
