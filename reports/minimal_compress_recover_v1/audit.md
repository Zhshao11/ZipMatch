# Minimal compress-recover audit

Actual starting base: `codex/m1-training-contract` / `ebd1a47`; requested references v2=`3a95024`, M1 contract=`c4dca1c`. The current base is downstream of both; no uncommitted changes were present. New branch: `codex/minimal-compress-recover-v1`.

The old `LocalCorrelation` accepts fine features, source/target image-coordinate centers, and two valid masks. It does not accept member IDs and does not need a global coarse correlation matrix. Existing `IdentityLocalizer` additionally requires singleton identity CSR; it is retained unchanged. The new member adapter resolves member IDs through each representation's original feature reference, computes member-local descriptor mutual NN, and then calls the same `LocalCorrelation` head with member coordinates. It never substitutes a representative anchor for a recovered member point.

Reused unchanged: frozen backbone/descriptor extraction, v2 representation/association math, coordinate metadata, `LocalCorrelation` weights and windows, finite/score filters, affine estimator, probe evaluation. New: fixed 2x2 bucket builder, bounded member recovery, common member localizer adapter, A0/A1/B/C smoke runner and tests.
