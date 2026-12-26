# DG spectral reweighting and transport test

Frozen before new counts and distance estimates. The prior exploratory ratio improved mean errors on 3/7 and 4/7 mice (be0bafb), so the discovery validation animals cannot count as pristine replication. No frequency, penalty or test-split selection on new outcomes.

## Sample and gates

Reuse the DANDI 000003 assets and unit masks from dg_decoupling, verifying counts. Exclude blocks overlapping either that study or dg_transfer in each file. Include all previously unsampled multi-shank dates meeting the same two-state criteria, without requiring REM. Require six screened DG units, at least two DG shanks, hilar field, matched 40 evenly spaced author-labelled 20-s blocks per state. Drop short recordings. Keep the same seven source and seven test identities. Require at least five per group. Date averages precede animal averages. Mouse 38 is a separate repeat challenge. Mouse 45, unused for prediction, has only one DG shank. Include all qualifying dates separately for prediction only, retaining duplicate screening. Exclude single-shank data from all cross-shank inference.

## Spectral accounting

Keep the 40-ms bins, phase regression, matched six units and 5/2 s centring of dg_decoupling. Use late halves only for targets. At each Fourier frequency factor matched population power into three terms.

- R is the vector of mean raw firing rates of the same units. Its common scale cancels under normalization.
- D is each unit's autospectrum per spike after discounting the part predictable by the mean on all other shanks. If a unit is silent in one state, carry its per-spike term and predictability from the active state to the silent state so recruitment is assigned to R. Report this case and check persistence in active cells.
- H combines that predictable fraction h with the frequency-specific population gain G of the previous analysis. Estimate h by real regression on other-shank Fourier coefficients, training and testing on opposite interleaved late blocks in both directions. Pool errors in fixed bands (0.05–0.50, 0.55–2, 2.05–12.5 Hz), keep the positive part of held-out explained power. Compare with a block-misaligned reference and report untruncated values. H_i = G/(1−h_i). D is residual structure, including unobserved input and noise. H measures statistical sharing and cannot identify a source of drive. This partition is conditional on the reference, grouping and replacement rule.

Reconstruct power as mean(R_i D_i H_i)/6. Check all observed lag vectors through 15 against the published routine. Evaluate all eight state substitutions of R,D,H, average marginal contributions over six permutations. Keep interaction and cancellation visible. Assess fixed-rate and fixed-sharing counterfactuals, supported by a count-matching control on band ratios. Derive d2 with the pinned MATLAB R2024b Sooter workflow, orders 5, 10, 12, 15, requiring every fit and 16 previous anchors (error below 1e-5). Main outcomes are NREM minus WAKE for d2(5 s) and W = d2(2 s) minus d2(5 s), averaged over 10, 12 and 15.

## Prediction

Use only the first 20 blocks per state. Primary test freezes the previous training animals' ridge line for the change in log raw population power ratio (0.55–2 over 0.05–0.50 Hz). Compare with the same prior training mean on the new test blocks. Never train on mice 38 or 45 or any test mouse. Require lower mouse-weighted MAE for both outcomes, at least two thirds of validation mice improving per outcome, and a positive mean improvement after deleting each test mouse. Report individual orders, animal-level two-sided exact sign flips and each challenge separately. Also report previously unused dates separately. Check a fresh source-only refit, log mean rate, rate plus ratio and equal-rate autospectral tilt as secondary analyses. These cannot change the primary decision. No further tuning.
