# Conditional temporal prediction

Added after metadata and before reading new effect estimates. This analysis addresses activity predictable from local history after measured references. It cannot distinguish recurrent feedback from latent common input. Use the same early and late blocks as the main analysis. Keep raw spikes for this diagnostic to avoid phase-regression leakage across bins. Use 400 ms bins. Predict each population half from the other in both directions. Targets use bins 6 through 49 (zero-based) within a 20 s block. Use prior bins at lags 2, 3 and 5 (0.8, 1.2 and 2.0 s centre-to-centre). All predictors and the target are averaged per unit. Include measured references at the target bin as well as the same lags, so the model is conditional, not prospective.

Fit ordinary least squares with intercept on early blocks. Hold the denominator at the late squared error about the training mean. Report the following increments in held-out explained variance, averaged across directions, partitions where applicable, sessions within date, dates within mouse and finally mice.

1. Own population history over the training mean.
2. Measured references over own history (hilar theta envelope and CA3 for source DG, envelope alone for test DG, CA1 and cortex for external CA3).
3. History of the disjoint group after both controls. Compare with shifting the other group's history by half the block count within each half and refitting. Also isolate unique cortical information after CA1 and both population histories in external CA3 and unique CA3 information after theta amplitude and both histories in source DG.

Interpret negative increments as worse prediction, do not truncate them. Only results from the actual target area speak to DG. Recent shared inputs, response lags, common state drift and omitted regions can all contribute to the conditional increment. Treat as exploratory and separate from forecasting critical distance.
