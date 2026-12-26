# Diagnostics specified during metadata retrieval

The primary hypotheses in protocol.md stay fixed. The following cross-checks were added before computing new activity or distance effects.

- Show the prior slow cosine after hilar amplitude projection separately from broadband 400-ms correlation. The two measures can diverge. Also test a secondary model combining the early slow cosine and early lagged autocovariance, and another combining the two 400-ms measures with each block centred. Use the identical training-only penalty. These cannot rescue a failed primary comparison.
- In the main new-block sample measure the signs jointly within mouse, and inspect the directions of the decomposition terms under deletion of one animal. Report exact descriptive two-sided p values with no multiplicity claim. Apply the same summary to the additional animal without an inferential test.
- For a secondary model corresponding to the previous own-history definition, estimate prediction R² by fitting alternating blocks and testing the complementary blocks entirely within the early half. Combine this early estimate with the early slow cosine. The primary timing and late targets remain unchanged.
