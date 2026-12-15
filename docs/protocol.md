# Verification protocol

## Which pixels are candidates?

The two 512 × 512 RGB tiles must be co-registered. For each location on a 32 × 32 grid, the model measures one minus cosine similarity between the two DINOv3-SAT features. It upsamples the distances bilinearly, quantizes them into 4,096 bins on [0, 2], then takes the first bin entirely above or at 0.315. The resulting support is sampled on a 256 × 256 grid. Both dates use the same support.

SAM 3 evaluates each query on the native and 90° views. After rotating the second response back, the verifier quantizes each view to an eight-bit score. Its fused score is 0.72 times the lower response plus 0.28 times the higher one. The shared configuration uses one phrase per class.

## Can a nearby object explain the discrepancy?

CPV searches a 3 × 3 patch neighborhood in each direction. Matches must agree in their highest-scoring class. Their rank equals cosine similarity plus 0.18 times the inner product of the normalized class score vectors, minus 0.018 per Manhattan step. Each vector is normalized after adding 0.055 to each class score.

The weaker of the two cosine similarities must be at least 0.735. The return location must lie within one Manhattan step. CPV also checks endpoint confidence, agreement between views and connected-component overlap. The final veto is binary and class-specific. A failed match leaves a site undecided.

## Which date supports the class?

Let a denote the response to the class of interest, b the strongest response among the other classes, t the date under consideration and u the opposite date. SHC uses the following margin.

    min(a_t - a_u, a_t - b_t, b_u - a_u)

A proposal requires a_t ≥ 0.40 and a margin above 0.05. Persistent sites take negative evidence. An accepted component needs at least eight pixels and at least max(2, 10% of its area) candidate pixels with a margin of at least 0.20. Disabling SHC retains only a_t − a_u. Disabling CPV clears the veto.

## How is the contour recovered?

The initial positive prompt maximizes evidence weighted by distance inside the component within the seed support. A persistent neighbor may supply a negative prompt. The decoder scores masks by predicted quality times soft Dice overlap with positive evidence in the region. It keeps the component containing the seed and checks all existing prompt signs. It adds a positive point in missed support or a negative point in spillover, whichever residual is larger. Three rounds is an upper bound. The output footprint can extend outside the candidate support.

## What is scored?

**Membership.** Each query gets its own binary mask, pooling the two dates. The six masks may overlap. In the SECOND reference a changed pixel belongs to each class present at either endpoint. The scorer pools pixel counts per class across all pairs and averages class scores. Predicted bit 0 is water, followed by ground, low vegetation, trees, buildings and sports fields.

**Order.** A separate readout selects the strongest accepted endpoint and the strongest distinct counterpart. It prefers an accepted class on the other date when one is available. Ordered micro-F1 requires both labels and the location to agree. For swap agreement the two predictions are compared after undoing the reversal, over the union of detected sites. An incorrect transition may still reverse consistently.

**Caption.** The example caption describes the largest connected ordered transition using its centroid in a 3 × 3 partition. This transparent template is provided for inspection. It omits the scene-level policies of the caption benchmarks.

## SECOND diagnostics

Use the original 593-name list from [OpenDPR](https://github.com/guoqi2002/OpenDPR). Preserve its bytes and line endings. The reference layout has sibling folders im1, im2, label1 and label2. The scorer accepts SECOND RGB labels or single-channel integer IDs from 0 through 6. No imagery, roster, checkpoints or labels are bundled.

~~~bash
python -m changeverify.diagnostics shift --weights weights --root data/SECOND/train --roster data/SECOND_val_593.txt --out results/shift
python -m changeverify.diagnostics reverse --weights weights --root data/SECOND/train --roster data/SECOND_val_593.txt --out results/reverse
python -m changeverify.second --root data/SECOND/train --roster data/SECOND_val_593.txt --pred results/packed --out results/score.json
~~~

The shift control pairs 16 deterministically selected first dates with translated copies at eight offsets. It measures any-class false positives on the central 448 × 448 area with SHC and IPR fixed. This is a global translation control. Real parallax can vary across the scene.

The reversal control swaps date-specific evidence and uses the same candidate gate. Each prediction is scored against the reference in its own temporal order before IPR. The two controls estimate percentile intervals from 10,000 paired bootstrap draws, resampling source images or image pairs respectively, with seed 763315.

The last command independently scores six-bit prediction PNGs named exactly as the roster entries. It reads no model weights. Pixel-wise re-scoring, replay from saved features and a fresh run from RGB answer different reproducibility questions. Re-encoding with a different SAM build or batch layout may change floating-point results.
