# Visual perception

`cv-play perceive FRAME.png` describes bounded connected color regions locally. Optional `--compare OTHER.png` returns approximate similarity. With `--endpoint URL --model MODEL --authorize` the configured multimodal model can instead propose bounded labels, positions, areas, colors and confidence estimates. Only explicitly chosen local images are sent. Model labels and confidence are unverified, and local confidence describes pixel agreement, not semantic correctness.

Scene retrieval is bounded and scoped to one caller-owned index. Approximate matching considers uniquely corresponding objects and relative geometry, tolerates translation and some distractors, and optionally ignores colors. Duplicate/low-confidence objects are not positive identity evidence. Similarity must not replace the exact live-action freshness guard or native reward qualification. No policy behavior, stored champion or tool approval changes in this increment.
