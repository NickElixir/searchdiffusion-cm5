# Single-laptop offline reference

These are saved results from the earlier single-target RGB experiment. They are separate from both the 0.1.0 ROS YOLO package and the 0.2.0 multi-instance candidate. The original data and experiments remain on the development machine.

The reference is the one_euro,review row of summary.csv. It matched 33 inside and 223 on top on the reviewed annotation set. Compare using the same annotations and frame indices in review.csv and one-euro-frames.csv. The review includes interpolated boxes. Missing annotations mean no visible laptop. Matched requires IoU at least 0.5. A separate detection has zero intersection with the annotated laptop. An overlapping inaccurate box is counted separately.

Settings at 640×360 and 5 Hz used OV-DEIM-M with closed laptop, DINOv2 Small B3 references, top one by confidence, minimum score 0.05, similarity 0.35 and margin above 0.05. Boxes covering over 8% of the frame or over 6% at an edge were rejected. A new measurement below 0.18 needed previous support within two frames. Weak measured boxes down to 0.025 could recover for at most four frames with optical-flow support. One Euro smoothing was applied to the center.

The new gallery, multiple tracks and configurable geometry differ. Do not assign these counts to the new package.
