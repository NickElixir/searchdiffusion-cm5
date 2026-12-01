# F9 independent read-only review

Independent read-only review. Worktree: `searchdiffusion-cm5-m311b`. Scope: spec §§24–26, 34–35, original B2 and F9 evidence. No hardware commands, data mutation or new measurements by the reviewer.

## Archived baseline — PARTIAL before new F9 runs

- Validated 9.92 processed FPS over 300 s with OV5647 at 30 FPS, B2 320/2, FP32 raw BGR; 3,009/3,009 headers matched over the full process. All archived detection lists were empty. The window validates workflow and bounded buffering, not representative scene quality or meaningful box/mapping validation on the live scene.
- Reconciled the 3,750-receipt cohort: 2,975 finished inside, 774 were replaced, one finished after the window. An earlier input finished inside the window (2,976 completions); a second earlier input was replaced inside (775 replacement events). The 8,979 figure is extrapolated. The 8,949 published and 3,738 received in the diagnostics interval yield an estimated 5,211 pre-callback gap, without DDS attribution.
- Verified that 13/692 is fixed-point, area-stratified COCO recall at score ≥0.25, IoU ≥0.50, not AR small. Ground truth uses original COCO area ≤1,024 px² with excluded crowd/ignored instances, not bounding-box area.
- Reused resolution evidence is a matched short ARM JPEG benchmark; quality is measured on the host. A 15 FPS camera run and the direct BGR/replay/live comparison were needed before F9 selection.

## F9 protocol and initial three cells — PARTIAL before final raw capture

- PASS for 14.65 standalone / 13.20 replay / 10.10 live processed FPS in the available 30 FPS comparison, and for reuse of the 320/416/640 timings. Replay processes a subset of the same BGR frames. Live scene and publisher are different; this contrast does not isolate a DDS-only effect.
- Confirmed initial live accounting: 258 callbacks = 201 completed in the cohort in-window + 56 replacements + one at the end; one earlier input brings processed completions to 202. The 567 diagnostic publications cover 19.019 s; this differs from the 20 s perception window.
- Verified unchanged stock guard SHA between runs. The 52/60°C thresholds are extra entry controls. `/proc` indices and the process identity check are correct; any capture CPU absent at either boundary is unknown. RSS/HWM includes warmup.
- Requested separate validation of receipt timestamp, coordinate/centre and mapping correctness on nonempty replay output; header checks alone cannot validate live detections if the observation scene has no boxes.

## Final selection and release — PASS (provisional 15 FPS); PARTIAL (15 FPS endurance)

- The five distinct r2 cells completed. In the 20 s live pair, 15 FPS gave 11.45 versus 9.75 processed FPS with p95 frame age 169.6 versus 204.8 ms. Publisher plus capture used 46.44% versus 100.05% of one core. This supports 15 FPS as the provisional configuration; there is no measured concurrent YOLOE reserve.
- Both attempts stopped between cells at the additional cooldown gate; no started workload failed its safety guard. The mirror and 60 s repeat windows did not run. The separate historical 300 s result validates profile 30 only.
- Confirmed safe release from `cm5-release-verification.log`: no F9 workload or camera owner; the exclusive benchmark lock was free and closed after the check.
