# SearchDiffusion Indoor Benchmark

Status: Experimental — visual QA pending.

## Source

Roboflow Indoor Objects, version 7.
License: CC BY 4.0.
URL: https://universe.roboflow.com/yuqi-exjhk/indoor-objects-1epjv-kn9jo/dataset/7

## Current subset

- Source split: test
- Selected images: 30
- Selection: perceptual hash and filename-based grouping
- Random seed: 42

Target classes:
- chair
- door
- fire extinguisher
- table

Original Roboflow class IDs are preserved.

## Storage

Images are stored locally outside this Git repository.
Only scripts, configuration and manifests are version-controlled.

## Limitations

The current scripts use local absolute paths.
The grouping heuristic does not establish scene independence.
Visual inspection and annotation QA are pending.
This is not yet a finalized evaluation benchmark.
