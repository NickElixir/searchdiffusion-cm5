# SearchDiffusion

[Orin RC2-640.1 deployment](deploy/rc2-640/README.md) · [SSH and RViz guide](deploy/rc2-640/SearchDiffusion-SSH.md) · [ARM64 release with weights and dependencies](https://github.com/NickElixir/searchdiffusion-cm5/releases/tag/perception-v0.2.0-rc.2-640.1)

Use the deployment directory for this release. The original workspace below is the RC2 baseline.

[ROS 2 universal perception 0.2.0 RC2](ros_ws/src/searchdiffusion_universal/README.md) runs OV-DEIM-M and DINOv2 Small on RGB frames with a switchable target and multiple same-class tracks.

- [RC1 baseline](https://github.com/NickElixir/searchdiffusion-cm5/tree/baseline/orin-perception-v0.2.0-rc.1)
- [Mac validation notes](ros_ws/src/searchdiffusion_universal/VALIDATION.md)
- [Original ROS perception 0.1.0](https://github.com/NickElixir/searchdiffusion-cm5/tree/baseline/orin-perception-v0.1.0/ros_ws)
- [Earlier single-laptop offline comparison](ros_ws/benchmarks/ov-dino-single/README.md)

The new node has no autostart. The original ROS package remains alongside it for reference.
