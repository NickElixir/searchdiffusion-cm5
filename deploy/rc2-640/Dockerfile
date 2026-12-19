ARG BASE=isaac_ros_dev-aarch64:yolo2
FROM ${BASE}
USER root
SHELL ["/bin/bash","-eo","pipefail","-c"]
ENV SD_WEIGHTS=/opt/rc2/weights HF_HUB_OFFLINE=1 LIBREYOLO_HUB_KERNELS=0 PYTHONDONTWRITEBYTECODE=1
WORKDIR /opt/rc2/ros_ws
COPY lib/ /opt/rc2/lib/
COPY weights/ /opt/rc2/weights/
RUN cd /opt/rc2/weights && echo 'c6b2e03e4253ba81b7c29c8043d5f5ab30f5e561a8b33f9080de9545bd3619fb  LibreOVDEIMm/model.safetensors' | sha256sum -c - && echo 'ae1e99fcefd534ed978cdeb8326f08030c96e28b7a81ffcbc98a857c84d14be1  dinov2-small/model.safetensors' | sha256sum -c -
COPY src/ src/
RUN source /opt/ros/humble/setup.bash && colcon build --packages-select searchdiffusion_universal
COPY entry.sh /opt/rc2/entry.sh
RUN bash /opt/rc2/entry.sh ros2 pkg executables searchdiffusion_universal | grep detector_640 && bash /opt/rc2/entry.sh python3 -m unittest discover -v -s src/searchdiffusion_universal/test
LABEL org.searchdiffusion.profile="rc2-640"
ENTRYPOINT ["bash","/opt/rc2/entry.sh"]
CMD []
