FROM ros2_image:latest
COPY bridge.py check.py /sd-bridge/
LABEL org.searchdiffusion.profile="rc2-640-bridge"
ENTRYPOINT ["/bin/bash","--noprofile","--norc","-ec","source /opt/ros/humble/setup.bash; exec python3 -B /sd-bridge/bridge.py \"$@\"","bridge"]
CMD []
