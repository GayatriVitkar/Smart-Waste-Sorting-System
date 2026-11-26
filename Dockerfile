FROM osrf/ros:humble-desktop

# instalar cosas útiles
RUN apt-get update && apt-get install -y \
    python3-pip \
    python3-colcon-common-extensions \
    ros-humble-cv-bridge \
    ros-humble-image-transport \
    ros-humble-vision-opencv \
    && rm -rf /var/lib/apt/lists/*

# instalar python deps
RUN pip install "numpy<2" tensorflow pillow

# crear workspace
WORKDIR /ros2_ws

# source ROS automáticamente
RUN echo "source /opt/ros/humble/setup.bash" >> ~/.bashrc

CMD ["/bin/bash"]
