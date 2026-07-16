# This is a custom-made image for simulating the new version of VRX
# With ROS2, Ubuntu 24.04 and new Gazebo
FROM osrf/ros:jazzy-desktop-full

# Install IGN Gazebo Harmonic
RUN apt-get update && sudo apt-get install lsb-release wget gnupg nano inetutils-ping -y
RUN lsb_release -cs
RUN dpkg --print-architecture
RUN wget https://packages.osrfoundation.org/gazebo.gpg -O /usr/share/keyrings/pkgs-osrf-archive-keyring.gpg
RUN echo "deb [arch=$(dpkg --print-architecture) signed-by=/usr/share/keyrings/pkgs-osrf-archive-keyring.gpg] http://packages.osrfoundation.org/gazebo/ubuntu-stable $(lsb_release -cs) main" | sudo tee /etc/apt/sources.list.d/gazebo-stable.list > /dev/null
RUN apt-get update && apt-cache search gz- && apt-get install gz-harmonic -y

RUN apt install ros-jazzy-ros-gz-interfaces ros-jazzy-xacro ros-jazzy-joy-teleop ros-jazzy-gps-msgs -y


RUN apt install libspdlog-dev libceres-dev libeigen3-dev libomp-dev -y    

RUN apt install git build-essential cmake genromfs python3-pip python3-venv -y

# Install PX4 repository
RUN git clone https://github.com/PX4/PX4-Autopilot.git --recursive
# Set PX4 working directory
RUN cd PX4-Autopilot/Tools/setup && ./ubuntu.sh --break-system-packages

# Install PX4 repository
RUN cd /root/ && git clone https://github.com/koide3/small_gicp
# Set PX4 working directory
RUN cd /root/small_gicp && mkdir build && cd build && cmake .. -DCMAKE_BUILD_TYPE=Release && make -j4 && make install

RUN cd && mkdir -p ros2_ws/src && cd ros2_ws/src && git clone https://github.com/robotics-upo/mr-radio-localization --recursive
SHELL ["/bin/bash", "-c"]
RUN cd $HOME/ros2_ws/src && git clone https://github.com/PX4/px4_msgs.git && cd ~/ros2_ws
RUN sudo apt-get install ros-jazzy-sophus -y
RUN cd $HOME/ros2_ws/src && git clone https://github.com/robotics-upo/eliko_ros.git && cd ~/ros2_ws
RUN cd $HOME/ros2_ws/src && git clone https://github.com/PX4/px4_ros_com && cd ~/ros2_ws
RUN cd $HOME/ros2_ws && source /opt/ros/jazzy/setup.bash && colcon build --symlink-install

# By default the DockerFile uses the root as user. 
# We will add a custom user so that we work in user space by default
# And then switch to that user
# Source: https://www.docker.com/blog/understanding-the-docker-user-instruction/
RUN useradd -ms /bin/bash jazzy
# Sometimes it is good to add a password so that we can use sudo to install things
# To this end, uncomment the following line, remove extra ### and change the password 
RUN echo "jazzy:jazzy" | chpasswd  
#### Remove #### to change the password
RUN adduser jazzy sudo & adduser jazzy dialout & adduser jazzy plugdev & echo Hi
RUN usermod -aG sudo jazzy

USER jazzy

# We will use the home directory as work directory
# So that the docker starts at HOME!
WORKDIR "/home/jazzy"
ENV HOME="/home/jazzy"
