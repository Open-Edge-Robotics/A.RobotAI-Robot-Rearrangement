cmake_minimum_required(VERSION 3.10)
project(xsens_imu)
find_package(catkin REQUIRED)
catkin_python_setup()
catkin_package()
catkin_install_python(PROGRAMS scripts/xsens_imu_node.py scripts/mti_tool.py scripts/mti_viewer.py
  DESTINATION ${CATKIN_PACKAGE_BIN_DESTINATION})
install(DIRECTORY launch config rviz udev DESTINATION ${CATKIN_PACKAGE_SHARE_DESTINATION})
