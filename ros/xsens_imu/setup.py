# For catkin_python_setup(). Without ROS: pip install -e .
try:
    from catkin_pkg.python_setup import generate_distutils_setup
    from setuptools import setup
    setup(**generate_distutils_setup(packages=["xsens_imu"], package_dir={"": "src"}))
except ImportError:
    from setuptools import setup
    setup(name="xsens_imu", version="0.1.0", packages=["xsens_imu"], package_dir={"": "src"},
          install_requires=["pyserial"])
