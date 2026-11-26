from setuptools import find_packages, setup

package_name = 'waste_control'

setup(
    name=package_name,
    version='1.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='Gayatri Vitkar',
    maintainer_email='gayatrivitkar13@gmail.com',
    description='Smart-Waste-Sorting-System robot control and manipulation package',
    license='Apache-2.0',
    extras_require={
        'test': [
            'pytest',
        ],
    },
    entry_points={
        'console_scripts': [
            'controller_node = waste_control.controller_node:main',
        ],
    },
)
