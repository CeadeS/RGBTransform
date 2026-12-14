from setuptools import setup, find_packages

setup(
    name='rgb-tranform',
    version='0.0.1',
    packages=find_packages(include=['rgb_transform', 'rgb_transform.*']),
    package_data={'rgb_transform': ['config.toml']},
    include_package_data=True,
    url='https://github.com/CeadeS/RGBTransform',
    license='BSD-3-Clause License',
    author='Martin Hofmann',
    author_email='Martin.Hofmann@tu-ilmenau.de',
    description='Transforms multi channel tiffs made by Dunker et al. microscope to rgb.',
    install_requires=[
       'tifffile',
       'numpy',
       'Pillow',
       'tomli; python_version < "3.11"',
       ],
    extras_require={
        'torch': ['torch'],
        'gui': ['PyQt5', 'gevent', 'tqdm'],
    },
    classifiers=[
        'Development Status :: 4 - Beta',
        'Intended Audience :: Developers',
        'Intended Audience :: Education',
        'Intended Audience :: Science/Research',
        'License :: OSI Approved :: BSD License',
        'Operating System :: POSIX :: Linux',
        'Operating System :: Microsoft :: Windows :: Windows 10',
        'Programming Language :: Python :: 3',
        'Programming Language :: Python :: 3.9',
        'Programming Language :: Python :: 3.10',
        'Programming Language :: Python :: 3.11',
    ],
)
