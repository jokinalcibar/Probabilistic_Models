from setuptools import setup, find_packages

setup(
    name='test1',
    version='0.1.0',
    packages=find_packages(where='src'),
    package_dir={'': 'src'},
    install_requires=[
        # Your project dependencies
    ],
)
