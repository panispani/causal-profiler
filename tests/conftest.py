import os
import sys

current_dir = os.path.dirname(os.path.realpath(__file__))

# Get the root directory of the project
project_root = os.path.abspath(os.path.join(current_dir, os.pardir, "src"))

# Add the project root directory to the Python path
sys.path.insert(0, project_root)
