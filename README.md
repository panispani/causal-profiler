# Lazy local setup

```bash
conda create -n benchscm python=3.9
conda activate benchscm
# Only the first time
pip install -r requirements.txt
# conda activate benchscm
```
# Testing
The `tests` directory mirrors the structure of `src` and hosts all tests. Add there all unit / integration / e2e tests. To run tests:

```bash
pytest # Run all tests
pytest tests/envs/test_noisy_1d_grid.py # Runs all tests in test_noisy1dgrid.py
pytest tests/envs/test_noisy_1d_grid.py::test_environment_initialization # Runs a specific test function
pytest tests/envs/test_noisy_maze.py::TestNoisyMaze::test_reset
```

# Examples

TODO
```bash
python src/scm.py --arg1 arg
```



