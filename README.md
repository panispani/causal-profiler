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
pytest tests/test_space_of_interest.py # Runs all tests in test_space_of_interest.py
pytest tests/test_space_of_interest.py::test_number_of_data_points # Runs a specific test function
pytest tests/test_space_of_interest.py::TestSpaceOfInterest::test_number_of_data_points
# To see stdout
pytest -s tests/test_space_of_interest.py::TestSpaceOfInterest::test_number_of_data_points
```

# Examples

TODO

```bash
python src/main.py --mechanism_family NEURAL_NETWORK --number_of_data_points 200 --query_type CATE
```

# Misc

```bash
# Smart diff trick (otherwise try meld)
diff -u fqi1.py fqi2.py | diff-so-fancy
```
