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
pytest --ignore=tests/test_scm_sampling_performance.py
pytest --ignore=tests/test_scm_sampling_performance.py --ignore=anotherOne.py
pytest $(ls tests | grep -v "test_file_to_exclude.py")
```

# Examples

```bash
python src/main.py --number_of_nodes 10 20 --variable_dimensionality 3 --mechanism_family LINEAR --mechanism_args RNN,8 --expected_degree 1 --noise_distribution GAUSSIAN --noise_mode MULTIPLICATIVE --noise_args 0,1 --variable_type DISCRETE --markovian --control_positivity --causal_graph graph_file.txt --number_of_queries 2 --query_type CATE --specific_query example_query --number_of_data_points 500

```

# Misc

```bash
# Smart diff trick (otherwise try meld)
diff -u fqi1.py fqi2.py | diff-so-fancy
```
