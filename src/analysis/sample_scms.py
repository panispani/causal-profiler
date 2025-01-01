import os
import json
import dill
import time
import random
import sys
from tqdm import tqdm

from constants import (
    QueryType,
    NoiseDistribution,
    NoiseMode,
    MechanismFamily,
    VariableDataType,
    ErrorMetric,
)
from space_of_interest import SpaceOfInterest
from sampler import Sampler
from query import Query
from variable import Variable


# Parameter grids
NUM_VARIABLES_LIST = range(3, 21)  # [3..20]
#NUM_VARIABLES_LIST = [3, 4, 5, 6, 7, 8, 10, 12, 15, 20]
EDGES_RATIOS = [0.2, 0.4, 0.6, 0.8, 1.0]
PROP_HIDDEN_LIST = [0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3]
NUM_CATEGORIES_LIST = [2, 3, 4, 5, 7, 10]
NUM_NOISE_REGIONS_LIST = [2, 10, 30, 50, 100, 200, 500]
#NUM_NOISE_REGIONS_LIST = [2, 3, 4, 5, 6, 7]
#DATASET_SIZES = [1000, 10000, 100000, 1000000, 10000000]  # [1k, 10k, 100k, 1M, 10M]
DATASET_SIZES = [1]
SAMPLES_PER_COMBO = 10  # Number of SCMs per parameter combination
NUM_QUERIES = 10


def main():
    """
    Iterate over all desired parameter combinations. For each combination:
      1) Construct a SpaceOfInterest
      2) Sample multiple SCMs
      3) Save them in src/analysis/data/
    """

    # Ensure output directory exists
    output_dir = os.path.join(os.path.dirname(__file__), "data")
    os.makedirs(output_dir, exist_ok=True)

    for N in tqdm(NUM_VARIABLES_LIST, desc="NUM_VARIABLES_LIST"):
        # The maximum possible edges for a DAG on N nodes
        max_edges = N * (N - 1) // 2

        for edge_ratio in tqdm(EDGES_RATIOS, leave=False, desc="EDGES_RATIOS"):
            # Interpret `expected_edges` as a numeric expression
            expected_edges = edge_ratio * max_edges

            for hidden_prop in tqdm(PROP_HIDDEN_LIST, leave=False, desc="PROP_HIDDEN_LIST"):
                for num_cats in tqdm(NUM_CATEGORIES_LIST, leave=False, desc="NUM_CATEGORIES_LIST"):
                    for noise_regions in tqdm(NUM_NOISE_REGIONS_LIST, leave=False, desc="NUM_NOISE_REGIONS_LIST"):
                        for dataset_size in DATASET_SIZES:

                            # Create a subdirectory or a unique filename prefix
                            # to store the 10 SCMs for this parameter combo
                            prefix = (
                                f"N{N}_edges{edge_ratio}_hidden{hidden_prop}_"
                                f"cats{num_cats}_nr{noise_regions}_data{dataset_size}"
                            )
                            combo_dir = os.path.join(output_dir, prefix)
                            os.makedirs(combo_dir, exist_ok=True)

                            # 1. Create a SpaceOfInterest
                            soi = SpaceOfInterest(
                                # N nodes, single dimensional
                                number_of_nodes=(N, N),
                                variable_dimensionality=(1, 1),
                                # edges
                                expected_edges=str(expected_edges),
                                # discrete mechanism
                                mechanism_family=MechanismFamily.TABULAR,
                                # noise & variable specs
                                noise_mode=NoiseMode.ADDITIVE,
                                noise_distribution=NoiseDistribution.UNIFORM,
                                noise_args=[-1, 1],
                                number_of_noise_regions=str(noise_regions),
                                variable_type=VariableDataType.DISCRETE,
                                number_of_categories=(num_cats, num_cats),
                                # hidden variables
                                proportion_of_hidden_variables=hidden_prop,
                                # queries
                                number_of_queries=NUM_QUERIES,
                                query_type=QueryType.CONDITIONAL,  # or whichever you need
                                # dataset
                                number_of_data_points=dataset_size,
                            )

                            # 2. Instantiate the sampler
                            sampler = Sampler(soi)

                            # 3. Generate and save SAMPLES_PER_COMBO SCMs
                            for i in range(SAMPLES_PER_COMBO):

                                # (
                                #     data,
                                #     (queries, estimates),
                                #     (graph, index_to_variable),
                                # ) = sampler.generate_samples_and_queries()

                                # sample and set a random seed
                                seed = random.randrange(sys.maxsize)
                                random.seed(seed)
                                
                                # sample a scm and record sampling duration
                                t_start = time.time()
                                scm = sampler.generate_scm()
                                t_end = time.time()
                                
                                # save seed and sampling duration
                                scm.sampling_duration = t_end - t_start
                                scm.sampling_seed = seed
                                # print('SCM sampled in ' + str(int(scm.sampling_duration)) + ' seconds')

                                # Save SCM as .pkl
                                scm_filename = os.path.join(combo_dir, f"scm_{i+1}.pkl")
                                with open(scm_filename, "wb") as f:
                                    dill.dump(scm, f)

                                # # Optionally, save queries & estimates
                                # queries_filename = os.path.join(
                                #     combo_dir, f"queries_{i+1}.json"
                                # )
                                # with open(queries_filename, "w") as f:
                                #     json.dump(
                                #         {
                                #             "queries": [str(q) for q in queries],
                                #             "estimates": estimates,
                                #         },
                                #         f,
                                #     )

                                # # Optionally, save dataset
                                # data_filename = os.path.join(
                                #     combo_dir, f"data_{i+1}.pkl"
                                # )
                                # with open(data_filename, "wb") as f:
                                #     dill.dump(data, f)

                            params_path = os.path.join(combo_dir, "params.json")
                            #print(f"Sampled from {soi}")
                            if not os.path.exists(params_path):
                                with open(params_path, "w") as f:
                                    json.dump(str(soi), f, indent=2)

                            # End of one parameter combo
    print("SCM sampling completed.")


if __name__ == "__main__":
    main()
