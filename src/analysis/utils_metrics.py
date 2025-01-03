import statistics
import networkx as nx

from scm import SCM


def get_DAG_metrics(scm: SCM):
    """
    Computes several graph-based metrics on the input SCM causal graph (DAG over the observed and unobserved varaibles):
      - average and variance of degrees (undirected-degree, in-degree and out-degree)
      - average and variance number of ancestors
      - average and variance number of descendants
      - average, variance and max causal path length
      - average, variance and max open path length (TODO)
      
    Returns a dictionary with these metrics.
    """
    # 1) Build the SCM's DAG over the observed and unobserved endogeneous varaibles
    G = nx.DiGraph()
    for var_id in scm.variables:
        if not scm.variables[var_id].exogenous:
            G.add_node(var_id)
    for parent_id, child_ids in scm.children.items():
        if not scm.variables[parent_id].exogenous:
            for child_id in child_ids:
                if not scm.variables[child_id].exogenous:
                    G.add_edge(parent_id, child_id)
    
    # 2) Degree analysis
    und_degrees = [val for _, val in G.degree()]
    in_degrees = [val for _, val in G.in_degree()]
    out_degrees = [val for _, val in G.out_degree()]
    avg_und_degrees = statistics.mean(und_degrees)
    avg_in_degrees = statistics.mean(in_degrees)
    avg_out_degrees = statistics.mean(out_degrees)
    variance_of_und_degrees = (0 if len(und_degrees) < 2
                           else float(statistics.mean([d**2 for d in und_degrees])
                                      - statistics.mean(und_degrees)**2))
    variance_of_in_degrees = (0 if len(in_degrees) < 2
                           else float(statistics.mean([d**2 for d in in_degrees])
                                      - statistics.mean(in_degrees)**2))
    variance_of_out_degrees = (0 if len(out_degrees) < 2
                           else float(statistics.mean([d**2 for d in out_degrees])
                                      - statistics.mean(out_degrees)**2))
    
    # 3) Ancestors / Descendants
    num_ancestors_list = []
    num_descendants_list = []
    for node in G.nodes():
        anc = nx.ancestors(G, node)
        desc = nx.descendants(G, node)
        num_ancestors_list.append(len(anc))
        num_descendants_list.append(len(desc))
    avg_num_ancestors = float(sum(num_ancestors_list)) / max(len(num_ancestors_list), 1)
    var_num_ancestors = (0 if len(num_ancestors_list) < 2
                         else float(statistics.mean([x**2 for x in num_ancestors_list])
                                    - statistics.mean(num_ancestors_list)**2))
    avg_num_descendants = float(sum(num_descendants_list)) / max(len(num_descendants_list), 1)
    var_num_descendants = (0 if len(num_descendants_list) < 2
                           else float(statistics.mean([x**2 for x in num_descendants_list])
                                      - statistics.mean(num_descendants_list)**2))
    
    # 4) Causal path length
    causal_path_lengths = []
    for node in G.nodes():
        # BFS or single-source shortest paths
        sp = nx.single_source_shortest_path_length(G, node)
        # exclude the node itself
        for target, dist in sp.items():
            if target != node:
                causal_path_lengths.append(dist)
    avg_causal_path_len = float(sum(causal_path_lengths)) / max(len(causal_path_lengths), 1) if causal_path_lengths else 0.0
    var_causal_path_len = (0 if len(causal_path_lengths) < 2
                           else float(statistics.mean([x**2 for x in causal_path_lengths])
                                      - statistics.mean(causal_path_lengths)**2))
    try:
        longest_causal_path_len = nx.dag_longest_path_length(G)
    except nx.NetworkXUnfeasible:
        # If the graph has cycles, dag_longest_path_length() will fail
        longest_causal_path_len = -1
    
    # 5) Open path length TODO
    # list the colliders, for each collider and for each incoming arrow to this collider, hide this arrow and compute the open paths
    # store all these paths together AND remove duplicated paths
    # compute max, avg, var
    
    return {
        'avg_und_degrees': avg_und_degrees,
        'variance_of_und_degrees': variance_of_und_degrees,
        'avg_in_degrees': avg_in_degrees,
        'variance_of_in_degrees': variance_of_in_degrees,
        'avg_out_degrees': avg_out_degrees,
        'variance_of_out_degrees': variance_of_out_degrees,
        'avg_num_ancestors': avg_num_ancestors,
        'var_num_ancestors': var_num_ancestors,
        'avg_num_descendants': avg_num_descendants,
        'var_num_descendants': var_num_descendants,
        'longest_causal_path_length': longest_causal_path_len,
        'avg_causal_path_len': avg_causal_path_len,
        'var_causal_path_len': var_causal_path_len,
    }

def get_ADMG_metrics(scm):
    """
    Computes several graph-based metrics on the input SCM causal graph projected on the observed variables only (ADMG):
      - number of maximal confounded components (called c-components)
      - average, variance and max size of the maximal c-components
      - average and variance number of siblings (two varaibles are siblings if they are linked by a bidirected edge)
      
    Returns a dictionary with these metrics.
    """
    # 1) Build a NetworkX DiGraph with hidden confounders from the SCM's 'adjacency_list' projected on the observed variables
    G = nx.DiGraph()
    adjacency_dict, _ = scm.extract_adjacency_list()
    if len(adjacency_dict) < 2:
            return {
                'num_c_components': 0,
                'largest_c_comp_size': 0,
                'avg_c_comp_size': 0,
                'var_c_comp_size': 0,
                'avg_num_siblings': 0,
                'var_num_siblings': 0,
            }
    else:
        nodes_list = []
        hidden_confounders_list = []
        hidden_confounder_index = 0
        for parent_id, child_ids in adjacency_dict.items():
            nodes_list.append(parent_id)
            G.add_node(parent_id)
            for child_id in child_ids:
                if G.has_edge(child_id, parent_id): # there is a bidirected edge between child_id and parent_id
                    # remove existing edge
                    G.remove_edge(child_id, parent_id)
                    # add hidden confounder
                    hidden_conf = 'U_' + str(hidden_confounder_index)
                    hidden_confounders_list.append(hidden_conf)
                    G.add_edge(hidden_conf, child_id)
                    G.add_edge(hidden_conf, parent_id)
                    hidden_confounder_index += 1
                else:
                    G.add_edge(parent_id, child_id)
        
        # 2) Find the maximal c-components
        # Create an undirected subgraph of G, called G_ccomp, containing only the hidden confounders' edges
        G_ccomp = nx.Graph()
        for hidden_conf in hidden_confounders_list:
            for child1 in G.successors(hidden_conf):
                for child2 in G.successors(hidden_conf):
                    if child1 != child2:
                        G_ccomp.add_edge(child1, child2)
        if G_ccomp.number_of_edges() < 1:
            return {
                'num_c_components': 0,
                'largest_c_comp_size': 0,
                'avg_c_comp_size': 0,
                'var_c_comp_size': 0,
                'avg_num_siblings': 0,
                'var_num_siblings': 0,
            }
        else:
            # Find the maximal complete subgraphs of G_ccomp
            ccomps_list = list(nx.find_cliques(G_ccomp))
            ccomps_sizes_list = [len(ccomp) for ccomp in ccomps_list]
            # Compute metrics
            num_c_components = len(ccomps_list)
            largest_c_comp_size = (max(ccomps_sizes_list) if len(ccomps_sizes_list) > 0
                                                        else 0)
            avg_c_comp_size = float(sum(ccomps_sizes_list)) / max(len(ccomps_sizes_list), 1)
            var_c_comp_size = (0 if len(ccomps_sizes_list) < 2
                                else float(statistics.mean([x**2 for x in ccomps_sizes_list])
                                        - statistics.mean(ccomps_sizes_list)**2))
            
            # 1) Siblings: share at least one hidden confounder
            sibling_counts = []
            for node in nodes_list:
                # Find parents of 'node'
                parents_list = G.predecessors(node)
                hidden_conf_parents_list = []
                # Keep only hidden confounders
                for parent in parents_list:
                    if parent in hidden_confounders_list:
                        hidden_conf_parents_list.append(parent)
                # Count siblings
                count_siblings = 0
                for other in nodes_list:
                    if other == node:
                        continue
                    other_parents = set(G.predecessors(other))
                    if set(hidden_conf_parents_list) & other_parents:  # non-empty intersection
                        count_siblings += 1
                sibling_counts.append(count_siblings)
            avg_num_siblings = float(sum(sibling_counts)) / max(len(sibling_counts), 1)
            var_num_siblings = (0 if len(sibling_counts) < 2
                                else float(statistics.mean([x**2 for x in sibling_counts])
                                        - statistics.mean(sibling_counts)**2))

            return {
                'num_c_components': num_c_components,
                'largest_c_comp_size': largest_c_comp_size,
                'avg_c_comp_size': avg_c_comp_size,
                'var_c_comp_size': var_c_comp_size,
                'avg_num_siblings': avg_num_siblings,
                'var_num_siblings': var_num_siblings,
            }

