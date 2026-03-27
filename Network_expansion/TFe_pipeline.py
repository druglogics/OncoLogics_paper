# TRANSCRIPTION FACTOR EFFECTS NEKOFINDER PIPELINE
# ////////////////////////////////////////////////////////////////////////
# PIPELINE FOR DRUG TARGET TO TFs NETWORK GENERATION USING NEKO
''' This script generates a network of transcription factors (TFs) associated with selected drug targets using the Neko tool and the SIGNOR database.
Modules:
- `load_TFs_list(file_path, sep=";")`: Load a list of transcription factors (TFs) from a CSV file.
- `load_drug_targets(drugID, file_path, sep=",")`: Load a list of drug targets for a specific drug ID from a CSV file.
- `load_signor_resource_set(file_path)`: Load the SIGNOR resource set from a TSV file.
- `generate_network(drug_targets_list, resource_set, TF_list)`: Generate a transcription factor (TF) network based on drug targets and the SIGNOR database.
- `evaluate_ref_TFs(new_net, TF_list, drug_targets_list)`: Evaluate the network to find TFs present in the reference list and map drug targets to UniProt IDs.
- `map_uniprot_to_genesymbol(path, delimiter, node_table)`: Map UniProt IDs to gene symbols in a list of shortest paths.
- `logical_propagation(G, source, target)`: Simulate signal propagation in a directed graph and determine the cumulative effect of the signal.
- `evaluate_shortest_paths(network, drug_targets_uniprot, TF_uniprot)`: Evaluate shortest paths from drug targets to TFs and calculate cumulative effects.
- `load_input_data(TFs_file_path, drugID, drug_targets_file_path, signor_file_path)`: Load input data for the network generation pipeline.
- `evaluate_cumulated_effects(new_net, drug_targets_list, TF_list)`: Evaluate cumulative effects of the network and reference TFs.
- `main(TFs_file_path, drugID, drug_targets_file_path, signor_file_path, export_results=False, output_path=None)`: Main function to execute the pipeline for generating a drug target to TFs network using Neko.
- `export_net_results(drugID, output_path, network, network_info, cumulated_effect_df, evaluation_results)`: Export the generated network and results to files.
Pipeline Steps:
1. Load input data (TFs list, drug targets, SIGNOR resource set).
2. Generate the transcription factor network.
3. Evaluate cumulative effects and reference TFs.
4. Optionally export the results to files.
Dependencies:
- `neko`: For network generation and resource handling.
- `networkx`: For graph operations.
- `pandas`: For data manipulation.
- `os`: For file path operations.
Usage:
- Define file paths for TFs list, drug targets, and SIGNOR database.
- Call the `main` function with appropriate parameters to execute the pipeline.
- Optionally export results by setting `export_results=True` and providing an `output_path`.
'''
# ////////////////////////////////////////////////////////////////////////
# LOAD LIBRARIES ////////////////////////////////////////////////
# Neko libraries
from neko.core.network import Network
from neko.inputs import Universe, signor
from neko._outputs.exports import Exports

# Other libraries
import networkx as nx
import pandas as pd
import os


# ////////////////////////////////////////////////////////////////////////
# FUNCTIONS TO COLLECT DATA /////////////////////////////////////////

def load_TFs_list(file_path, sep=";"):
    """
    Load the list of reference transcription factors (TFs) from a CSV file.

    Returns:
        list: A list of transcription factors.
    """
    # Load the TFs list from a CSV file
    TF_list = pd.read_csv(file_path, sep=sep)
    TF_list = TF_list["TF"].tolist()

    # Report the number of TFs loaded
    print(f"Loaded {len(TF_list)} transcription factors from {file_path}.")

    return TF_list

def load_drug_targets(drugID, file_path, sep=","):
    """
    Load the list of drug targets from a CSV file.

    Returns:
        list: A list of drug targets.
    """
    # Load the drug targets from a CSV file
    drugs_df = pd.read_csv(file_path, sep=sep, header=0, index_col=0)

    # Filter the DataFrame for the specified drug ID
    drug_targets = drugs_df.loc[drugID, "combined_targets"].split(",")
    drug_targets = [x.strip() for x in drug_targets]  # Remove whitespace
    drug_targets_list = list(set(drug_targets))  # Remove duplicates
    print(f"Loaded {len(drug_targets_list)} targets for drug {drugID}.")

    return drug_targets_list

def load_signor_resource_set(file_path):
    """
    Load the resource set from a TSV file.

    Returns:
        list: A list of resources.
    """
    resources = Universe()
    resources = signor(file_path)
    resources.build()
    # Change the variable to resources.interactions
    resource_set = resources.interactions
    print("Loaded interactions from SIGNOR database.")
    return resource_set


# ////////////////////////////////////////////////////////////////////////
# FUNCTIONS TO GENERATE NETWORK /////////////////////////////////////////

def generate_network(
    drug_targets_list: list,
    resource_set: str,
    TF_list: list,
):
    """
    Generate a transcription factor (TF) network based on drug targets and the SIGNOR database.

    Parameters:
        drug_targets_list (list): A list of drug targets.
        resource_set (str): The resource set from SIGNOR.
        TF_list (list): A list of transcription factors.
        output_path (str): The path to save the output files.
    """
    # Create a new network
    new_net = Network(initial_nodes=drug_targets_list, resources=resource_set)
    new_net.connect_as_atopo(max_len=2, strategy="radial", outputs=TF_list)
    nodes_number = len(new_net.nodes)
    edges_number = len(new_net.edges)

    # Filter and modify the network
    # Remove bimodal interactions
    for index, row in new_net.edges[new_net.edges["Effect"] == "bimodal"].iterrows():
        new_net.remove_edge(row["source"], row["target"])
    new_net.remove_disconnected_nodes()
    nodes_number_filtered = len(new_net.nodes)
    edges_number_filtered = len(new_net.edges)

    # Store network information in a dictionary
    network_info = {
        "nodes_number": nodes_number,
        "edges_number": edges_number,
        "nodes_number_filtered": nodes_number_filtered,
        "edges_number_filtered": edges_number_filtered,
    }

    return new_net, network_info


# /////////////////////////////////////////////////////////////////////////
# FUNCTIONS TO EVALUATE NETWORK /////////////////////////////////////////

def evaluate_ref_TFs(
    new_net: Network,
    TF_list: list,
    drug_targets_list: list,
):
    """
    Evaluate the network to find the transcription factors (TFs) that are present in the reference list.

    Returns:
        dict: A dictionary containing the number of TFs and drug targets in the network.
        list: A list of UniProt IDs for the TFs.
        list: A list of UniProt IDs for the drug targets.
    """
    node_table = new_net.nodes
    edge_table = new_net.edges

    # Find TFs in the node table
    TF_uniprot = []
    for TF_name in TF_list:
        if TF_name in node_table["Genesymbol"].values:
            TF_uniprot.append(
                node_table[node_table["Genesymbol"] == TF_name]["Uniprot"].values[0]
            )

    # Find target nodes that are TFs
    target_nodes_TF = [
        node for node in new_net.edges["target"].tolist() if node in TF_uniprot
    ]

    # Map drug targets to UniProt IDs
    drug_targets_uniprot = []
    for target in drug_targets_list:
        if target in node_table["Genesymbol"].values:
            drug_targets_uniprot.append(
                node_table[node_table["Genesymbol"] == target]["Uniprot"].values[0]
            )

    # Find drug targets in the edge table as source nodes
    # Initialize the dictionary to store the number of edges for each drug target
    source_drugtarget = {}
    for g in drug_targets_uniprot:
        # Count the number of edges where the drug target is the source
        source_drugtarget[g] = len(edge_table[edge_table["source"] == g])

    # Store all variables in a dictionary
    ref_TF_evaluation = {
        "TFs_nodes_number": len(TF_uniprot),
        "drugtarget_nodes_number": len(target_nodes_TF),
        "source_drugtarget": source_drugtarget,
    }
    return ref_TF_evaluation, TF_uniprot, drug_targets_uniprot

# Mapping UniProt IDs to gene symbols in the list of shortest paths
def map_uniprot_to_genesymbol(path, delimiter, node_table):
    path_names = []
    for node in path.split(delimiter):
        gene_symbol = node_table[node_table["Uniprot"] == node]["Genesymbol"]
        if not gene_symbol.empty:
            path_names.append(gene_symbol.values[0])
        else:
            path_names.append(
                node
            )  # Keep the original UniProt ID if no mapping is found
    return path_names

# Logical propagation function to find the effect from drug targets to TFs
def logical_propagation(G, source, target):
    """
    Simulate signal propagation from source to target in a directed graph. Final effect is determined by the number of inhibitory signals encountered along the path.
    - If the number of inhibitory signals is odd, the final effect is inhibitory (-1).
    - If the number of inhibitory signals is even, the final effect is activating (1).

    Returns:
        final_effect (int): The cumulative effect of the signal propagation, where -1 indicates an inhibitory effect and 1 indicates an activating effect.
        path (list): The shortest path from the source to the target as a list of nodes.
    """
    path = nx.shortest_path(G, source=source, target=target, weight=None)  # Find the shortest path
    effect = 1  # Start with active signal
    inhibitory_count = 0  # Count of inhibitory signals (edges)

    for i in range(len(path) - 1):
        edge_weight = G[path[i]][path[i + 1]]["weight"]
        if edge_weight == -1:  # If the edge is inhibitory
            inhibitory_count += 1
            effect *= -1  # Invert the signal
        elif edge_weight == 1:  # If the edge is activating
            continue  # Signal continues without change

    # Determine the final effect based on the count of inhibitory signals
    final_effect = -1 if inhibitory_count % 2 == 1 else 1

    return final_effect, path

# Evaluate shortest paths from drug targets to TFs
def evaluate_shortest_paths(network, drug_targets_uniprot, TF_uniprot):
    """
    Evaluate the shortest paths from drug targets to TFs in the network.
    Calculate the cumulative effects of the paths on the TFs.

    Returns:
        DataFrame: A DataFrame containing the cumulative effects and paths.
        Effect column: -1 for inhibitory effect, 1 for activating effect.
    """
    # Create directed graph from the network
    G = nx.DiGraph()
    node_table = network.nodes
    for _, row in network.edges.iterrows():
        weight = -1 if row["Effect"] == "inhibition" else 1
        G.add_edge(row["source"], row["target"], weight=weight)

    # Calculate cumulative effects for each drug target - TF pair
    cumulated_effect_results = []
    for target in drug_targets_uniprot:
        for tf in TF_uniprot:
            if tf in G.nodes and target in G.nodes and nx.has_path(G, target, tf):
                effect, path = logical_propagation(G, target, tf)

                # Format the path representation
                formatted_path = [
                    f"{path[i]} {'->' if G[path[i]][path[i + 1]]['weight'] == 1 else '-|'}"
                    for i in range(len(path) - 1)
                ] + [path[-1]]  # Add the last node without an arrow

                # Store results
                cumulated_effect_results.append(
                    {
                        "source": target,
                        "target": tf,
                        "cumulated effect": effect,
                        "steps": len(path) - 1,  # Number of steps in the path
                        "path": "".join(formatted_path),
                    }
                )

    # Make new DataFrame from the results
    cumulated_effect_df = pd.DataFrame(cumulated_effect_results)

    # Map UniProt IDs to gene symbols in the cumulated effect DataFrame
    cumulated_effect_df["source_name"] = cumulated_effect_df["source"].map(
        node_table.set_index("Uniprot")["Genesymbol"], na_action="ignore"
    )
    cumulated_effect_df["target_name"] = cumulated_effect_df["target"].map(
        node_table.set_index("Uniprot")["Genesymbol"], na_action="ignore"
    )
    cumulated_effect_df["path_names"] = cumulated_effect_df["path"].apply(
        lambda path: map_uniprot_to_genesymbol(path, " -> ", node_table)
    )
    cumulated_effect_df["path_names"] = cumulated_effect_df["path_names"].apply(
        lambda path: map_uniprot_to_genesymbol(" -| ".join(path), " -| ", node_table)
    )

    return cumulated_effect_df


# ///////////////////////////////////////////////////////////////////////////
# PIPELINE /////////////////////////////////////////////////////////

# STEP 1: LOAD DATA
def load_input_data(
    TFs_file_path: str,
    drugID: str,
    drug_targets_file_path: str,
    signor_file_path: str,
):
    """
    Load input data for the network generation.

    Parameters:
        TFs_file_path (str): Path to the file containing the list of transcription factors.
        drugID (str): Drug ID for which to load targets.
        drug_targets_file_path (str): Path to the file containing drug targets.
        signor_file_path (str): Path to the SIGNOR database file.

    Returns:
        tuple: A tuple containing the loaded TFs list, drug targets list, and resource set.
    """
    TF_list = load_TFs_list(TFs_file_path)
    drug_targets_list = load_drug_targets(drugID, drug_targets_file_path)
    resource_set = load_signor_resource_set(signor_file_path)

    return TF_list, drug_targets_list, resource_set


# STEP 3: EVALUATE CUMULATED EFFECTS
def evaluate_cumulated_effects(
    new_net: Network,
    drug_targets_list: list,
    TF_list: list,
):
    """
    Evaluate the cumulative effects of the network.

    Parameters:
        new_net (Network): The generated network.
        drug_targets_list (list): A list of drug targets.
        TFs_list (list): A list of transcription factors.

    Returns:
        DataFrame: A DataFrame containing the cumulative effects and paths.
        dict: A dictionary containing evaluation results with the following keys:
            - 'ref_TF_evaluation' (dict): Contains the evaluation of reference TFs with keys:
                - 'TFs_nodes_number' (int): Number of TF nodes in the network.
                - 'drugtarget_nodes_number' (int): Number of drug target nodes in the network.
                - 'source_drugtarget' (dict): Mapping of drug target UniProt IDs to the number of edges where they are the source.
            - 'path_number' (int): The total number of paths found in the network.
    """
    # Evaluate the reference TFs and drug targets
    ref_TF_evaluation, TF_uniprot, drug_targets_uniprot = evaluate_ref_TFs(
        new_net, TF_list, drug_targets_list
    )

    # Evaluate the cumulative effects
    cumulated_effect_df = evaluate_shortest_paths(
        new_net, drug_targets_uniprot, TF_uniprot
    )
    if not cumulated_effect_df.empty and "path" in cumulated_effect_df.columns:
        path_number = len(cumulated_effect_df["path"].tolist())
    else:
        print("Warning: 'path' column not found in cumulated_effect_df.")

    # Store evaluation results in a dictionary
    evaluation_results = {
        "ref_TF_evaluation": ref_TF_evaluation,
        "path_number": path_number,
    }
    return cumulated_effect_df, evaluation_results


# STEP 4: CONNECT STEPS AND EXECUTE PIPELINE
def main(
    TFs_file_path: str,
    drugID: str,
    drug_targets_file_path: str,
    signor_file_path: str,
    export_results: bool = False,  # Default is False
    output_path: str = None,
):
    """
    Main function to execute the pipeline for generating a drug target to TFs network using Neko.

    Requires:
        TFs_file_path (str): Path to the file containing the list of reference transcription factors.
        drugID (str): Drug ID for which to load targets ['PD', 'PI', '5Z'].
        drug_targets_file_path (str): Path to the file containing drug targets.
        signor_file_path (str): Path to the SIGNOR database file.
        export_results (bool, optional): Whether to export the results to files. Defaults to False.
        output_path (str): Path to save the output files. Required if export_results is True.

    Returns:
        tuple: A tuple containing:
            - network (Network): The generated network.
            - network_info (dict): Information about the network (e.g., number of nodes and edges).
            - cumulated_effect_df (DataFrame): A DataFrame containing the cumulative effects and paths.
            - evaluation_results (dict): A dictionary containing evaluation results (e.g., reference TF evaluation and path count).
    """
    # Validate parameters
    if export_results and not output_path:
        raise ValueError(
            "The 'output_path' parameter must be provided when 'export_results' is set to True."
        )

    # Load input data
    TF_list, drug_targets_list, resource_set = load_input_data(
        TFs_file_path, drugID, drug_targets_file_path, signor_file_path
    )

    # Generate network
    network, network_info = generate_network(drug_targets_list, resource_set, TF_list)

    # Evaluate cumulative effects
    cumulated_effect_df, evaluation_results = evaluate_cumulated_effects(
        network, drug_targets_list, TF_list
    )

    # Export results if specified
    if export_results and output_path:
        output_path = os.path.join(
            output_path, ""
        )  # Ensure output_path ends with a separator
        export_net_results(
            drugID,
            output_path,
            network,
            network_info,
            cumulated_effect_df,
            evaluation_results,
        )
    else:
        print(
            "Results not exported. To export results, set export_results=True and ensure output_path is provided."
        )

    return network, network_info, cumulated_effect_df, evaluation_results


# STEP 5: EXPORT NETWORK AND RESULTS
def export_net_results(
    drugID, output_path, network, network_info, cumulated_effect_df, evaluation_results
):
    """
    Export the generated network and results to files.

    Parameters:
        drugID (str): The ID of the drug for which the network was generated.
        output_path (str): The path to save the output files.
        network (Network): The generated network.
        network_info (dict): Information about the network (e.g., number of nodes and edges).
        cumulated_effect_df (DataFrame): A DataFrame containing the cumulative effects and paths.

    File Naming Convention:
        - Network file: {drugID}_network.sif
        - Nodes file: {drugID}_nodes.csv
        - Edges file: {drugID}_edges.csv
    """
    # Export network results to output path
    exporter = Exports(network)
    exporter.export_sif(os.path.join(output_path, f"{drugID}_network.sif"))
    print(f"Using output path: {output_path}")
    print(f"Saved Network SIF file: {drugID}_network.sif")

    # Export network results to output path
    if isinstance(cumulated_effect_df, pd.DataFrame) and not cumulated_effect_df.empty:
        cumulated_effect_df.to_csv(
            os.path.join(output_path, f"{drugID}_cumulated_effects.csv"), index=False
        )
        print(f"Saved cumulative effects: {drugID}_cumulated_effects.csv")
    else:
        print("Warning: cumulated_effect_df is empty or invalid. Skipping export.")

    if isinstance(network.nodes, pd.DataFrame) and not network.nodes.empty:
        network.nodes.to_csv(
            os.path.join(output_path, f"{drugID}_nodes.csv"), index=False
        )
        print(f"Saved nodes table: {drugID}_nodes.csv")
    if isinstance(network.edges, pd.DataFrame) and not network.edges.empty:
        network.edges.to_csv(
            os.path.join(output_path, f"{drugID}_edges.csv"), index=False
        )
        print(f"Saved edges table: {drugID}_edges.csv")
    else:
        print(
            "Warning: 'network.edges' or 'network.nodes' is not a valid DataFrame or is empty. Skipping export."
        )

    # Export the network_info and evaluation results dictionary to a CSV file
    if evaluation_results and isinstance(evaluation_results, dict):
        evaluation_results_df = pd.DataFrame([evaluation_results])
        evaluation_results_df.to_csv(
            os.path.join(output_path, f"{drugID}_evaluation_results.csv"), index=False
        )
        print(f"Saved evaluation results: {drugID}_evaluation_results.csv")
    else:
        print("Warning: evaluation_results is empty or malformed. Skipping export.")

    if network_info and isinstance(network_info, dict):
        # Convert the network_info dictionary to a DataFrame and export it
        network_info_df = pd.DataFrame([network_info])
        network_info_df.to_csv(
            os.path.join(output_path, f"{drugID}_network_info.csv"), index=False
        )
        print(f"Saved network info: {drugID}_network_info.csv")
    else:
        print("Warning: network_info is empty or malformed. Skipping export.")


# ////////////////////////////////////////////////////////////////////////////
# TEST EXAMPLE /////////////////////////////////////////////////////////
# TFs_file_path = 'TF_list.csv'  # Path to the file containing the list of transcription factors
# drugID = '5Z'  # Drug ID for which to load targets
# drug_targets_file_path = 'combined_drug_targets.csv'  # Path to the file containing drug targets
# signor_file_path = 'signor_filtered.tsv'  # Path to the SIGNOR database file

# test = main(
#     TFs_file_path=TFs_file_path,
#     drugID=drugID,
#     drug_targets_file_path=drug_targets_file_path,
#     signor_file_path=signor_file_path,
# )
# print(test[1])  # Print the generated network info
# print(test[3])  # Print the cumulative effects info
