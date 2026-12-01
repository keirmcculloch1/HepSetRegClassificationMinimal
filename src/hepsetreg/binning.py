#File for binning related functions to be imported into run_x.py

import numpy as np

from hepsetreg.datasets.EventDatasetBase import load_arrays

#Calculates the bin edges for a given target feature
def calculate_bin_edges(config,feature_name):

    #Load binning parameters
    binning_method = config["binning"][feature_name]["method"]
    leftmost_bin_edge = config["binning"][feature_name]["left_edge"]
    rightmost_bin_edge = config["binning"][feature_name]["right_edge"]
    number_of_bins = config["binning"][feature_name]["num_bins"]

    #Check the binning method
    if binning_method == "percentile":
        #Generate the percentiles according to the number of bins
        percentiles = np.linspace(0, 100, number_of_bins+1)

        #Load the target array to calculate the bin edges from the percentiles
        target_arr_features = config["features"].copy()
        target_arr_features["target"] = [feature_name]
        target_arr = (load_arrays(config["train_path"], target_arr_features))[3]

        #Filter the target array to only include values inside the bin edges
        edge_mask = ((target_arr >= leftmost_bin_edge) & (target_arr < rightmost_bin_edge))
        filtered_target_arr = target_arr[edge_mask]

        #Return percentile-based bins (each bin has (100/N_bins)% of the total events)
        return np.percentile(filtered_target_arr,percentiles)
    else:
        #Equally spaced bins
        return np.linspace(leftmost_bin_edge,rightmost_bin_edge,number_of_bins+1)

#Generate the N-dimensional array of token values where the indices correspond to the bin numbers of the features
def generate_token_map(config):

    #Array of the map dimensions
    map_dimensions = np.empty(0)

    #Loop through each target feature to get the number of bins
    for target_feature in config["features"]["target"]:

        #The number of bins is the size of a dimension
        map_dimensions = np.append(map_dimensions,config["binning"][target_feature]["num_bins"])

    #1 dimensional list of token values
    token_values = np.arange(np.prod(map_dimensions))

    #Reshape to match the map dimensions
    token_map = np.reshape(token_values,map_dimensions.astype(int))

    return token_map

def unbin(bins,bin_edges):

    return [(bin_edges[bin_val] + bin_edges[bin_val + 1]) / 2 for bin_val in bins]

def frequencies(bin_values,config,feature_name):

    number_of_bins = config["binning"][feature_name]["num_bins"]

    return np.bincount(bin_values,minlength=number_of_bins)