#File for custom metrics to be imported into run_x.py

import numpy as np
import torch

import sklearn.metrics as metrics

import scipy.stats

#Sum of top-k accuracy scores with each contribution weighted by k
#Eg. for top-1 accuracy of 0.1 and top-2 accuracy of 0.22 the total would be 0.1+(0.12/2)=0.16
def weighted_top_k_accuracy_sum(targets,prediction_logits):

    #Total number of classes
    num_classes = len(prediction_logits[0])

    #Prevent issues when one of the classes doesn't appear
    labels = np.arange(num_classes)

    #Final output for this function, weighted sum of contributions
    total_accuracy_score = 0

    #Used to calculate differences
    previous_accuracy_score = 0

    #Loop from 1 to the number of classes
    for i in range(1,num_classes+1):

        #Calculate top-i accuracy
        current_accuracy_score = metrics.top_k_accuracy_score(targets,prediction_logits,labels=labels,k=i)

        #Calculate contribution (difference)
        accuracy_difference = current_accuracy_score - previous_accuracy_score

        #Add weighted contribution
        total_accuracy_score += current_accuracy_score/i

        #Update previous accuracy score
        previous_accuracy_score = current_accuracy_score

    return total_accuracy_score

#Average rank of the target amongst the prediction logits
#Divided by the number of classes
def normalised_average_target_rank(targets,prediction_logits):

    #Total number of classes
    num_classes = len(prediction_logits[0])

    #Unsqueeze turns targets from shape N_events to N_events x 1
    #Gather gets the logit corresponding to the true target
    #Resulting in an N_events x 1 array of the logit value of the target classes
    target_logits = torch.gather(prediction_logits, 1, targets.unsqueeze(1))

    #Pytorch broadcasts target_logits from N_events x 1 to N_events x N_classes, filling each row with the same value
    #The number of prediction logits greater than the logit corresponding to the target gives the ranking of the target
    #Eg. if 2 logits are larger than the target logit then the target is ranked #3 (hence the +1)
    ranks = (prediction_logits > target_logits).sum(dim=1) + 1

    #Take average of the ranks of the targets
    mean_rank = ranks.float().mean()

    #Divide by the number of classes
    return mean_rank / num_classes

#Kolmogorov-Smirnov (KS) metric
#Takes bin frequencies and equally spreads the number of values inside a bin across that bin to produce the CDF
#Calculates the KS based off of this "continuous" CDF with the true continuous targets
def ks_binned(continuous_targets, pred_frequencies, bin_edges):

    #Normalise cumulative sum and add a 0 value to the beginning
    cdf_vals = np.concatenate([[0.0], np.cumsum(pred_frequencies) / np.sum(pred_frequencies)])

    #Create the CDF by interpolating the frequencies across the bins
    cdf = lambda x: np.interp(x, bin_edges, cdf_vals)

    #Calculate KS metric from the observations (targets) against the CDF (predictions)
    res = scipy.stats.ks_1samp(continuous_targets, cdf)

    return res.statistic