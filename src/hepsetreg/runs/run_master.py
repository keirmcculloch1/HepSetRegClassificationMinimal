"""
Train or run inference for the system-level (ttbar_mass/pt/DR) classification
task -- combines train.py and inference.py into one script, in the same
style as run_slot_model.py / run_regression_ParT.py.

Usage:
    python -m hepsetreg.runs.run_classification --train --config configs/run_classification.yaml
    python -m hepsetreg.runs.run_classification --predict --config configs/run_classification.yaml
"""

import sys

from hepsetreg.config import check_args

# Checked here, before the heavy imports below, so a bad command line
# (missing --train/--predict or --config) fails in milliseconds rather than
# only being reported after paying the full torch/pytorch_lightning/... import cost.
if __name__ == "__main__":
    check_args("usage: python -m hepsetreg.runs.run_classification --train | --predict --config <path.yaml>")

import logging

import numpy as np
import awkward as ak
import pytorch_lightning as pl
import torch
from pytorch_lightning.loggers import TensorBoardLogger
from torch.utils.data import DataLoader

from hepsetreg.backbones.backbone import TransformerBackbone

from hepsetreg.backbones.head import EventRegressor, RegressionHead
from hepsetreg.backbones.head import EventClassifier, ClassificationHead
from hepsetreg.backbones.head import MultiDimensionalClassificationHead

from hepsetreg.config import load_config

from hepsetreg.datasets.EventDatasetBase import EventDataModule, EventDataset, _identity_collate, load_arrays
from hepsetreg.datasets.EventDatasetBase import ClassificationEventDataModule, ClassificationEventDataset
from hepsetreg.datasets.EventDatasetBase import MultiDimensionalClassificationEventDataModule, MultiDimensionalClassificationEventDataset
from hepsetreg.datasets.EventDatasetBase import ClusteringEventDataModule, ClusteringEventDataset

from hepsetreg.losses.shape_losses import SHAPE_LOSSES
from hepsetreg.training.lightning_module import EventRegressionModule
from hepsetreg.training.shape_module import ShapeRegressionModule
from hepsetreg.training.lightning_module import EventClassificationModule
from hepsetreg.training.lightning_module import MultiDimensionalEventClassificationModule
from hepsetreg.training.lightning_module import MultiDimensionalOLLEventClassificationModule
from hepsetreg.training.lightning_module import EventClusteringModule

import sklearn.metrics as metrics

import scipy.stats

import scipy.special

from sklearn.cluster import MiniBatchKMeans

import pickle

from hepsetreg.metrics import weighted_top_k_accuracy_sum, normalised_average_target_rank, ks_binned
from hepsetreg.binning import calculate_bin_edges, generate_token_map, unbin, frequencies

#Include binning parameters in model keys for predictions
MODEL_KEYS = ["model_type", "d_model", "nhead", "num_layers", "binning"]

def build_model(config):
    """Builds the model architecture from a config dict (see MODEL_KEYS and
    config["features"]). train() and predict() both call this with the same
    model settings, so a saved checkpoint's weights always match the model
    they're loaded into."""
    features = config["features"]
    backbone = TransformerBackbone(
        n_global_features=len(features["global"]),
        n_jet_features=len(features["jet"]),
        n_lepton_features=len(features["lepton"]),
        d_model=config["d_model"],
        nhead=config["nhead"],
        num_layers=config["num_layers"],
    )

    if config["model_type"] == "regression":
        head = RegressionHead(d_model=config["d_model"], output_dim=len(features["target"]))
        return EventRegressor(backbone, head)

    elif config["model_type"] == "classification":
        #Create a list of the number of classes for each feature
        #Eg. if you target ttbar_mass and ttbar_pt with 100 classes for each it would be (100,100)
        classes_per_feature = [config["binning"][target_feature]["num_bins"] for target_feature in features["target"]]

        head = ClassificationHead(d_model=config["d_model"], classes_per_feature=classes_per_feature)
        return EventClassifier(backbone, head)

    elif config["model_type"] == "multidimensional" or config["model_type"] == "multidimensional_oll":

        #Create a list of the number of classes for each feature
        #Eg. if you target ttbar_mass and ttbar_pt with 100 classes for each it would be (100,100)
        classes_per_feature = [config["binning"][target_feature]["num_bins"] for target_feature in features["target"]]

        head = MultiDimensionalClassificationHead(d_model=config["d_model"], classes_per_feature=classes_per_feature)
        return EventClassifier(backbone, head)

    elif config["model_type"] == "clustering":

        head = RegressionHead(d_model=config["d_model"], output_dim=config["n_clusters"])

        return EventRegressor(backbone, head)

    return None

def train(config):
    # Not a hyperparameter -- an environment setting. PyTorch defaults to
    # using every visible CPU core for every op, even tiny ones; on a
    # many-core shared machine that causes severe thread-oversubscription
    # overhead (measured ~20x slower elsewhere in this project for small
    # per-op work). Capping it avoids that regardless of model size.
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("medium")  # allows TF32 matmuls on Ampere+ GPUs

    #Calculate bin edges for each target feature
    features = config["features"]
    feature_bin_edges = [calculate_bin_edges(config,target_feature) for target_feature in features["target"]]

    #Create the model, compile it (if the config says to) and set up the learning rate scheduling
    model = build_model(config)
    if config["compile_model"]:
        model = torch.compile(model)
    # halve the learning rate when val_loss stops improving
    scheduler_fn = lambda optimizer: torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, factor=0.5, patience=config["lr_patience"],
    )

    if config["model_type"] == "regression":

        dm = EventDataModule(
            config["train_path"], config["val_path"], features=config["features"], batch_size=config["batch_size"],
        )

        if config["shape_metric"] is None:
            module = EventRegressionModule(
                model, learning_rate=config["learning_rate"], loss_kind="mse", scheduler_fn=scheduler_fn,
            )
        else:
            module = ShapeRegressionModule(
                model, shape_metric=config["shape_metric"], shape_weight=config["shape_weight"],
                learning_rate=config["learning_rate"], loss_kind="mse", scheduler_fn=scheduler_fn,
            )

    elif config["model_type"] == "classification":

        dm = ClassificationEventDataModule(
            config["train_path"], config["val_path"], features=config["features"], feature_bin_edges = feature_bin_edges, batch_size=config["batch_size"]
        )

        module = EventClassificationModule(
            model, learning_rate=config["learning_rate"], scheduler_fn=scheduler_fn,
        )

    #Check if the classification is on a multidimensional token or not
    elif config["model_type"] == "multidimensional" or config["model_type"] == "multidimensional_oll":

        #Mapping from bin indices to token value
        token_map = generate_token_map(config)

        dm = MultiDimensionalClassificationEventDataModule(
            config["train_path"], config["val_path"], features=config["features"], feature_bin_edges = feature_bin_edges, token_map = token_map, batch_size=config["batch_size"]
        )

        if config["model_type"] == "multidimensional_oll":

            module = MultiDimensionalOLLEventClassificationModule(
                model, learning_rate=config["learning_rate"], scheduler_fn=scheduler_fn, token_shape=token_map.shape, k=config["k_oll"]
            )

        else:

            module = MultiDimensionalEventClassificationModule(
                model, learning_rate=config["learning_rate"], scheduler_fn=scheduler_fn, token_shape=token_map.shape
            )

    elif config["model_type"] == "clustering":

        untrained_km = MiniBatchKMeans(n_clusters=config["n_clusters"], batch_size=config["batch_size"], n_init=3)

        dm = ClusteringEventDataModule(
            config["train_path"], config["val_path"], features=config["features"], feature_bin_edges = feature_bin_edges, batch_size=config["batch_size"],
            cluster_model = untrained_km, train_cluster = True,
        )

        module = EventClusteringModule(
            model, learning_rate=config["learning_rate"], scheduler_fn=scheduler_fn,
        )

    log_name = "event_" + config["model_type"]

    # stop once val_loss hasn't improved for early_stop_patience epochs, and
    # keep the best-val_loss checkpoint rather than the last one
    early_stop = pl.callbacks.EarlyStopping(monitor="val_loss", mode="min", patience=config["early_stop_patience"])
    best_checkpoint = pl.callbacks.ModelCheckpoint(monitor="val_loss", mode="min", save_top_k=1)

    # config["run_name"] names the run's folder (tb_logs/event_classification/<run_name>)
    # instead of the default auto-incrementing version_0, version_1, ...
    logger = TensorBoardLogger(save_dir="tb_logs", name=log_name, version=config.get("run_name"))
    logging.getLogger("torch.fx.experimental.symbolic_shapes").setLevel(logging.ERROR)
    trainer = pl.Trainer(
        max_epochs=config["max_epochs"], accelerator=config["accelerator"],
        logger=logger, precision="bf16-mixed", callbacks=[early_stop, best_checkpoint],
    )
    trainer.fit(module, datamodule=dm)

    # Save the z-score stats, max_jets, and model architecture alongside the
    # checkpoint: predict() needs all three to scale new data and rebuild
    # the model exactly the way this run did -- it can't guess or refit them.
    model_config = {key: config[key] for key in MODEL_KEYS}
    model_config["features"] = config["features"]

    if config["model_type"] == "clustering":
        model_config["n_clusters"] = config["n_clusters"]

    torch.save(
        {"stats": dm.stats, "max_jets": dm.train_dataset.max_jets, "model_config": model_config, "bin_edges" : feature_bin_edges},
        f"{logger.log_dir}/stats.pt",
    )
    print(f"done training. checkpoint + stats saved under {logger.log_dir}")

    #Save clustering model using pickle
    if config["model_type"] == "clustering":
        #Get kmeans from the training dataset object
        km = dm.train_dataset.km

        #Save kmeans to a file
        run_name = config.get("run_name")
        pickle.dump(km, open(run_name+"_cluster_model.pkl","wb"))

def predict(config):
    torch.set_num_threads(4)  # see the comment in train()

    checkpoint = torch.load(config["checkpoint"], map_location="cpu", weights_only=False)
    saved = torch.load(config["stats"], map_location="cpu")
    stats, max_jets, model_config, feature_bin_edges = saved["stats"], saved["max_jets"], saved["model_config"], saved["bin_edges"]

    model = build_model(model_config)

    target_features = model_config["features"]["target"]

    if config["model_type"] == "regression":

        module = EventRegressionModule(model)
        # if the checkpoint was saved from a torch.compile(model)-wrapped run,
        # its keys are prefixed "_orig_mod." -- strip it so they match this
        # plain, uncompiled model's keys.
        state_dict = {k.replace("._orig_mod.", "."): v for k, v in checkpoint["state_dict"].items()}
        module.load_state_dict(state_dict)

        target_features = model_config["features"]["target"]
        ds = EventDataset(config["data_path"], features=model_config["features"], stats=stats, max_jets=max_jets)
        loader = DataLoader(ds, batch_size=config["batch_size"], shuffle=False, collate_fn=_identity_collate)

        # Trainer.predict() puts the module in eval mode, disables gradients,
        # and moves both module and batches to the accelerator -- no manual
        # .eval()/.to(device)/no_grad()/per-batch transfer loop needed.
        trainer = pl.Trainer(accelerator=config["accelerator"], devices=1, logger=False)
        outputs = trainer.predict(module, dataloaders=loader)  # list of per-batch {"pred", "target"} dicts

        #Continuous target values (scaled)
        continuous_targets_scaled = torch.stack([torch.cat([out["target"][:,i] for out in outputs]) for i in range(len(target_features))])

        #Continuous predictions (scaled)
        continuous_preds_scaled = torch.stack([torch.cat([out["pred"][:,i] for out in outputs]) for i in range(len(target_features))])

        #Load stats to unscale continuous values
        t_mean, t_std = stats["target"]
        t_mean, t_std = torch.as_tensor(t_mean), torch.as_tensor(t_std)

        #Create unscaled tensors to fill
        continuous_targets = torch.empty(continuous_targets_scaled.shape)
        continuous_preds = torch.empty(continuous_targets_scaled.shape)

        #Calculate unscaled tensor values
        for i in range(len(t_mean)):
            continuous_targets[i] = continuous_targets_scaled[i] * (t_std[i] + 1e-8) + t_mean[i]
            continuous_preds[i] = continuous_preds_scaled[i] * (t_std[i] + 1e-8) + t_mean[i]

        #Bin the continuous values the same as the classification methods

        #All events as indicies
        indices = np.arange(len(continuous_targets[0]))

        #Iterate through each target feature's individual binning
        for i,bin_edges in enumerate(feature_bin_edges):

            #Filter out indices with values outside the binning range
            mask = ( (continuous_targets[i,indices] >= bin_edges[0]) & (continuous_targets[i,indices] < bin_edges[-1]) )
            indices = indices[mask]

        #Apply filter to both continuous arrays
        continuous_targets = continuous_targets[:,indices]
        continuous_preds = continuous_preds[:,indices]

        #Create a new arrays to hold the binned values
        binned_targets = torch.empty(continuous_targets.shape,dtype=int)
        binned_preds = torch.empty(continuous_preds.shape,dtype=int)

        #Bin the arrays according to the bin edges
        for i,bin_edges in enumerate(feature_bin_edges):
            binned_targets[i] = torch.bucketize(continuous_targets[i],torch.from_numpy(bin_edges),right=True)-1
            binned_preds[i] = torch.bucketize(continuous_preds[i],torch.from_numpy(bin_edges),right=True)-1

        #Any predictions outside the binning range are moved to the first/last bin
        for i,bin_edges in enumerate(feature_bin_edges):

            highest_bin = len(bin_edges)-2

            binned_preds[i][binned_preds[i] == -1] = 0
            binned_preds[i][binned_preds[i] == highest_bin+1] = highest_bin

    elif config["model_type"] == "classification":

        module = EventClassificationModule(model)
        # if the checkpoint was saved from a torch.compile(model)-wrapped run,
        # its keys are prefixed "_orig_mod." -- strip it so they match this
        # plain, uncompiled model's keys.
        state_dict = {k.replace("._orig_mod.", "."): v for k, v in checkpoint["state_dict"].items()}
        module.load_state_dict(state_dict)

        ds = ClassificationEventDataset(config["data_path"], features=model_config["features"], feature_bin_edges = feature_bin_edges, stats=stats, max_jets=max_jets)
        loader = DataLoader(ds, batch_size=config["batch_size"], shuffle=False, collate_fn=_identity_collate)

        # Trainer.predict() puts the module in eval mode, disables gradients,
        # and moves both module and batches to the accelerator -- no manual
        # .eval()/.to(device)/no_grad()/per-batch transfer loop needed.
        trainer = pl.Trainer(accelerator=config["accelerator"], devices=1, logger=False)
        outputs = trainer.predict(module, dataloaders=loader)  # list of per-batch {"pred", "target"} dicts

        #Binned target values
        binned_targets = [torch.cat([out["target"][i] for out in outputs]) for i in range(len(target_features))]

        #Prediction logits (values can be outside of 0-1 range, don't represent a probability yet)
        pred_logits = [torch.cat([out["pred"][i] for out in outputs]) for i in range(len(target_features))]

        #Bin prediction is highest value logit index
        binned_preds = torch.tensor([[torch.argmax(event, dim=-1) for event in feature] for feature in pred_logits])

        #Original continuous target values for peformance metrics
        continuous_targets = [ds.continuous_target_tensor[i] for i in range(len(target_features))]

        #Unbinned prediction values for comparison to continuous target values
        continuous_preds = torch.tensor([unbin(binned_preds[i],feature_bin_edges[i]) for i,feature in enumerate(target_features)])

    #Check if the classification is on a multidimensional token or not
    elif config["model_type"] == "multidimensional" or config["model_type"] == "multidimensional_oll":

        #Mapping from bin indices to token value
        token_map = generate_token_map(config)

        if config["model_type"] == "multidimensional_oll":
            module = MultiDimensionalOLLEventClassificationModule(model, token_shape=token_map.shape)
        else:
            module = MultiDimensionalEventClassificationModule(model, token_shape=token_map.shape)

        # if the checkpoint was saved from a torch.compile(model)-wrapped run,
        # its keys are prefixed "_orig_mod." -- strip it so they match this
        # plain, uncompiled model's keys.
        state_dict = {k.replace("._orig_mod.", "."): v for k, v in checkpoint["state_dict"].items()}
        module.load_state_dict(state_dict)

        ds = MultiDimensionalClassificationEventDataset(
            config["data_path"], features=model_config["features"], feature_bin_edges = feature_bin_edges, token_map = token_map, stats=stats, max_jets=max_jets)

        loader = DataLoader(ds, batch_size=config["batch_size"], shuffle=False, collate_fn=_identity_collate)

        # Trainer.predict() puts the module in eval mode, disables gradients,
        # and moves both module and batches to the accelerator -- no manual
        # .eval()/.to(device)/no_grad()/per-batch transfer loop needed.
        trainer = pl.Trainer(accelerator=config["accelerator"], devices=1, logger=False)
        outputs = trainer.predict(module, dataloaders=loader)  # list of per-batch {"pred", "target"} dicts

        #Read out the binned predictions feature by feature
        #predict_step returns the bin values instead of the token values unlike the other step functions for the multidimensional case
        binned_preds = [torch.cat([out["pred"][i] for out in outputs]) for i in range(len(target_features))]

        #The binned targets are stored in the dataset object to avoid converting to tokens and back for no reason
        binned_targets = ds.binned_target_tensor

        #Original continuous target values for peformance metrics
        continuous_targets = [ds.continuous_target_tensor[i] for i in range(len(target_features))]

        #Unbinned prediction values for comparison to continuous target values
        continuous_preds = torch.tensor([unbin(binned_preds[i],feature_bin_edges[i]) for i,feature in enumerate(target_features)])

    elif config["model_type"] == "clustering":

        #Load cluster model
        run_name = config.get("run_name")
        km = pickle.load(open(run_name+"_cluster_model.pkl","rb"))

        module = EventClusteringModule(model)

        # if the checkpoint was saved from a torch.compile(model)-wrapped run,
        # its keys are prefixed "_orig_mod." -- strip it so they match this
        # plain, uncompiled model's keys.
        state_dict = {k.replace("._orig_mod.", "."): v for k, v in checkpoint["state_dict"].items()}
        module.load_state_dict(state_dict)

        ds = ClusteringEventDataset(
            config["data_path"], features=model_config["features"], feature_bin_edges = feature_bin_edges, stats=stats, max_jets=max_jets,
            cluster_model=km)

        loader = DataLoader(ds, batch_size=config["batch_size"], shuffle=False, collate_fn=_identity_collate)

        # Trainer.predict() puts the module in eval mode, disables gradients,
        # and moves both module and batches to the accelerator -- no manual
        # .eval()/.to(device)/no_grad()/per-batch transfer loop needed.
        trainer = pl.Trainer(accelerator=config["accelerator"], devices=1, logger=False)
        outputs = trainer.predict(module, dataloaders=loader)  # list of per-batch {"pred", "target"} dicts

        #Prediction logits (values can be outside of 0-1 range, don't represent a probability yet)
        pred_logits = torch.cat([out["pred"] for out in outputs])

        #Cluster prediction is highest value logit index
        cluster_preds = torch.argmax(pred_logits, dim=-1)

        """#Read out the clustered predictions feature by feature
        cluster_preds = [torch.cat([out["pred"][i] for out in outputs]) for i in range(len(target_features))]"""

        #Clustered target values
        #cluster_targets = [torch.cat([out["target"][i] for out in outputs]) for i in range(len(target_features))]
        cluster_targets = ds.target_tensor

        #Original continuous target values for peformance metrics
        continuous_targets = torch.stack([ds.continuous_target_tensor[i] for i in range(len(target_features))])

        #Unclustered prediction values for comparison to continuous target values
        continuous_preds_scaled = torch.tensor(km.cluster_centers_[cluster_preds.cpu().numpy()]).T

        #Load stats to unscale continuous values
        t_mean, t_std = stats["target"]
        t_mean, t_std = torch.as_tensor(t_mean), torch.as_tensor(t_std)

        continuous_preds = torch.empty(continuous_preds_scaled.shape)

        #Calculate unscaled tensor values
        for i in range(len(t_mean)):
            continuous_preds[i] = continuous_preds_scaled[i] * (t_std[i] + 1e-8) + t_mean[i]

        #Bin the continuous values the same as the classification methods

        #All events as indicies
        indices = np.arange(len(continuous_targets[0]))

        #Iterate through each target feature's individual binning
        for i,bin_edges in enumerate(feature_bin_edges):

            #Filter out indices with values outside the binning range
            mask = ( (continuous_targets[i,indices] >= bin_edges[0]) & (continuous_targets[i,indices] < bin_edges[-1]) )
            indices = indices[mask]

        #Apply filter to both continuous arrays
        continuous_targets = continuous_targets[:,indices]
        continuous_preds = continuous_preds[:,indices]

        #Create a new arrays to hold the binned values
        binned_targets = torch.empty(continuous_targets.shape,dtype=int)
        binned_preds = torch.empty(continuous_preds.shape,dtype=int)

        #Bin the arrays according to the bin edges
        for i,bin_edges in enumerate(feature_bin_edges):
            binned_targets[i] = torch.bucketize(continuous_targets[i],torch.from_numpy(bin_edges),right=True)-1
            binned_preds[i] = torch.bucketize(continuous_preds[i],torch.from_numpy(bin_edges),right=True)-1

        #Any predictions outside the binning range are moved to the first/last bin
        for i,bin_edges in enumerate(feature_bin_edges):

            highest_bin = len(bin_edges)-2

            binned_preds[i][binned_preds[i] == -1] = 0
            binned_preds[i][binned_preds[i] == highest_bin+1] = highest_bin

    #Frequency with which each bin appears
    target_frequencies = [frequencies(binned_targets[i],config,feature) for i,feature in enumerate(target_features)]
    #Filter out zero frequency values to prevent divide by zero errors
    filter_zero_map = [feature_freq != 0 for feature_freq in target_frequencies]
    #Apply filter
    filtered_target_frequencies = [t_feature_freq[filter_zero_map[i]] for i,t_feature_freq in enumerate(target_frequencies)]

    #Frequency with which each bin appears
    pred_frequencies = [frequencies(binned_preds[i],config,feature) for i,feature in enumerate(target_features)]
    #Apply the same filter as the targets
    #The predictions can have zero frequency bins without divide by zero errors
    filtered_pred_frequencies = [p_feature_freq[filter_zero_map[i]] for i,p_feature_freq in enumerate(pred_frequencies)]

    #Different ways of expressing the target data depending on the metric
    target_datasets = {
        "binned" : binned_targets,
        "continuous" : continuous_targets,
        "frequencies" : target_frequencies,
        "filtered frequencies" : filtered_target_frequencies,
    }

    #Different ways of expressing the predictions depending on the metric
    prediction_datasets = {
        "binned" : binned_preds,
        "continuous" : continuous_preds,
        "frequencies" : pred_frequencies,
        "filtered frequencies" : filtered_pred_frequencies,
    }

    #List of metrics to calculate and save
    performance_metrics = [
        {"function" : lambda t, p : torch.mean(torch.abs(p - torch.tensor(t)),dim=0), "name" : "mean absolute error", "targets" : "continuous", "predictions" : "continuous","kwargs" : lambda i : {}},
        {"function" : metrics.accuracy_score, "name" : "accuracy", "targets" : "binned", "predictions" : "binned","kwargs" : lambda i : {}},
        {"function" : metrics.precision_score, "name" : "precision", "targets" : "binned", "predictions" : "binned", "kwargs" : lambda i : {"average" : "weighted"}},
        {"function" : metrics.recall_score, "name" : "recall", "targets" : "binned", "predictions" : "binned", "kwargs" : lambda i : {"average" : "weighted"}},
        {"function" : metrics.f1_score, "name" : "f1_score", "targets" : "binned", "predictions" : "binned", "kwargs" : lambda i : {"average" : "weighted"}},
        {"function" : lambda t, p : scipy.stats.chisquare(p,t).statistic/(len(t)-1), "name" : "reduced scipy_chi2", "targets" : "filtered frequencies", "predictions" : "filtered frequencies", "kwargs" : lambda i : {}},
        {"function" : ks_binned, "name" : "kolmogorov-smirnov", "targets" : "continuous", "predictions" : "frequencies", "kwargs" : lambda i : {"bin_edges" : feature_bin_edges[i]}},
        {"function" : lambda t, p : np.sum(scipy.special.kl_div(p,t)), "name" : "kullback-leibler", "targets" : "filtered frequencies", "predictions" : "filtered frequencies", "kwargs" : lambda i : {}},
        {"function" : scipy.stats.wasserstein_distance, "name" : "wasserstein distance", "targets" : "continuous", "predictions" : "continuous", "kwargs" : lambda i : {}},
        {"function" : metrics.r2_score, "name" : "r2_score", "targets" : "continuous", "predictions" : "continuous", "kwargs" : lambda i : {}},
    ]

    #Save performance metrics to a file instead of cluttering with too many print statements
    run_name = config.get("run_name")
    with open(run_name+"_metrics.txt","w") as writefile:
        writefile.write("Performance metrics:\n")

        #Seperate metrics for each feature
        for i,feature in enumerate(target_features):
            writefile.write(f"\t{feature}\n")

            for perf_metric in performance_metrics:

                score = perf_metric["function"](target_datasets[perf_metric["targets"]][i],prediction_datasets[perf_metric["predictions"]][i],**perf_metric["kwargs"](i))

                writefile.write(f"\t\t{perf_metric['name']}: {score:.4f}\n")

    # save predictions + targets to parquet, as two record groups -- e.g.
    # arr.targets.ttbar_mass, arr.predictions.ttbar_mass
    # .contiguous(): a column slice of a 2D tensor is a strided,
    # non-contiguous view, which pyarrow rejects with "ndarray is not contiguous"
    binned_target_fields = {name: ak.Array(binned_targets[i].contiguous().numpy()) for i, name in enumerate(target_features)}
    binned_pred_fields = {name: ak.Array(binned_preds[i].contiguous().numpy()) for i, name in enumerate(target_features)}
    continuous_target_fields = {name: ak.Array(continuous_targets[i].contiguous().numpy()) for i, name in enumerate(target_features)}
    continuous_pred_fields = {name: ak.Array(continuous_preds[i].contiguous().numpy()) for i, name in enumerate(target_features)}

    out = ak.zip({"binned_targets": ak.zip(binned_target_fields), "binned_predictions": ak.zip(binned_pred_fields),
        "continuous_targets": ak.zip(continuous_target_fields), "continuous_predictions": ak.zip(continuous_pred_fields)}, depth_limit=1)
    ak.to_parquet(out, config["output"])
    print(f"saved predictions to {config['output']}")


if __name__ == "__main__":
    if "--train" in sys.argv:
        train(load_config("train"))
    elif "--predict" in sys.argv:
        predict(load_config("predict"))
    else:
        print("usage: python -m hepsetreg.runs.run_classification --train | --predict --config <path.yaml>")
        sys.exit(1)
