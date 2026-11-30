import json
import os

import matplotlib.pyplot as plt
import pandas as pd


def plot_histograms(data_set, postfix, source_path):
    for col in data_set.columns:
        fig = data_set.plot(y=col, kind="hist").get_figure()
        fig.savefig(os.path.join(source_path, f"{col}_{postfix}.png"))
        plt.close(fig)


def main(
    type="LES",
    Heat_Exchanger_type="Heat Exchanger 1",
    High_Fedility_type="LES",
    Reynolds_Number="2243",
    cutoffs=None,
    input_feature_list=None,
    k_threshold=0.1,
    data_breakdown_cutoff=True,
    root_path="./Data",
):
    if cutoffs is None:
        cutoffs = {"I_1": 0.95, "I_2": 0.95}
    if input_feature_list is None:
        input_feature_list = ["V_R", "R_T"]
    arguments = locals()

    # Step 0 - Set Paths
    source_path = os.path.join(
        root_path,
        Heat_Exchanger_type,
        High_Fedility_type,
        Reynolds_Number,
        "preprocessed",
    )
    with open(os.path.join(source_path, "data_filtering_arguments.json"), "w") as fp:
        json.dump(arguments, fp)

    print("The K threshold is: ", k_threshold)

    # Step 1 - Load data
    input_features_path = os.path.join(source_path, "Neural_Network_data.csv")
    data_set = pd.read_csv(input_features_path)
    data_set = data_set.drop(columns="Unnamed: 0")
    input_feature_names = ["I_1", "I_2", "V_R", "R_T", "T_I"]
    print("The shape before filtering: ", data_set.shape)

    # Step 2 - Turbulent Kinetic Energy Filtering
    print("Shape before k filtering: ", data_set.shape)
    k_max = data_set["k"].max()
    k_min = data_set["k"].min()
    data_set["k"] = (data_set["k"] - k_min) / (k_max - k_min)
    data_set = data_set[data_set["k"] > k_threshold]
    data_set = data_set.reset_index(drop=True)
    data_set["k"] = (data_set["k"] * (k_max - k_min)) + k_min
    print("Shape after k filtering: ", data_set.shape)

    # Step 3 - Prefiltering histograms
    plot_histograms(data_set, "prefilter", source_path)

    # Step 4 - Filtering Tails of distributions
    print("Shape before filtering: ", data_set.shape)
    quantiles = pd.Series({key: data_set[key].quantile(cutoff) for key, cutoff in cutoffs.items()})
    data_set = data_set[~(data_set[cutoffs.keys()] > (quantiles)).any(axis=1)]
    print("Shape after filtering: ", data_set.shape)

    # Step 5 - Postfiltering histograms of all features
    plot_histograms(data_set, "postfilter", source_path)

    # Step 6 - Normalise input features
    for name in input_feature_names:
        col_max = data_set[name].max()
        col_min = data_set[name].min()
        data_set[name] = (data_set[name] - col_min) / (col_max - col_min)

    # Step 6 - Shuflle data
    shuffle_data = data_set.sample(frac=1)
    data_set = data_set.reindex(shuffle_data.index)

    # Step 7 - Remove unused data
    labels_to_drop = ["V_ij3", "V_ij6", "V_ij7", "ReTotMean3", "ReTotMean6", "ReTotMean7"]
    data_set = data_set.drop(columns=labels_to_drop)

    # Step 8 - Create sub-datasets

    data_breakdown = [0.05, 0.2, 0.5, 1]

    for num in data_breakdown:
        dataset_size = int((data_set.shape[0]) * num)
        data_ = data_set[0:dataset_size]
        directory = os.path.join(source_path, f"{int(num * 100)}%_Data")
        if not os.path.exists(directory):
            os.makedirs(directory)
        data_file = os.path.join(directory, "data_set.csv")
        data_.to_csv(data_file)


if __name__ == "__main__":
    main()
