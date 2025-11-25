from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
import numpy as np


def split_data(X_transformed_train: np.array,
               y_train: np.array,
               train_val_top_heads_val_top_params_seed):
    
    X_train_top_heads, X_val_top_heads, y_train_top_heads, y_val_top_heads = train_test_split(
        X_transformed_train,
        y_train,
        test_size=0.3,
        random_state=train_val_top_heads_val_top_params_seed
    )
    
    data = {
        "train_heads": {
            "X_train": X_train_top_heads,
            "X_val": X_val_top_heads,
            "y_train": y_train_top_heads,
            "y_val": y_val_top_heads
        }
    }
    return data
    
def get_top_n_heads_choice_by_delta(
    dataset,
    top_n_heads_max_n
):
    X_train = dataset["X_train"]
    X_val = dataset["X_val"]
    y_train = dataset["y_train"]
    y_val = dataset["y_val"]
    
    X_hallu = X_train[y_train == 1]
    X_g = X_train[y_train == 0]
    delta = X_hallu.mean(axis=0) - X_g.mean(axis=0)
    H = delta.argsort()[::-1]
    top_layer_heads_total = [(layer_head // 32, layer_head % 32) for layer_head in H[:top_n_heads_max_n]]
    
    n_opt = 1
    roc_auc_max = 0
    for n in range(1, top_n_heads_max_n + 1):
        X_val_ = X_val[:, H[:n]].mean(axis=1)
        roc_auc_ = roc_auc_score(y_val, X_val_)
        if roc_auc_ > roc_auc_max:
            roc_auc_max = roc_auc_
            n_opt = n
            
    top_layer_heads = [(layer_head // 32, layer_head % 32) for layer_head in H[:n_opt]]
    top_layer_heads_flatten_view =  H[:n_opt]
    roc_auc_on_train_heads_select = roc_auc_score(y_train, X_train[:, top_layer_heads_flatten_view].mean(axis=1))
    return top_layer_heads_total, top_layer_heads, top_layer_heads_flatten_view, roc_auc_max, roc_auc_on_train_heads_select

def get_top_n_heads_choice_by_roc_auc(
    dataset,
    top_n_heads_max_n
):
    X_train = dataset["X_train"]
    X_val = dataset["X_val"]
    y_train = dataset["y_train"]
    y_val = dataset["y_val"]
    
    roc_auc_scores_grid = []
    num_features = X_train.shape[1]
    for i in range(num_features):
        roc_auc_scores_grid.append(roc_auc_score(y_train, X_train[:, i]))
    roc_auc_scores_grid = np.array(roc_auc_scores_grid)
    
    H = roc_auc_scores_grid.argsort()[::-1]
    top_layer_heads_total = [(layer_head // 32, layer_head % 32) for layer_head in H[:top_n_heads_max_n]]
    n_opt = 1
    roc_auc_max = 0
    for n in range(1, top_n_heads_max_n + 1):
        X_val_ = X_val[:, H[:n]].mean(axis=1)
        roc_auc_ = roc_auc_score(y_val, X_val_)
        if roc_auc_ > roc_auc_max:
            roc_auc_max = roc_auc_
            n_opt = n
            
    top_layer_heads = [(layer_head // 32, layer_head % 32) for layer_head in H[:n_opt]]
    top_layer_heads_flatten_view =  H[:n_opt]
    roc_auc_on_train_heads_select = roc_auc_score(y_train, X_train[:, top_layer_heads_flatten_view].mean(axis=1))
    return top_layer_heads_total, top_layer_heads, top_layer_heads_flatten_view, roc_auc_max, roc_auc_on_train_heads_select


def final_evaluate(X_transformed, y, train_indices, test_indices, top_layer_heads_flatten_view):
    X = X_transformed[:, top_layer_heads_flatten_view].mean(axis=1)
    total_metrics = {}
    total_metrics["Total ROC-AUC train"] = roc_auc_score(y[train_indices], X[train_indices])
    total_metrics["Total ROC-AUC test"] = roc_auc_score(y[test_indices], X[test_indices])
    return total_metrics