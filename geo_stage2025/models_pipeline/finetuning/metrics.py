import evaluate
import numpy as np


accuracy_metric = evaluate.load("accuracy")
f1_metric = evaluate.load("f1")
precision_metric = evaluate.load("precision")
recall_metric = evaluate.load("recall")


def compute_top_k_accuracy(predictions, references, k=5):
    top_k_preds = np.argsort(predictions, axis=1)[:, -k:]
    # top_k_preds contains, for each sequence (each row), the input_ids corresponding to the top-k highest predicted logits
    top_k_accuracy = np.mean([ref in top_k for ref, top_k in zip(references, top_k_preds)])
    # zip allows us to create a list of n tuples, where n = min(len(references), (top_k_preds))
    # and each tuple contains the i-th elements of references & top_k_preds for i = 1, ..., n
    return top_k_accuracy


def compute_top_k_f1(predictions, references, k=5):
    if not isinstance(predictions, np.ndarray):
        raise ValueError("Predictions must be a NumPy array.")
    if len(predictions) != len(references):
        raise ValueError("Predictions and references must have the same number of samples.")
    if k <= 0:
        raise ValueError("k must be a positive integer.")
    
    # Get indices of top-k predictions using argpartition for efficiency
    top_k_preds = np.argpartition(predictions, -k, axis=1)[:, -k:]
    # top_k_preds contains, for each row, the top-k labels with the highest predicted logit
    # -> for each row, the first column corresponds to the label with the k-st highest predicted logit,
    # the second column to the (k - 1)-st highest, ..., and the last column to the highest predicted logit.
    
    # Compute top-k F1 score
    f1_scores = []
    for ref, top_k in zip(references, top_k_preds):
        # ref : true label of the i-st row (sequence)
        # top_k : top-k predicted labels for the i-th row, sorted in ascending order of logits
        # Ensure ref is treated as a set of indices
        ref_set = set(ref) if isinstance(ref, (list, set, np.ndarray)) else {ref}
        top_k_set = set(top_k)
        
        if len(ref_set) == 0 and len(top_k_set) == 0:
            f1_scores.append(1.0)  # Perfect match when both are empty
        elif len(ref_set) == 0 or len(top_k_set) == 0:
            f1_scores.append(0.0)  # F1 is 0 if either is empty
        else:
            intersection = len(ref_set.intersection(top_k_set))
            f1 = 2 * intersection / (len(ref_set) + len(top_k_set))
            f1_scores.append(f1)
    
    top_k_f1 = np.mean(f1_scores)
    return top_k_f1


def compute_metrics(eval_pred):
    """Function called every 20 steps during training to compute various metrics on evaluation data

    Args:
        eval_pred (_type_): Model predictions

    Returns:
        _type_: Dictionnary containing the values of all computed metrics for a specific step
    """
    logits, labels = eval_pred
    # logits : each row corresponds to a sequence prediction and each column corresponds to logits for a specific label
    # the shape of this array is num_labels*batch_size
    # labels : the true label for each sequence
    predictions = np.argmax(logits, axis=-1)
    # index of the column with the maximum value for each row
    
    # Compute metrics
    accuracy = accuracy_metric.compute(predictions=predictions, references=labels)
    f1 = f1_metric.compute(predictions=predictions, references=labels, average="weighted")
    precision = precision_metric.compute(predictions=predictions, references=labels, average="weighted")
    recall = recall_metric.compute(predictions=predictions, references=labels, average="weighted")
    top_5_accuracy = compute_top_k_accuracy(logits, labels, k=5)
    top_5_f1 = compute_top_k_f1(logits, labels, k=5)
    
    # Return all metrics in a dictionary
    return {
        "accuracy": accuracy["accuracy"],
        "f1": f1["f1"],
        "precision": precision["precision"],
        "recall": recall["recall"],
        "top_5_accuracy": top_5_accuracy,
        "top_5_f1": top_5_f1,
    }