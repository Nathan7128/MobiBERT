"""

"""

# --------------------------------------------------------- LIBRARY IMPORTS -----------------------------------------------------------------------------------------------------------------------

# External libraries

from abc import abstractmethod, ABC

from transformers.trainer_utils import EvalPrediction

import evaluate

import numpy as np

# --------------------------------------------------------- VARIABLE DEFINITIONS -----------------------------------------------------------------------------------------------------------------------

accuracy_metric = evaluate.load("accuracy")
f1_metric = evaluate.load("f1")
precision_metric = evaluate.load("precision")
recall_metric = evaluate.load("recall")

# --------------------------------------------------------- CLASS IMPLEMENTATIONS -----------------------------------------------------------------------------------------------------------------------

class TrajMetric(ABC) :
    def __init__(self, metric_name : str):
        self._name = metric_name


    def get_name(self) :
        return self._name


    @abstractmethod
    def compute(self, eval_pred : EvalPrediction) :
        pass



class TrajAccuracy(TrajMetric):
    def __init__(self):
        super().__init__("Accuracy")


    def compute(self, eval_pred : EvalPrediction) :
        logits_pred, labels = eval_pred
        predictions = np.argmax(logits_pred, axis = -1)
        return accuracy_metric.compute(predictions = predictions, references = labels)["accuracy"]
    


class TrajF1(TrajMetric):
    def __init__(self):
        super().__init__("F1")

    
    def compute(self, eval_pred : EvalPrediction) :
        logits_pred, labels = eval_pred
        predictions = np.argmax(logits_pred, axis = -1)
        return f1_metric.compute(predictions = predictions, references = labels, average = "weighted")["f1"]
    


class TrajPrecision(TrajMetric):
    def __init__(self):
        super().__init__("Precision")

    
    def compute(self, eval_pred : EvalPrediction) :
        logits_pred, labels = eval_pred
        predictions = np.argmax(logits_pred, axis = -1)
        return precision_metric.compute(predictions = predictions, references = labels, average = "weighted")["precision"]
    


class TrajRecall(TrajMetric):
    def __init__(self):
        super().__init__("Recall")

    
    def compute(self, eval_pred : EvalPrediction) :
        logits_pred, labels = eval_pred
        predictions = np.argmax(logits_pred, axis = -1)
        return recall_metric.compute(predictions = predictions, references = labels, average = "weighted")["recall"]
    


class TrajTop_K_Accuracy(TrajMetric):
    def __init__(self, top_k_length = 5):
        super().__init__(f"Top_{top_k_length}_Accuracy")
        self._top_k_length = top_k_length

    
    def compute(self, eval_pred : EvalPrediction) :
        logits_pred, labels = eval_pred
        predictions = np.argmax(logits_pred, axis = -1)
        top_k_length = self._top_k_length
        # top_k_preds contains, for each sequence (each row), the input_ids corresponding to the top-k highest predicted logits
        top_k_preds = np.argsort(predictions, axis=1)[:, -top_k_length:]
        # zip allows us to create a list of n tuples, where n = min(len(references), (top_k_preds))
        # and each tuple contains the i-th elements of references & top_k_preds for i = 1, ..., n
        top_k_accuracy = np.mean([ref in top_k for ref, top_k in zip(labels, top_k_preds)])
        return top_k_accuracy



class TrajTop_K_F1(TrajMetric):
    def __init__(self, top_k_length = 5):
        super().__init__(f"Top_{top_k_length}_F1")
        self._top_k_length = top_k_length

    
    def compute(self, eval_pred : EvalPrediction) :
        logits_pred, labels = eval_pred
        predictions = np.argmax(logits_pred, axis = -1)
        top_k_length = self._top_k_length
        # Get indices of top-k predictions using argpartition for efficiency
        top_k_preds = np.argpartition(predictions, -top_k_length, axis=1)[:, -top_k_length:]
        # top_k_preds contains, for each row, the top-k labels with the highest predicted logit
        # -> for each row, the first column corresponds to the label with the k-st highest predicted logit,
        # the second column to the (k - 1)-st highest, ..., and the last column to the highest predicted logit.
        
        # Compute top-k F1 score
        f1_scores = []
        for ref, top_k in zip(labels, top_k_preds):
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