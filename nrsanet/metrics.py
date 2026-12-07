import numpy as np


class Confusion:
    def __init__(self, classes):
        self.matrix = np.zeros((classes, classes), np.int64)

    def update(self, prediction, target):
        prediction, target = np.asarray(prediction), np.asarray(target)
        if prediction.shape != target.shape:
            raise ValueError("Prediction and target shapes differ")
        classes = self.matrix.shape[0]
        valid = target != 255
        if not np.isin(target[valid], np.arange(classes)).all() or not np.isin(prediction[valid], np.arange(classes)).all():
            raise ValueError("Invalid class IDs in confusion matrix inputs")
        self.matrix += np.bincount((target[valid]*classes+prediction[valid]).ravel(), minlength=classes**2).reshape(classes, classes)

    def results(self):
        matrix = self.matrix
        true, predicted, diagonal = matrix.sum(1), matrix.sum(0), np.diag(matrix)
        def ratios(numerator, denominator):
            return [float(n/d) if d else None for n, d in zip(numerator, denominator)]
        iou = ratios(diagonal, true+predicted-diagonal)
        f1 = ratios(2*diagonal, true+predicted)
        average = lambda values: float(np.mean([v for v in values if v is not None])) if any(v is not None for v in values) else None
        return {"OA": float(diagonal.sum()/matrix.sum()) if matrix.sum() else None, "mIoU": average(iou),
                "macro_F1": average(f1), "IoU": iou, "F1": f1, "support": true.tolist(), "confusion": matrix.tolist()}
