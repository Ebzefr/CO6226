import numpy as np

def calculate_confusion_matrix(y_true, y_pred, classes):
    n_classes = len(classes)
    matrix = np.zeros((n_classes, n_classes), dtype=int)
    
    # Map class names to indices
    class_to_index = {}
    for i, cls in enumerate(classes):
        class_to_index[cls] = i
    
    # Fill matrix
    for true_label, pred_label in zip(y_true, y_pred):
        true_idx = class_to_index[true_label]
        pred_idx = class_to_index[pred_label]
        matrix[true_idx][pred_idx] += 1
    
    return matrix


def calculate_metrics_per_class(y_true, y_pred, classes):
    metrics = {}
    
    for c in classes:
        # Calculate TP, FP, FN, TN
        tp = np.sum((y_true == c) & (y_pred == c))
        fp = np.sum((y_true != c) & (y_pred == c))
        fn = np.sum((y_true == c) & (y_pred != c))
        tn = np.sum((y_true != c) & (y_pred != c))
        
        # Calculate metrics
        if (tp + fp) > 0:
            precision = tp / (tp + fp)
        else:
            precision = 0
        
        if (tp + fn) > 0:
            recall = tp / (tp + fn)
        else:
            recall = 0
        
        if (precision + recall) > 0:
            f1_score = 2 * (precision * recall) / (precision + recall)
        else:
            f1_score = 0
        
        # Store results
        metrics[c] = {
            'precision': precision,
            'recall': recall,
            'f1_score': f1_score,
            'support': np.sum(y_true == c),
            'tp': tp,
            'fp': fp,
            'fn': fn,
            'tn': tn
        }
    
    return metrics


def print_classification_report(y_true, y_pred, classes):
    metrics = calculate_metrics_per_class(y_true, y_pred, classes)
    
    print(f"\n{'Class':<10} {'Precision':<12} {'Recall':<12} {'F1-Score':<12} {'Support'}")
    print("-" * 60)
    
    for c in classes:
        print(f"{c:<10} "
              f"{metrics[c]['precision']:<12.4f} "
              f"{metrics[c]['recall']:<12.4f} "
              f"{metrics[c]['f1_score']:<12.4f} "
              f"{metrics[c]['support']}")
    
    # Macro average
    macro_precision = np.mean([metrics[c]['precision'] for c in classes])
    macro_recall = np.mean([metrics[c]['recall'] for c in classes])
    macro_f1 = np.mean([metrics[c]['f1_score'] for c in classes])
    
    print("\nMacro-average:")
    print(f"{'Macro':<10} {macro_precision:<12.4f} {macro_recall:<12.4f} {macro_f1:<12.4f}")
    
    # Weighted average
    total_support = sum([metrics[c]['support'] for c in classes])
    weighted_precision = sum([metrics[c]['precision'] * metrics[c]['support'] for c in classes]) / total_support
    weighted_recall = sum([metrics[c]['recall'] * metrics[c]['support'] for c in classes]) / total_support
    weighted_f1 = sum([metrics[c]['f1_score'] * metrics[c]['support'] for c in classes]) / total_support
    
    print(f"{'Weighted':<10} {weighted_precision:<12.4f} {weighted_recall:<12.4f} {weighted_f1:<12.4f}")