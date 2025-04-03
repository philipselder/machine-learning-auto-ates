import logging
import json
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import roc_curve, roc_auc_score, precision_score, recall_score, f1_score, confusion_matrix, ConfusionMatrixDisplay, accuracy_score, precision_recall_curve, average_precision_score

# Function that logs all the configurable parameters to a file in a structured format.
def log_parameters(parameter_values_log_file_path, parameters):

    try:
        with open(parameter_values_log_file_path, 'w') as log_file:
            log_file.write("Configurable Parameters:\n")
            log_file.write(json.dumps(parameters, indent=4))
        logging.info(f"Parameters successfully logged to {parameter_values_log_file_path}")
    except Exception as e:
        logging.info(f"Failed to log parameters: {e}")

# Function to do the calculation and plotting of a few statistics on the test set
def calculate_and_plot_test_set_statistics(labels_test_set,
                                            test_set_predictions,
                                            test_set_predictions_probabilities,
                                            confusion_matrix_path,
                                            precision_recall_curve_path,
                                            precision_recall_f1score_bar_plot_path):
    # Print accuracy score
    logging.info("Random Forest: Accuracy Score combined for all classes (as a decimal)" + str(accuracy_score(labels_test_set, test_set_predictions)))

    #################################################################################################################
    # Calculate the area under the ROC curve
    rf_auc = roc_auc_score(labels_test_set, test_set_predictions_probabilities, multi_class='ovr')
    logging.info('Area Under the Receiver Operating Characteristic (ROC) Curve = %.3f' % (rf_auc))
    
    #################################################################################################################
    # Precision, Recall, F1 Score (per class)
    precision = precision_score(labels_test_set, test_set_predictions, average=None)
    recall = recall_score(labels_test_set, test_set_predictions, average=None)
    f1 = f1_score(labels_test_set, test_set_predictions, average=None)
    for idx, class_label in enumerate([1, 2, 3, 4]):
        logging.info(f"Class {class_label} - Precision: {precision[idx]:.3f}, Recall: {recall[idx]:.3f}, F1: {f1[idx]:.3f}")

    ##################################################################################################################
    # Confusion Matrix
    class_labels = ["Simple", "Challenging", "Complex", "Extreme"]
    conf_matrix = confusion_matrix(labels_test_set, test_set_predictions)
    logging.info("Confusion Matrix:\n" + str(conf_matrix))
    fig, ax = plt.subplots(figsize=(8, 6))
    disp = ConfusionMatrixDisplay(confusion_matrix=conf_matrix, display_labels=class_labels)
    disp.plot(cmap="Blues", ax=ax, colorbar=False)  # Disable colorbar
    plt.title("Confusion Matrix")
    plt.savefig(confusion_matrix_path)

    ##################################################################################################################
    # Plot the precision-recall curve
    class_labels = ["Simple", "Challenging", "Complex", "Extreme"]
    class_colors = ["#457428", "#f8f11a", "#dc1010", "#b244ce"]

    average_pr_auc = []

    # Plot the precision-recall curve
    plt.figure(figsize=(8, 6))
    for i, (class_label, color) in enumerate(zip(class_labels, class_colors)):
        # Compute precision-recall values
        precision_, recall_, _ = precision_recall_curve(labels_test_set == (i + 1), test_set_predictions_probabilities[:, i])
        
        # Compute AUC-PR for this class
        auc_pr = average_precision_score(labels_test_set == (i + 1), test_set_predictions_probabilities[:, i])
        average_pr_auc.append(auc_pr)
        
        # Plot class-specific PR curve
        plt.plot(recall_, precision_, lw=2, label=f'{class_label} (AUC = {auc_pr:.2f})', color=color)

    # Compute the overall average AUC-PR
    mean_auc_pr = np.mean(average_pr_auc)

    # Add the average AUC-PR to the plot
    plt.text(0.7, 0.1, f'Average AUC: {mean_auc_pr:.2f}', fontsize=12, bbox=dict(facecolor='white', alpha=0.7), ha='center')

    # Formatting
    plt.xlabel('Recall')
    plt.ylabel('Precision')
    plt.title('Precision-Recall Curve')
    legend = plt.legend(title="ATES class", loc='best')
    plt.setp(legend.get_title(), fontsize=12)  # Set legend title font size
    plt.grid(True)

    # Save the plot
    plt.savefig(precision_recall_curve_path)

    # Make a bar graph of the precision, recall, and F1 score for each class
    class_labels = ['Simple', 'Challenging', 'Complex', 'Extreme']
    x = np.arange(len(class_labels))  # label locations
    width = 0.2  # width of the bars
    fig, ax = plt.subplots(figsize=(10,7))
    ax.bar(x - width, precision, width, label='Precision', color='skyblue')
    ax.bar(x, recall, width, label='Recall', color='lightgreen')
    ax.bar(x + width, f1, width, label='F1 Score', color='salmon')

    ax.set_xlabel('Class')
    ax.set_ylabel('Score')
    ax.set_title('Precision, Recall, and F1 Score per Class')
    ax.set_xticks(x)
    ax.set_xticklabels(class_labels)
    ax.legend()

    plt.tight_layout()
    plt.savefig(precision_recall_f1score_bar_plot_path)