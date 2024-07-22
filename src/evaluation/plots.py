#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on 9/19/23 at 17:09:25

@author: jalcibar
"""
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import uncertainty_toolbox as uct


def plot_history(history, save_fig_path):
    loss = history['loss']
    val_loss = history['val_loss']
    epochs = range(1, len(loss) + 1)
    # Plotting
    fig = plt.figure(figsize=(10, 6))
    plt.plot(epochs, loss, label='Training loss')
    plt.plot(epochs, val_loss, label='Validation loss')
    plt.title('Training and Validation Loss')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.legend()
    fig.savefig(f"{save_fig_path}/training_losses.png")
    plt.close(fig)


def plot_histories(histories, save_fig_path):
    for i, h in enumerate(histories):
        loss = h['loss']
        val_loss = h['val_loss']
        epochs = range(1, len(loss) + 1)
        # Plotting
        fig = plt.figure(figsize=(10, 6))
        plt.plot(epochs, loss, label='Training loss')
        plt.plot(epochs, val_loss, label='Validation loss')
        plt.title('Training and Validation Loss')
        plt.xlabel('Epochs')
        plt.ylabel('Loss')
        plt.legend()
        fig.savefig(f"{save_fig_path}/training_losses_{i}.png")
        plt.close(fig)


def uncertainty_pred_cap(df_pred, img_path):
    batt_name = df_pred['Battery'][0]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 7))
    pal = sns.color_palette()
    ax1.plot(df_pred["Cycle"], df_pred['Actual'], alpha=1, color=pal[1], label='Ground Truth')
    ax1.plot(df_pred["Cycle"], df_pred['Pred_mean'], lw=1, color=pal[7], label='Expected Value')
    ax1.fill_between(df_pred["Cycle"].to_numpy(), df_pred['Pred_mean'] - df_pred['Aleatoric'],
                     df_pred['Pred_mean'] + df_pred['Aleatoric'],
                     alpha=0.4,
                     zorder=3, color="lightsteelblue", label='Al.')
    ax1.set_ylabel("Capacity (Ah)", fontsize=16)
    ax1.legend(loc='best')
    ax1.set_title('Aleatoric', fontsize=20)
    ax1.tick_params(labelsize=12)
    ax2.plot(df_pred["Cycle"], df_pred['Actual'], alpha=1, color=pal[1], label='Ground Truth')
    ax2.plot(df_pred["Cycle"], df_pred['Pred_mean'], lw=1, color=pal[7], label='Expected Value')
    ax2.fill_between(df_pred["Cycle"].to_numpy(), df_pred['Pred_mean'] - df_pred['Epistemic'],
                     df_pred['Pred_mean'] + df_pred['Epistemic'],
                     alpha=0.3,
                     zorder=3, color=pal[4], label='Ep.')
    ax2.legend(loc='best')
    ax2.set_title('Epistemic', fontsize=20)
    ax2.tick_params(labelsize=12)
    # plt.show()
    # Save plot
    fig.savefig(f"{img_path}/Discharge_Cycle_{batt_name}_Uncer.png")
    plt.close(fig)


def prediction_distribution(yhat, mean, img_path):
    yhat_np = yhat.numpy()
    plot = sns.displot(yhat_np, kind="kde", fill=True)
    plot.set_axis_labels(x_var='Predicted Voltage', y_var='Density')
    plot.set_titles(title='Predicted Distribution')
    plt.axvline(mean, color="red")
    plt.savefig(f"{img_path}/pred_distribution.png")
    plt.close()


def total_uncertainty_cap(df_pred, img_path):
    batt_name = df_pred['Battery'][0]
    pal = sns.color_palette()
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.tick_params(labelsize=12)
    ax.set_ylabel("Capacity (Ah)", fontsize=16)
    ax.set_xlabel("Cycles", fontsize=16)
    plt.title(f'Degradation of Measured Capacity {batt_name}')
    plt.plot(df_pred["Cycle"], df_pred["Actual"], linestyle='-', color='black', linewidth=1.5, label='Ground Truth')
    plt.plot(df_pred["Cycle"], df_pred["Pred_mean"], linestyle='-', alpha=0.8, label='Expected Value')
    ax.fill_between(df_pred["Cycle"].to_numpy(),
                    df_pred['Pred_mean'] - df_pred['Total_Unc'],
                    df_pred['Pred_mean'] + df_pred['Total_Unc'],
                    color="blue", alpha=0.1, label='Total_Unc')
    # plt.plot(df_pred["Cycle"], df_pred['Pred_mean'] - df_pred['Total_Unc'], color='lightblue', linewidth=1.2)
    # plt.plot(df_pred["Cycle"], df_pred['Pred_mean'] + df_pred['Total_Unc'], color='lightblue', linewidth=1.2)
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    ax.legend(loc='best')
    plt.show()
    fig.savefig(f"{img_path}/Capacity_fade_{batt_name}_Total_Unc.png")
    # fig.savefig(f"{img_path}")
    plt.close(fig)


def metrics_image(df_metrics, results_path):
    cell_values = np.array([[round(x, 4) if isinstance(x, float) else x for x in row] for row in df_metrics.values])
    fig, ax = plt.subplots(figsize=(8, 10))  # Adjust the figsize as needed
    ax.axis('off')
    table = ax.table(cellText=cell_values, colLabels=df_metrics.columns, loc='center',
                     cellLoc='center')
    table.auto_set_font_size(False)
    table.set_fontsize(12)
    table.scale(1.2, 1.2)  # Adjust scaling as needed for table appearance
    # Save plot
    fig.savefig(f"{results_path}")
    plt.close(fig)


def model_cal_sharp(df_pred, results_path):
    # Set plot style
    # Assuming uct.viz.set_style() sets the desired style for both subplots
    uct.viz.set_style()
    uct.viz.update_rc('figure.dpi', 130)
    uct.viz.update_rc('text.usetex', False)

    # Create a figure with two subplots
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.7, 4.29))

    # Replace the following line with your actual calibration plot code
    uct.viz.plot_calibration(df_pred["Pred_mean"].values[::], df_pred["Total_Unc"].values[::],
                             df_pred["Actual"].values[::], ax=ax1)
    ax1.set_title('Model Calibration')

    # Replace the following line with your actual sharpness plot code
    uct.viz.plot_sharpness(df_pred["Total_Unc"].values[::], ax=ax2, n_subset=20)
    ax2.set_title('Model Sharpness')

    # Adjust layout and save the figure
    plt.tight_layout()
    plt.savefig(f"{results_path}/model_cal_sharp.png")
    plt.close(fig)
