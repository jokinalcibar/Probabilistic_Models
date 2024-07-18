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
from tqdm import tqdm


def training_loss(losses, save_fig_path):
    # save training and validation loss
    fig, ax1 = plt.subplots(1, 1, figsize=(12, 8), sharey="all")
    sns.lineplot(x='epoch', y='value', hue='phase', data=losses, errorbar='sd', ax=ax1, lw=3)
    ax1.legend(loc='best')
    ax1.set_title('Losses', fontsize=16)
    ax1.tick_params(labelsize=12)
    # ax1.set_ylim((-2., 5))
    fig.savefig(f"{save_fig_path}/training_losses.png")
    plt.close(fig)


def training_loss_keras(tr_losses, val_losses, save_fig_path):
    # save training and validation loss
    fig = plt.figure(figsize=(12, 8))
    plt.plot(tr_losses)
    plt.plot(val_losses)
    plt.tick_params(labelsize=12)
    plt.legend()
    fig.savefig(f"{save_fig_path}/training_losses.png")
    plt.close(fig)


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


def uncertainty_pred(df_pred, img_path):
    for log in tqdm(df_pred['id'].unique()):
        df = df_pred[df_pred['id'] == log]
        df.reset_index(inplace=True, drop=True)
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 7))
        pal = sns.color_palette()
        ax1.plot(df['Actual'], alpha=1, color=pal[1], label='Orig.')
        ax1.plot(df['Pred_mean'], label='Fit', lw=1, color=pal[7])
        ax1.fill_between(np.arange(df.shape[0]), df['Pred_mean'] - df['Aleatoric'], df['Pred_mean'] + df['Aleatoric'],
                         alpha=0.4,
                         zorder=3, color="lightsteelblue", label='Al.')
        ax1.set_ylabel("Discharge Voltage Error.", fontsize=16)
        ax1.legend(loc='best')
        ax1.set_title('Aleatoric', fontsize=20)
        ax1.tick_params(labelsize=12)
        ax2.plot(df['Actual'], alpha=1, color=pal[1], label='Orig.')
        ax2.plot(df['Pred_mean'], label='Fit', lw=1, color=pal[7])
        ax2.fill_between(np.arange(df.shape[0]), df['Pred_mean'] - df['Epistemic'], df['Pred_mean'] + df['Epistemic'],
                         alpha=0.3,
                         zorder=3, color=pal[4], label='Ep.')
        ax2.legend(loc='best')
        ax2.set_title('Epistemic', fontsize=20)
        ax2.tick_params(labelsize=12)
        # Save plot
        fig.savefig(f"{img_path}/Flight_{log}_Uncer.png")
        plt.close(fig)


def uncertainty_pred_cap(df_pred, img_path):
    for cycle in tqdm(df_pred['Cycle'].unique()):
        df = df_pred[df_pred['Cycle'] == cycle]
        df.reset_index(inplace=True, drop=True)
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 7))
        pal = sns.color_palette()
        ax1.plot(df['Actual'], alpha=1, color=pal[1], label='Orig.')
        ax1.plot(df['Pred_mean'], label='Fit', lw=1, color=pal[7])
        ax1.fill_between(np.arange(df.shape[0]), df['Pred_mean'] - df['Aleatoric'], df['Pred_mean'] + df['Aleatoric'],
                         alpha=0.4,
                         zorder=3, color="lightsteelblue", label='Al.')
        ax1.set_ylabel("Capacity (AH).", fontsize=16)
        ax1.legend(loc='best')
        ax1.set_title('Aleatoric', fontsize=20)
        ax1.tick_params(labelsize=12)
        ax2.plot(df['Actual'], alpha=1, color=pal[1], label='Orig.')
        ax2.plot(df['Pred_mean'], label='Fit', lw=1, color=pal[7])
        ax2.fill_between(np.arange(df.shape[0]), df['Pred_mean'] - df['Epistemic'], df['Pred_mean'] + df['Epistemic'],
                         alpha=0.3,
                         zorder=3, color=pal[4], label='Ep.')
        ax2.legend(loc='best')
        ax2.set_title('Epistemic', fontsize=20)
        ax2.tick_params(labelsize=12)
        # Save plot
        fig.savefig(f"{img_path}/Discharge_Cycle_{cycle}_Uncer.png")
        plt.close(fig)


def uncertainty_pred_cap1(df_pred, img_path):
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
    ax2.plot(df_pred["Cycle"], df_pred['Actual'], alpha=1, color=pal[1], label='Orig.')
    ax2.plot(df_pred["Cycle"], df_pred['Pred_mean'], label='Fit', lw=1, color=pal[7])
    ax2.fill_between(df_pred["Cycle"].to_numpy(), df_pred['Pred_mean'] - df_pred['Epistemic'],
                     df_pred['Pred_mean'] + df_pred['Epistemic'],
                     alpha=0.3,
                     zorder=3, color=pal[4], label='Ep.')
    ax2.legend(loc='best')
    ax2.set_title('Epistemic', fontsize=20)
    ax2.tick_params(labelsize=12)
    plt.show()
    # Save plot
    fig.savefig(f"{img_path}/Discharge_Cycle_{batt_name}_Uncer.png")
    plt.close(fig)


def uncertainty_pred_soc(df_pred, img_path):
    for log in tqdm(df_pred['id'].unique()):
        df = df_pred[df_pred['id'] == log]
        df.reset_index(inplace=True, drop=True)
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 7))
        pal = sns.color_palette()
        ax1.plot(df['Actual'], alpha=1, color=pal[1], label='Orig.')
        ax1.plot(df['Pred_mean'], label='Fit', lw=1, color=pal[7])
        ax1.fill_between(np.arange(df.shape[0]), df['Pred_mean'] - df['Aleatoric'], df['Pred_mean'] + df['Aleatoric'],
                         alpha=0.4,
                         zorder=3, color="lightsteelblue", label='Al.')
        ax1.set_ylabel("State of Charge (%)", fontsize=16)
        ax1.legend(loc='best')
        ax1.set_title('Aleatoric', fontsize=20)
        ax1.tick_params(labelsize=12)
        ax2.plot(df['Actual'], alpha=1, color=pal[1], label='Orig.')
        ax2.plot(df['Pred_mean'], label='Fit', lw=1, color=pal[7])
        ax2.fill_between(np.arange(df.shape[0]), df['Pred_mean'] - df['Epistemic'], df['Pred_mean'] + df['Epistemic'],
                         alpha=0.3,
                         zorder=3, color=pal[4], label='Ep.')
        ax2.legend(loc='best')
        ax2.set_title('Epistemic', fontsize=20)
        ax2.tick_params(labelsize=12)
        # Save plot
        fig.savefig(f"{img_path}/Flight_{log}_Uncer.png")
        plt.close(fig)


# save distribution for one test example
def distribution_kde(df_pred, img_path):
    plt.figure()
    sns.kdeplot(df_pred.iloc[0, 4:], fill=True, color="#FF5733")
    plt.axvline(df_pred["Pred_mean"][0], color="red")
    plt.savefig(f"{img_path}/distribution.png")
    plt.close()


def posterior_dist(distribution, img_path):
    plt.figure()
    sns.kdeplot(distribution.sample, fill=True)
    plt.savefig(f"{img_path}/posterior.png")
    plt.close()


def prediction_distribution(yhat, mean, img_path):
    yhat_np = yhat.numpy()
    plot = sns.displot(yhat_np, kind="kde", fill=True)
    plot.set_axis_labels(x_var='Predicted Voltage', y_var='Density')
    plot.set_titles(title='Predicted Distribution')
    plt.axvline(mean, color="red")
    plt.savefig(f"{img_path}/pred_distribution.png")
    plt.close()


def total_uncertainty(df_pred, img_path):
    for log in tqdm(df_pred['id'].unique()):
        df = df_pred[df_pred['id'] == log]
        df.reset_index(inplace=True, drop=True)
        pal = sns.color_palette()
        total_unc = (df['Epistemic'] ** 2 + df['Aleatoric'] ** 2) ** 0.5  # total uncertainty
        fig, ax1 = plt.subplots(1, 1, figsize=(12, 8), dpi=300)
        plt.style.use('default')
        ax1.plot(df['Actual'], color="blue", markersize=2, alpha=1, label='Actual')
        ax1.fill_between(np.arange(df.shape[0]), df['Pred_mean'] + df['Aleatoric'], df['Pred_mean'] + total_unc,
                         color="lightsteelblue", alpha=0.3, label='Total Uncertainty')
        ax1.fill_between(np.arange(df.shape[0]), df['Pred_mean'] - total_unc, df['Pred_mean'] - df['Aleatoric'],
                         color="lightsteelblue", alpha=0.3)
        ax1.fill_between(np.arange(df.shape[0]), df['Pred_mean'] - df['Aleatoric'], df['Pred_mean'] + df['Aleatoric'],
                         color=pal[1], alpha=0.4, label='Aleatoric')
        # plt.plot(np.linspace(-5, 5, 200), df['Pred_mean'], color='black', linewidth=1)
        ax1.plot(df['Pred_mean'], color="green", markersize=2, label='Estimated', lw=1)
        ax1.set_xlabel("Time (S)", fontsize=16)
        ax1.set_ylabel("Discharge Voltage Error (V)", fontsize=16)
        # ax1.set_ylim([-0.25, 0.8])
        ax1.legend(loc='best')
        # ax1.set_title('Total Uncertainty', fontsize=20)
        ax1.tick_params(labelsize=12)
        fig.savefig(f"{img_path}/Flight_{log}_Total_Unc.png")
        plt.close(fig)


def total_uncertainty_cap(df_pred, img_path):
    for cycle in tqdm(df_pred['Cycle'].unique()):
        df = df_pred[df_pred['Cycle'] == cycle]
        df.reset_index(inplace=True, drop=True)
        pal = sns.color_palette()
        total_unc = (df['Epistemic'] ** 2 + df['Aleatoric'] ** 2) ** 0.5  # total uncertainty
        fig, ax1 = plt.subplots(1, 1, figsize=(12, 8), dpi=300)
        plt.style.use('default')
        ax1.plot(df['Actual'], color="blue", markersize=2, alpha=1, label='Actual')
        ax1.fill_between(np.arange(df.shape[0]), df['Pred_mean'] + df['Aleatoric'], df['Pred_mean'] + total_unc,
                         color="lightsteelblue", alpha=0.3, label='Total Uncertainty')
        ax1.fill_between(np.arange(df.shape[0]), df['Pred_mean'] - total_unc, df['Pred_mean'] - df['Aleatoric'],
                         color="lightsteelblue", alpha=0.3)
        ax1.fill_between(np.arange(df.shape[0]), df['Pred_mean'] - df['Aleatoric'], df['Pred_mean'] + df['Aleatoric'],
                         color=pal[1], alpha=0.4, label='Aleatoric')
        # plt.plot(np.linspace(-5, 5, 200), df['Pred_mean'], color='black', linewidth=1)
        ax1.plot(df['Pred_mean'], color="green", markersize=2, label='Estimated', lw=1)
        ax1.set_xlabel("Time (S)", fontsize=16)
        ax1.set_ylabel("Capacity (AH)", fontsize=16)
        # ax1.set_ylim([-0.25, 0.8])
        ax1.legend(loc='best')
        # ax1.set_title('Total Uncertainty', fontsize=20)
        ax1.tick_params(labelsize=12)
        fig.savefig(f"{img_path}/Discharge_Cycle_{cycle}_Total_Unc.png")
        plt.close(fig)


def total_uncertainty_cap1(df_pred, img_path):
    batt_name = df_pred['Battery'][0]
    pal = sns.color_palette()
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.tick_params(labelsize=12)
    ax.set_ylabel("Capacity (Ah)", fontsize=16)
    ax.set_xlabel("Cycles", fontsize=16)
    plt.title(f'Degradation of Measured Capacity {batt_name}')
    plt.plot(df_pred["Cycle"], df_pred["Actual"], linestyle='-', linewidth=1.5, label='Ground Truth')
    plt.plot(df_pred["Cycle"], df_pred["Pred_mean"], marker='.', alpha=0.8, label='Expected Value')
    ax.fill_between(df_pred["Cycle"].to_numpy(),
                    df_pred['Pred_mean'] + df_pred['Aleatoric'],
                    df_pred['Pred_mean'] + df_pred['Total_Unc'],
                    color="lightsteelblue", alpha=0.3, label='Total Uncertainty')
    ax.fill_between(df_pred["Cycle"].to_numpy(), df_pred['Pred_mean'] - df_pred['Total_Unc'],
                    df_pred['Pred_mean'] - df_pred['Aleatoric'],
                    color="lightsteelblue", alpha=0.3)
    ax.fill_between(df_pred["Cycle"].to_numpy(),
                    df_pred['Pred_mean'] - df_pred['Aleatoric'],
                    df_pred['Pred_mean'] + df_pred['Aleatoric'],
                    color=pal[1], alpha=0.4, label='Aleatoric')
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    ax.legend(loc='best')
    plt.show()
    fig.savefig(f"{img_path}/Capacity_fade_{batt_name}_Total_Unc.png")
    # fig.savefig(f"{img_path}")
    plt.close(fig)


def total_uncertainty_cap2(df_pred, img_path):
    batt_name = df_pred['Battery'][0]
    pal = sns.color_palette()
    fig, ax = plt.subplots(figsize=(10, 6))
    plt.xlabel('Cycles')
    plt.ylabel('Measured Capacity (Ah)')
    plt.title(f'Degradation of Measured Capacity {batt_name}')
    plt.plot(df_pred["Cycle"], df_pred["Actual"], linestyle='-', linewidth=1.5, label='Ground Truth')
    plt.plot(df_pred["Cycle"], df_pred["Pred_mean"], marker='.', alpha=0.8, label='Expected Value')
    ax.fill_between(df_pred["Cycle"].to_numpy(),
                    df_pred['Pred_mean'] + df_pred['Aleatoric'],
                    df_pred['Pred_mean'] + df_pred['Total_Unc'],
                    color="lightsteelblue", alpha=0.3, label='Total Uncertainty')
    ax.fill_between(df_pred["Cycle"].to_numpy(), df_pred['Pred_mean'] - df_pred['Total_Unc'],
                    df_pred['Pred_mean'] - df_pred['Aleatoric'],
                    color="lightsteelblue", alpha=0.3)
    ax.fill_between(df_pred["Cycle"].to_numpy(),
                    df_pred['Pred_mean'] - df_pred['Aleatoric'],
                    df_pred['Pred_mean'] + df_pred['Aleatoric'],
                    color=pal[1], alpha=0.4, label='Aleatoric')
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    ax.legend(loc='best')
    # ax1.set_title('Total Uncertainty', fontsize=20)
    ax.tick_params(labelsize=12)
    # plt.show()
    fig.savefig(f"{img_path}")
    plt.close(fig)


def total_uncertainty_soc(df_pred, img_path):
    for log in tqdm(df_pred['id'].unique()):
        df = df_pred[df_pred['id'] == log]
        df.reset_index(inplace=True, drop=True)
        pal = sns.color_palette()
        total_unc = (df['Epistemic'] ** 2 + df['Aleatoric'] ** 2) ** 0.5  # total uncertainty
        fig, ax1 = plt.subplots(1, 1, figsize=(12, 8), dpi=300)
        plt.style.use('default')
        ax1.plot(df['Actual'], color="blue", markersize=2, alpha=1, label='Actual')
        ax1.fill_between(np.arange(df.shape[0]), df['Pred_mean'] + df['Aleatoric'], df['Pred_mean'] + total_unc,
                         color="lightsteelblue", alpha=0.3, label='Total Uncertainty')
        ax1.fill_between(np.arange(df.shape[0]), df['Pred_mean'] - total_unc, df['Pred_mean'] - df['Aleatoric'],
                         color="lightsteelblue", alpha=0.3)
        ax1.fill_between(np.arange(df.shape[0]), df['Pred_mean'] - df['Aleatoric'], df['Pred_mean'] + df['Aleatoric'],
                         color=pal[1], alpha=0.4, label='Aleatoric')
        # plt.plot(np.linspace(-5, 5, 200), df['Pred_mean'], color='black', linewidth=1)
        ax1.plot(df['Pred_mean'], color="green", markersize=2, label='Estimated', lw=1)
        ax1.set_xlabel("Time (S)", fontsize=16)
        ax1.set_ylabel("State of Charge (%)", fontsize=16)
        # ax1.set_ylim([0., 1.1])
        ax1.legend(loc='best')
        # ax1.set_title('Total Uncertainty', fontsize=20)
        ax1.tick_params(labelsize=12)
        fig.savefig(f"{img_path}/Flight_{log}_Total_Unc.png")
        plt.close(fig)


def epistemic_threshold(df_pred, img_path):
    for log in tqdm(df_pred['id'].unique()):
        df = df_pred[df_pred['id'] == log]
        df.reset_index(inplace=True, drop=True)
        pal = sns.color_palette()
        fig, ax1 = plt.subplots(1, 1, figsize=(8, 8))
        ax1.plot(df['Actual'], color=pal[1], label='Orig.')
        ax1.fill_between(np.arange(df.shape[0]), 0., df['Epistemic'] > 0.04, alpha=0.5, zorder=3, color=pal[4],
                         label='Thresholded Ep.')
        ax1.set_xlim(-1.5, 1.5)
        ax1.set_ylim(-0, 1.1)
        ax1.legend(loc='best')
        ax1.set_title('Epistemic Threshold', fontsize=16)
        ax1.tick_params(labelsize=12)
        # Save plot
        fig.savefig(f"{img_path}/Flight_{log}_Epis_Threshold.png")
        plt.close(fig)


def scibilic_threshold(df_pred, img_path, eps):
    for log in tqdm(df_pred['id'].unique()):
        df = df_pred[df_pred['id'] == log]
        df.reset_index(inplace=True, drop=True)
        pal = sns.color_palette()
        sc = df['Epistemic'] / (df['Aleatoric'] + eps)  # scibilic uncertainty
        fig, ax1 = plt.subplots(1, 1, figsize=(8, 8))
        ax1.plot(df['Actual'], color=pal[1], label='Orig.')
        ax1.fill_between(np.arange(df.shape[0]), 0., sc > 0.4, alpha=0.75, zorder=3, color=pal[2],
                         label='Thresholded Sc.')
        ax1.set_xlim(-1.5, 1.5)
        ax1.set_ylim(-0, 1.1)
        ax1.legend(loc='best')
        ax1.set_title('Scibilic Threshold', fontsize=16)
        ax1.tick_params(labelsize=12)
        # Save plot
        fig.savefig(f"{img_path}/Flight_{log}_Scib_Threshold.png")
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


def ageing_image(df_ageing, results_path):
    fig, ax = plt.subplots(figsize=(8, 10))  # Adjust the figsize as needed
    ax.axis('off')
    df_ageing[['PICP', 'MPIW']] = df_ageing[['PICP', 'MPIW']].round(5)
    table = ax.table(cellText=df_ageing.values, colLabels=df_ageing.columns, loc='center',
                     cellLoc='center')
    table.auto_set_font_size(False)
    table.set_fontsize(12)
    table.scale(1.2, 1.2)  # Adjust scaling as needed for table appearance
    # Save plot
    fig.savefig(f"{results_path}/Ageing_table.png")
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


def model_cal_sharp_Ens(df_pred, results_path):
    # Set plot style
    # Assuming uct.viz.set_style() sets the desired style for both subplots
    uct.viz.set_style()
    uct.viz.update_rc('figure.dpi', 130)
    uct.viz.update_rc('text.usetex', False)

    # Create a figure with two subplots
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.7, 4.29))

    # Replace the following line with your actual calibration plot code
    uct.viz.plot_calibration(df_pred["Pred_mean"].values[::], df_pred["Epistemic"].values[::],
                             df_pred["Actual"].values[::], ax=ax1)
    ax1.set_title('Model Calibration')

    # Replace the following line with your actual sharpness plot code
    uct.viz.plot_sharpness(df_pred["Epistemic"].values[::], ax=ax2, n_subset=20)
    ax2.set_title('Model Sharpness')

    # Adjust layout and save the figure
    plt.tight_layout()
    plt.savefig(f"{results_path}/Ensemble_model_cal_sharp.png")
    plt.close(fig)


def model_cal_sharp1(df_pred, results_path):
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
    fig.savefig(f"{results_path}")
    plt.close(fig)


def Likelihood_all_models(X_test, Y_test, n_batt, mean_models, std_models, img_path):
    fig, ax = plt.figure()
    plt.plot(X_test, Y_test, '.', color='black')

    for batt_i in range(n_batt):
        m = mean_models[:, batt_i]
        s = std_models[:, batt_i]

        lb = m - 2 * s
        ub = m + 2 * s

        plt.fill_between(X_test, ub, lb, alpha=0.2, color='C{}'.format(batt_i))
        plt.plot(X_test, m, '-', color='C{}'.format(batt_i))

    plt.grid()
    plt.xlabel('Cycle')
    plt.ylabel('Capacity')
    plt.ticklabel_format(axis="y", style="sci", scilimits=(0, 0))
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    ax.legend(loc='best')
    # ax1.set_title('Total Uncertainty', fontsize=20)
    ax.tick_params(labelsize=12)
    fig.savefig(f"{img_path}/Capacity_fade_ensemble.png")
    plt.close(fig)


# def plot_ensemble_result(df_ensemble, img_path):
#     batt_name = df_ensemble['Battery'][0]
#     pal = sns.color_palette()
#     fig, ax = plt.subplots(figsize=(10, 6))
#     plt.xlabel('Cycles')
#     plt.ylabel('Measured Capacity (Ah)')
#     plt.title(f'Degradation of Measured Capacity {batt_name}')
#     plt.plot(df_ensemble["Cycle"], df_ensemble["Actual"], '-k', linewidth=1.5)
#     plt.plot(df_ensemble["Cycle"], df_ensemble["Pred_mean"], '-b', linewidth=1.)
#     plt.plot(df_ensemble["Cycle"], df_ensemble["lb"], '--b', linewidth=1.)
#     plt.plot(df_ensemble["Cycle"], df_ensemble["ub"], '--b', linewidth=1.)
#     plt.grid(axis='y', linestyle='--', alpha=0.7)
#     ax.legend(loc='best')
#     ax.tick_params(labelsize=12)
#     # plt.show()
#     fig.savefig(f"{img_path}/Capacity_fade_ensemble_{batt_name}.png")
#     plt.close(fig)


def plot_ensemble_result(ground_truth, total_cycles, df_ensemble, img_path, forecast):
    batt_name = df_ensemble['Battery'][0]
    pal = sns.color_palette()
    fig, ax = plt.subplots(figsize=(10, 6))
    plt.xlabel('Cycles', fontsize=16)
    plt.ylabel('Measured Capacity (Ah)', fontsize=16)
    plt.title(f'Degradation of Measured Capacity {batt_name}', fontsize=18)
    # plt.scatter(pipeline.df_pred_ensemble["Cycle"][30:], pipeline.df_pred_ensemble["Actual"][30:],  edgecolor='k', facecolors='none', label='Actual')
    plt.plot(total_cycles[:forecast], ground_truth[:forecast], '-k', linewidth=1.5)
    plt.plot(df_ensemble["Cycle"], df_ensemble["Actual"], '--k', linewidth=1.5,
             label='Actual')
    plt.plot(df_ensemble["Cycle"], df_ensemble["Pred_mean"], '-b', linewidth=1.,
             label='Prediction Mean')

    # Use fill_between for the uncertainty bounds
    # plt.fill_between(df_ensemble["Cycle"], df_ensemble["lb"], df_ensemble["ub"], color='b', alpha=0.2,
    #                  label='Prediction Bounds')
    plt.fill_between(df_ensemble["Cycle"],
                     df_ensemble["Pred_mean"] - df_ensemble["Epistemic"],
                     df_ensemble["Pred_mean"] + df_ensemble["Epistemic"], color='b', alpha=0.2,
                     label='Credible Interval')

    # Adding a vertical line at x = 10
    plt.axvline(x=forecast, color='k', linestyle='--', linewidth=2)
    # Changing the background color
    xmax = max(df_ensemble["Cycle"])
    plt.axvspan(xmin=forecast, xmax=xmax, facecolor='grey', alpha=0.15)
    # Add text
    # plt.text(11, 0.5, 'Highlight', fontsize=12, color='blue', fontweight='bold', fontname='Times New Roman')
    plt.text(forecast + 1, 1.915, 'Forecast', fontsize=12, color='k', fontname='Times New Roman')
    # Add an arrow
    plt.arrow(forecast, 1.9, 17, 0, head_width=0.02, head_length=1, fc='k', ec='k')
    plt.grid(True, which='both', linestyle='--', alpha=0.7)
    plt.legend(loc='upper right', fontsize=14)
    ax.set_xlim(0, xmax)
    ax.set_ylim(1.2, 1.95)
    ax.tick_params(labelsize=14)
    plt.tight_layout()
    plt.show()

    # Save the figure
    fig.savefig(f"{img_path}/Capacity_fade_ensemble_{batt_name}.png")
    plt.close(fig)

def plot_result(ground_truth, total_cycles, df, img_path, forecast):
    batt_name = df['Battery'][0]
    pal = sns.color_palette()
    fig, ax = plt.subplots(figsize=(10, 6))
    plt.xlabel('Cycles')
    plt.ylabel('Measured Capacity (Ah)')
    plt.title(f'Degradation of Measured Capacity {batt_name}')
    # plt.scatter(pipeline.df_pred_ensemble["Cycle"][30:], pipeline.df_pred_ensemble["Actual"][30:],  edgecolor='k', facecolors='none', label='Actual')
    plt.plot(total_cycles[:forecast], ground_truth[:forecast], '-k', linewidth=1.5)
    plt.plot(df["Cycle"], df["Actual"], '--k', linewidth=1.5,
             label='Actual')
    plt.plot(df["Cycle"], df["Pred_mean"], '-b', linewidth=1.,
             label='Prediction Mean')

    # Use fill_between for the uncertainty bounds
    plt.fill_between(df["Cycle"],
                     df["Pred_mean"] - df["Total_Unc"],
                     df["Pred_mean"] + df["Total_Unc"], color=pal[1], alpha=0.3,
                     label='Credible Interval')

    # ax.fill_between(df["Cycle"],
    #                 df['Pred_mean'] + df['Aleatoric'],
    #                 df['Pred_mean'] + df['Total_Unc'],
    #                 color="lightsteelblue", alpha=0.3, label='Total Uncertainty')
    # ax.fill_between(df["Cycle"],
    #                 df['Pred_mean'] - df['Total_Unc'],
    #                 df['Pred_mean'] - df['Aleatoric'],
    #                 color="lightsteelblue", alpha=0.3)
    # ax.fill_between(df["Cycle"],
    #                 df['Pred_mean'] - df['Aleatoric'],
    #                 df['Pred_mean'] + df['Aleatoric'],
    #                 color=pal[1], alpha=0.4, label='Aleatoric')

    # Adding a vertical line at x = 10
    plt.axvline(x=forecast, color='k', linestyle='--', linewidth=2)
    # Changing the background color
    xmax = max(df["Cycle"])
    plt.axvspan(xmin=forecast, xmax=xmax, facecolor='grey', alpha=0.15)
    # Add text
    # plt.text(11, 0.5, 'Highlight', fontsize=12, color='blue', fontweight='bold', fontname='Times New Roman')
    plt.text(forecast + 1, 1.915, 'Forecast', fontsize=12, color='k', fontname='Times New Roman')
    # Add an arrow
    plt.arrow(forecast, 1.9, 17, 0, head_width=0.02, head_length=1, fc='k', ec='k')
    plt.grid(True, which='both', linestyle='--', alpha=0.7)
    plt.legend(loc='upper right')
    ax.set_xlim(0, xmax)
    ax.set_ylim(1.2, 1.95)
    ax.tick_params(labelsize=12)
    plt.tight_layout()
    # plt.show()

    # Save the figure
    fig.savefig(f"{img_path}")
    plt.close(fig)

# # Sample data
# data = {
#     'flight': ['0', '5', '10', '11', '30', '69', '73', '88'],
#     'Ground Truth': [0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0],
#     'QRF': [0.0, 0.048, 0.0, 0.785, 0.426, 0.587, 0.466, 0.657],
#     'CNN MC Dropout': [0.002, 0.281, 0.0, 1.0, 0.989, 1.0, 1.0, 1.0]
# }
#
# # Create a DataFrame
# import pandas as pd
# import matplotlib.pyplot as plt
# import numpy as np
# import seaborn as sns
# df = pd.DataFrame(data)
#
# # Set the 'flight' column as the index
# df.set_index('flight', inplace=True)
#
# # Create the heatmap
# fig, ax = plt.subplots(figsize=(10, 7))
# sns.set(font_scale=1.1)
# sns.heatmap(df, fmt="", annot=True, cmap='RdYlGn', linewidths=0.30)
# plt.xlabel('Model', fontsize=16)
# plt.ylabel('Flight', fontsize=16)
# plt.title('Battery Health State Diagnostic', fontsize=20)
# ttl = ax.title
# ttl.set_position([0.5, 1.05])
#
# plt.show()
