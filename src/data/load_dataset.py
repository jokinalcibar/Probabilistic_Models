#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on 2/11/24 at 15:38:27

@author: jalcibar
"""

# %% import
import datetime
import json
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.io import loadmat


# %% build
def build_dictionaries(mess):
    discharge, charge, impedance = {}, {}, {}

    for i, element in enumerate(mess):

        step = element[0][0]

        if step == 'discharge':
            discharge[str(i)] = {}
            discharge[str(i)]["amb_temp"] = str(element[1][0][0])
            year = int(element[2][0][0])
            month = int(element[2][0][1])
            day = int(element[2][0][2])
            hour = int(element[2][0][3])
            minute = int(element[2][0][4])
            second = int(element[2][0][5])
            millisecond = int((second % 1) * 1000)
            date_time = datetime.datetime(year, month, day, hour, minute, second, millisecond)

            discharge[str(i)]["date_time"] = date_time.strftime("%d %b %Y, %H:%M:%S")

            data = element[3]

            discharge[str(i)]["voltage_battery"] = data[0][0][0][0].tolist()
            discharge[str(i)]["current_battery"] = data[0][0][1][0].tolist()
            discharge[str(i)]["temp_battery"] = data[0][0][2][0].tolist()
            discharge[str(i)]["current_load"] = data[0][0][3][0].tolist()
            discharge[str(i)]["voltage_load"] = data[0][0][4][0].tolist()
            discharge[str(i)]["time"] = data[0][0][5][0].tolist()
            discharge[str(i)]["Capacity"] = data[0][0][6][0].tolist()

        if step == 'charge':
            charge[str(i)] = {}
            charge[str(i)]["amb_temp"] = str(element[1][0][0])
            year = int(element[2][0][0])
            month = int(element[2][0][1])
            day = int(element[2][0][2])
            hour = int(element[2][0][3])
            minute = int(element[2][0][4])
            second = int(element[2][0][5])
            millisecond = int((second % 1) * 1000)
            date_time = datetime.datetime(year, month, day, hour, minute, second, millisecond)

            charge[str(i)]["date_time"] = date_time.strftime("%d %b %Y, %H:%M:%S")

            data = element[3]

            charge[str(i)]["voltage_battery"] = data[0][0][0][0].tolist()
            charge[str(i)]["current_battery"] = data[0][0][1][0].tolist()
            charge[str(i)]["temp_battery"] = data[0][0][2][0].tolist()
            charge[str(i)]["current_load"] = data[0][0][3][0].tolist()
            charge[str(i)]["voltage_load"] = data[0][0][4][0].tolist()
            charge[str(i)]["time"] = data[0][0][5][0].tolist()

        if step == 'impedance':
            impedance[str(i)] = {}
            impedance[str(i)]["amb_temp"] = str(element[1][0][0])
            year = int(element[2][0][0])
            month = int(element[2][0][1])
            day = int(element[2][0][2])
            hour = int(element[2][0][3])
            minute = int(element[2][0][4])
            second = int(element[2][0][5])
            millisecond = int((second % 1) * 1000)
            date_time = datetime.datetime(year, month, day, hour, minute, second, millisecond)

            impedance[str(i)]["date_time"] = date_time.strftime("%d %b %Y, %H:%M:%S")

            data = element[3]

            impedance[str(i)]["sense_current"] = {}
            impedance[str(i)]["battery_current"] = {}
            impedance[str(i)]["current_ratio"] = {}
            impedance[str(i)]["battery_impedance"] = {}
            impedance[str(i)]["rectified_impedance"] = {}

            impedance[str(i)]["sense_current"]["real"] = np.real(data[0][0][0][0]).tolist()
            impedance[str(i)]["sense_current"]["imag"] = np.imag(data[0][0][0][0]).tolist()

            impedance[str(i)]["battery_current"]["real"] = np.real(data[0][0][1][0]).tolist()
            impedance[str(i)]["battery_current"]["imag"] = np.imag(data[0][0][1][0]).tolist()

            impedance[str(i)]["current_ratio"]["real"] = np.real(data[0][0][2][0]).tolist()
            impedance[str(i)]["current_ratio"]["imag"] = np.imag(data[0][0][2][0]).tolist()

            impedance[str(i)]["battery_impedance"]["real"] = np.real(data[0][0][3]).tolist()
            impedance[str(i)]["battery_impedance"]["imag"] = np.imag(data[0][0][3]).tolist()

            impedance[str(i)]["rectified_impedance"]["real"] = np.real(data[0][0][4]).tolist()
            impedance[str(i)]["rectified_impedance"]["imag"] = np.imag(data[0][0][4]).tolist()

            impedance[str(i)]["re"] = float(data[0][0][5][0][0])
            impedance[str(i)]["rct"] = float(data[0][0][6][0][0])

    return discharge, charge, impedance


# %% build dictionaries of each battery and save as json
folder = '/home/jalcibar/Documents/Dropbox (MGEP)/PhD/PhD Documents/50 - Projects/55 - PHM_2024/Code/Dataset/External_dataset/5. Battery Data Set/1. BatteryAgingARC-FY08Q4'
# folder = '/home/jalcibar/Documents/Dropbox (MGEP)/PhD/PhD Documents/50 - Projects/55 - PHM_2024/Code/Dataset/External_dataset/5. Battery Data Set/2. BatteryAgingARC_25_26_27_28_P1'
# folder = '/home/jalcibar/Documents/Dropbox (MGEP)/PhD/PhD Documents/50 - Projects/55 - PHM_2024/Code/Dataset/External_dataset/5. Battery Data Set/4. BatteryAgingARC_45_46_47_48'
# folder = '/home/jalcibar/Documents/Dropbox (MGEP)/PhD/PhD Documents/50 - Projects/55 - PHM_2024/Code/Dataset/External_dataset/5. Battery Data Set/5. BatteryAgingARC_49_50_51_52'
# folder = '/home/jalcibar/Documents/Dropbox (MGEP)/PhD/PhD Documents/50 - Projects/55 - PHM_2024/Code/Dataset/External_dataset/5. Battery Data Set/6. BatteryAgingARC_53_54_55_56'

filenames = [f for f in os.listdir(folder) if f.endswith('.mat')]
for filename in filenames:
    name = filename.split('.mat')[0]
    print(name)
    struct = loadmat(folder + '/' + filename)
    mess = struct[name][0][0][0][0]

    discharge, charge, impedance = build_dictionaries(mess)
    # df = pd.DataFrame.from_dict(discharge, orient='index')
    # Now save discharge, charge, impedance dictionaries into JSON files
    for dictionary, dict_name in zip([discharge, charge, impedance], ['discharge', 'charge', 'impedance']):
        json_path = os.path.join(folder, f"{name}_{dict_name}.json")
        with open(json_path, 'w') as json_file:
            json.dump(dictionary, json_file, indent=4)
    print(f"Saved JSON for {name}: discharge, charge, impedance")

# %% Load the json B005
# Load the impedance data
with open(
        '/home/jalcibar/Documents/Dropbox (MGEP)/PhD/PhD Documents/50 - Projects/55 - PHM_2024/Code/Dataset/External_dataset/5. Battery Data Set/1. BatteryAgingARC-FY08Q4/B0005_impedance.json') as f:
    impedance_data_B0005 = json.load(f)
# Load the discharge data
with open(
        '/home/jalcibar/Documents/Dropbox (MGEP)/PhD/PhD Documents/50 - Projects/55 - PHM_2024/Code/Dataset/External_dataset/5. Battery Data Set/1. BatteryAgingARC-FY08Q4/B0005_discharge.json') as f:
    discharge_data_B0005 = json.load(f)
# Load the charge data
with open(
        '/home/jalcibar/Documents/Dropbox (MGEP)/PhD/PhD Documents/50 - Projects/55 - PHM_2024/Code/Dataset/External_dataset/5. Battery Data Set/1. BatteryAgingARC-FY08Q4/B0005_charge.json') as f:
    charge_data_B0005 = json.load(f)

# %% Load the json B006
# Load the impedance data
with open(
        '/home/jalcibar/Documents/Dropbox (MGEP)/PhD/PhD Documents/50 - Projects/55 - PHM_2024/Code/Dataset/External_dataset/5. Battery Data Set/1. BatteryAgingARC-FY08Q4/B0006_impedance.json') as f:
    impedance_data_B0006 = json.load(f)
# Load the discharge data
with open(
        '/home/jalcibar/Documents/Dropbox (MGEP)/PhD/PhD Documents/50 - Projects/55 - PHM_2024/Code/Dataset/External_dataset/5. Battery Data Set/1. BatteryAgingARC-FY08Q4/B0006_discharge.json') as f:
    discharge_data_B0006 = json.load(f)
# Load the charge data
with open(
        '/home/jalcibar/Documents/Dropbox (MGEP)/PhD/PhD Documents/50 - Projects/55 - PHM_2024/Code/Dataset/External_dataset/5. Battery Data Set/1. BatteryAgingARC-FY08Q4/B0006_charge.json') as f:
    charge_data_B0006 = json.load(f)

# %% Load the json B007
# Load the impedance data
with open(
        '/home/jalcibar/Documents/Dropbox (MGEP)/PhD/PhD Documents/50 - Projects/55 - PHM_2024/Code/Dataset/External_dataset/5. Battery Data Set/1. BatteryAgingARC-FY08Q4/B0007_impedance.json') as f:
    impedance_data_B0007 = json.load(f)
# Load the discharge data
with open(
        '/home/jalcibar/Documents/Dropbox (MGEP)/PhD/PhD Documents/50 - Projects/55 - PHM_2024/Code/Dataset/External_dataset/5. Battery Data Set/1. BatteryAgingARC-FY08Q4/B0007_discharge.json') as f:
    discharge_data_B0007 = json.load(f)
# Load the charge data
with open(
        '/home/jalcibar/Documents/Dropbox (MGEP)/PhD/PhD Documents/50 - Projects/55 - PHM_2024/Code/Dataset/External_dataset/5. Battery Data Set/1. BatteryAgingARC-FY08Q4/B0007_charge.json') as f:
    charge_data_B0007 = json.load(f)

# %% Load the json B0018
# Load the impedance data
with open(
        '/home/jalcibar/Documents/Dropbox (MGEP)/PhD/PhD Documents/50 - Projects/55 - PHM_2024/Code/Dataset/External_dataset/5. Battery Data Set/1. BatteryAgingARC-FY08Q4/B0018_impedance.json') as f:
    impedance_data_B0018 = json.load(f)
# Load the discharge data
with open(
        '/home/jalcibar/Documents/Dropbox (MGEP)/PhD/PhD Documents/50 - Projects/55 - PHM_2024/Code/Dataset/External_dataset/5. Battery Data Set/1. BatteryAgingARC-FY08Q4/B0018_discharge.json') as f:
    discharge_data_B0018 = json.load(f)
# Load the charge data
with open(
        '/home/jalcibar/Documents/Dropbox (MGEP)/PhD/PhD Documents/50 - Projects/55 - PHM_2024/Code/Dataset/External_dataset/5. Battery Data Set/1. BatteryAgingARC-FY08Q4/B0018_charge.json') as f:
    charge_data_B0018 = json.load(f)

# %% Load the json B0025
# Load the impedance data
with open(
        '/home/jalcibar/Documents/Dropbox (MGEP)/PhD/PhD Documents/50 - Projects/55 - PHM_2024/Code/Dataset/External_dataset/5. Battery Data Set/2. BatteryAgingARC_25_26_27_28_P1/B0025_impedance.json') as f:
    impedance_data_B0025 = json.load(f)
# Load the discharge data
with open(
        '/home/jalcibar/Documents/Dropbox (MGEP)/PhD/PhD Documents/50 - Projects/55 - PHM_2024/Code/Dataset/External_dataset/5. Battery Data Set/2. BatteryAgingARC_25_26_27_28_P1/B0025_discharge.json') as f:
    discharge_data_B0025 = json.load(f)
# Load the charge data
with open(
        '/home/jalcibar/Documents/Dropbox (MGEP)/PhD/PhD Documents/50 - Projects/55 - PHM_2024/Code/Dataset/External_dataset/5. Battery Data Set/2. BatteryAgingARC_25_26_27_28_P1/B0025_charge.json') as f:
    charge_data_B0025 = json.load(f)

# %% Load the json B0026
# Load the impedance data
with open(
        '/home/jalcibar/Documents/Dropbox (MGEP)/PhD/PhD Documents/50 - Projects/55 - PHM_2024/Code/Dataset/External_dataset/5. Battery Data Set/2. BatteryAgingARC_25_26_27_28_P1/B0026_impedance.json') as f:
    impedance_data_B0026 = json.load(f)
# Load the discharge data
with open(
        '/home/jalcibar/Documents/Dropbox (MGEP)/PhD/PhD Documents/50 - Projects/55 - PHM_2024/Code/Dataset/External_dataset/5. Battery Data Set/2. BatteryAgingARC_25_26_27_28_P1/B0026_discharge.json') as f:
    discharge_data_B0026 = json.load(f)
# Load the charge data
with open(
        '/home/jalcibar/Documents/Dropbox (MGEP)/PhD/PhD Documents/50 - Projects/55 - PHM_2024/Code/Dataset/External_dataset/5. Battery Data Set/2. BatteryAgingARC_25_26_27_28_P1/B0026_charge.json') as f:
    charge_data_B0026 = json.load(f)

# %% Load the json B0027
# Load the impedance data
with open(
        '/home/jalcibar/Documents/Dropbox (MGEP)/PhD/PhD Documents/50 - Projects/55 - PHM_2024/Code/Dataset/External_dataset/5. Battery Data Set/2. BatteryAgingARC_25_26_27_28_P1/B0027_impedance.json') as f:
    impedance_data_B0027 = json.load(f)
# Load the discharge data
with open(
        '/home/jalcibar/Documents/Dropbox (MGEP)/PhD/PhD Documents/50 - Projects/55 - PHM_2024/Code/Dataset/External_dataset/5. Battery Data Set/2. BatteryAgingARC_25_26_27_28_P1/B0027_discharge.json') as f:
    discharge_data_B0027 = json.load(f)
# Load the charge data
with open(
        '/home/jalcibar/Documents/Dropbox (MGEP)/PhD/PhD Documents/50 - Projects/55 - PHM_2024/Code/Dataset/External_dataset/5. Battery Data Set/2. BatteryAgingARC_25_26_27_28_P1/B0027_charge.json') as f:
    charge_data_B0027 = json.load(f)

# %% Load the json B0028
# Load the impedance data
with open(
        '/home/jalcibar/Documents/Dropbox (MGEP)/PhD/PhD Documents/50 - Projects/55 - PHM_2024/Code/Dataset/External_dataset/5. Battery Data Set/2. BatteryAgingARC_25_26_27_28_P1/B0028_impedance.json') as f:
    impedance_data_B0028 = json.load(f)
# Load the discharge data
with open(
        '/home/jalcibar/Documents/Dropbox (MGEP)/PhD/PhD Documents/50 - Projects/55 - PHM_2024/Code/Dataset/External_dataset/5. Battery Data Set/2. BatteryAgingARC_25_26_27_28_P1/B0028_discharge.json') as f:
    discharge_data_B0028 = json.load(f)
# Load the charge data
with open(
        '/home/jalcibar/Documents/Dropbox (MGEP)/PhD/PhD Documents/50 - Projects/55 - PHM_2024/Code/Dataset/External_dataset/5. Battery Data Set/2. BatteryAgingARC_25_26_27_28_P1/B0028_charge.json') as f:
    charge_data_B0028 = json.load(f)

# %% Load the json B0045
# Load the impedance data
with open(
        '/home/jalcibar/Documents/Dropbox (MGEP)/PhD/PhD Documents/50 - Projects/55 - PHM_2024/Code/Dataset/External_dataset/5. Battery Data Set/4. BatteryAgingARC_45_46_47_48/B0045_impedance.json') as f:
    impedance_data_B0045 = json.load(f)
# Load the discharge data
with open(
        '/home/jalcibar/Documents/Dropbox (MGEP)/PhD/PhD Documents/50 - Projects/55 - PHM_2024/Code/Dataset/External_dataset/5. Battery Data Set/4. BatteryAgingARC_45_46_47_48/B0045_discharge.json') as f:
    discharge_data_B0045 = json.load(f)
# Load the charge data
with open(
        '/home/jalcibar/Documents/Dropbox (MGEP)/PhD/PhD Documents/50 - Projects/55 - PHM_2024/Code/Dataset/External_dataset/5. Battery Data Set/4. BatteryAgingARC_45_46_47_48/B0045_charge.json') as f:
    charge_data_B0045 = json.load(f)

# %% Load the json B0046
# Load the impedance data
with open(
        '/home/jalcibar/Documents/Dropbox (MGEP)/PhD/PhD Documents/50 - Projects/55 - PHM_2024/Code/Dataset/External_dataset/5. Battery Data Set/4. BatteryAgingARC_45_46_47_48/B0046_impedance.json') as f:
    impedance_data_B0046 = json.load(f)
# Load the discharge data
with open(
        '/home/jalcibar/Documents/Dropbox (MGEP)/PhD/PhD Documents/50 - Projects/55 - PHM_2024/Code/Dataset/External_dataset/5. Battery Data Set/4. BatteryAgingARC_45_46_47_48/B0046_discharge.json') as f:
    discharge_data_B0046 = json.load(f)
# Load the charge data
with open(
        '/home/jalcibar/Documents/Dropbox (MGEP)/PhD/PhD Documents/50 - Projects/55 - PHM_2024/Code/Dataset/External_dataset/5. Battery Data Set/4. BatteryAgingARC_45_46_47_48/B0046_charge.json') as f:
    charge_data_B0046 = json.load(f)

# %% Load the json B0047
# Load the impedance data
with open(
        '/home/jalcibar/Documents/Dropbox (MGEP)/PhD/PhD Documents/50 - Projects/55 - PHM_2024/Code/Dataset/External_dataset/5. Battery Data Set/4. BatteryAgingARC_45_46_47_48/B0047_impedance.json') as f:
    impedance_data_B0047 = json.load(f)
# Load the discharge data
with open(
        '/home/jalcibar/Documents/Dropbox (MGEP)/PhD/PhD Documents/50 - Projects/55 - PHM_2024/Code/Dataset/External_dataset/5. Battery Data Set/4. BatteryAgingARC_45_46_47_48/B0047_discharge.json') as f:
    discharge_data_B0047 = json.load(f)
# Load the charge data
with open(
        '/home/jalcibar/Documents/Dropbox (MGEP)/PhD/PhD Documents/50 - Projects/55 - PHM_2024/Code/Dataset/External_dataset/5. Battery Data Set/4. BatteryAgingARC_45_46_47_48/B0047_charge.json') as f:
    charge_data_B0047 = json.load(f)

# %% Load the json B0048
# Load the impedance data
with open(
        '/home/jalcibar/Documents/Dropbox (MGEP)/PhD/PhD Documents/50 - Projects/55 - PHM_2024/Code/Dataset/External_dataset/5. Battery Data Set/4. BatteryAgingARC_45_46_47_48/B0048_impedance.json') as f:
    impedance_data_B0048 = json.load(f)
# Load the discharge data
with open(
        '/home/jalcibar/Documents/Dropbox (MGEP)/PhD/PhD Documents/50 - Projects/55 - PHM_2024/Code/Dataset/External_dataset/5. Battery Data Set/4. BatteryAgingARC_45_46_47_48/B0048_discharge.json') as f:
    discharge_data_B0048 = json.load(f)
# Load the charge data
with open(
        '/home/jalcibar/Documents/Dropbox (MGEP)/PhD/PhD Documents/50 - Projects/55 - PHM_2024/Code/Dataset/External_dataset/5. Battery Data Set/4. BatteryAgingARC_45_46_47_48/B0048_charge.json') as f:
    charge_data_B0048 = json.load(f)

# %% Load the json B0049
# Load the impedance data
with open(
        '/home/jalcibar/Documents/Dropbox (MGEP)/PhD/PhD Documents/50 - Projects/55 - PHM_2024/Code/Dataset/External_dataset/5. Battery Data Set/5. BatteryAgingARC_49_50_51_52/B0049_impedance.json') as f:
    impedance_data_B0049 = json.load(f)
# Load the discharge data
with open(
        '/home/jalcibar/Documents/Dropbox (MGEP)/PhD/PhD Documents/50 - Projects/55 - PHM_2024/Code/Dataset/External_dataset/5. Battery Data Set/5. BatteryAgingARC_49_50_51_52/B0049_discharge.json') as f:
    discharge_data_B0049 = json.load(f)
# Load the charge data
with open(
        '/home/jalcibar/Documents/Dropbox (MGEP)/PhD/PhD Documents/50 - Projects/55 - PHM_2024/Code/Dataset/External_dataset/5. Battery Data Set/5. BatteryAgingARC_49_50_51_52/B0049_charge.json') as f:
    charge_data_B0049 = json.load(f)

# %% Load the json B0050
# Load the impedance data
with open(
        '/home/jalcibar/Documents/Dropbox (MGEP)/PhD/PhD Documents/50 - Projects/55 - PHM_2024/Code/Dataset/External_dataset/5. Battery Data Set/5. BatteryAgingARC_49_50_51_52/B0050_impedance.json') as f:
    impedance_data_B0050 = json.load(f)
# Load the discharge data
with open(
        '/home/jalcibar/Documents/Dropbox (MGEP)/PhD/PhD Documents/50 - Projects/55 - PHM_2024/Code/Dataset/External_dataset/5. Battery Data Set/5. BatteryAgingARC_49_50_51_52/B0050_discharge.json') as f:
    discharge_data_B0050 = json.load(f)
# Load the charge data
with open(
        '/home/jalcibar/Documents/Dropbox (MGEP)/PhD/PhD Documents/50 - Projects/55 - PHM_2024/Code/Dataset/External_dataset/5. Battery Data Set/5. BatteryAgingARC_49_50_51_52/B0050_charge.json') as f:
    charge_data_B0050 = json.load(f)

# %% Load the json B0051
# Load the impedance data
with open(
        '/home/jalcibar/Documents/Dropbox (MGEP)/PhD/PhD Documents/50 - Projects/55 - PHM_2024/Code/Dataset/External_dataset/5. Battery Data Set/5. BatteryAgingARC_49_50_51_52/B0051_impedance.json') as f:
    impedance_data_B0051 = json.load(f)
# Load the discharge data
with open(
        '/home/jalcibar/Documents/Dropbox (MGEP)/PhD/PhD Documents/50 - Projects/55 - PHM_2024/Code/Dataset/External_dataset/5. Battery Data Set/5. BatteryAgingARC_49_50_51_52/B0051_discharge.json') as f:
    discharge_data_B0051 = json.load(f)
# Load the charge data
with open(
        '/home/jalcibar/Documents/Dropbox (MGEP)/PhD/PhD Documents/50 - Projects/55 - PHM_2024/Code/Dataset/External_dataset/5. Battery Data Set/5. BatteryAgingARC_49_50_51_52/B0051_charge.json') as f:
    charge_data_B0051 = json.load(f)

# %% Load the json B0052
# Load the impedance data
with open(
        '/home/jalcibar/Documents/Dropbox (MGEP)/PhD/PhD Documents/50 - Projects/55 - PHM_2024/Code/Dataset/External_dataset/5. Battery Data Set/5. BatteryAgingARC_49_50_51_52/B0052_impedance.json') as f:
    impedance_data_B0052 = json.load(f)
# Load the discharge data
with open(
        '/home/jalcibar/Documents/Dropbox (MGEP)/PhD/PhD Documents/50 - Projects/55 - PHM_2024/Code/Dataset/External_dataset/5. Battery Data Set/5. BatteryAgingARC_49_50_51_52/B0052_discharge.json') as f:
    discharge_data_B0052 = json.load(f)
# Load the charge data
with open(
        '/home/jalcibar/Documents/Dropbox (MGEP)/PhD/PhD Documents/50 - Projects/55 - PHM_2024/Code/Dataset/External_dataset/5. Battery Data Set/5. BatteryAgingARC_49_50_51_52/B0052_charge.json') as f:
    charge_data_B0052 = json.load(f)

# %% Load the json B0053
# Load the impedance data
with open(
        '/home/jalcibar/Documents/Dropbox (MGEP)/PhD/PhD Documents/50 - Projects/55 - PHM_2024/Code/Dataset/External_dataset/5. Battery Data Set/6. BatteryAgingARC_53_54_55_56/B0053_impedance.json') as f:
    impedance_data_B0053 = json.load(f)
# Load the discharge data
with open(
        '/home/jalcibar/Documents/Dropbox (MGEP)/PhD/PhD Documents/50 - Projects/55 - PHM_2024/Code/Dataset/External_dataset/5. Battery Data Set/6. BatteryAgingARC_53_54_55_56/B0053_discharge.json') as f:
    discharge_data_B0053 = json.load(f)
# Load the charge data
with open(
        '/home/jalcibar/Documents/Dropbox (MGEP)/PhD/PhD Documents/50 - Projects/55 - PHM_2024/Code/Dataset/External_dataset/5. Battery Data Set/6. BatteryAgingARC_53_54_55_56/B0053_charge.json') as f:
    charge_data_B0053 = json.load(f)

# %% Load the json B0054
# Load the impedance data
with open(
        '/home/jalcibar/Documents/Dropbox (MGEP)/PhD/PhD Documents/50 - Projects/55 - PHM_2024/Code/Dataset/External_dataset/5. Battery Data Set/6. BatteryAgingARC_53_54_55_56/B0054_impedance.json') as f:
    impedance_data_B0054 = json.load(f)
# Load the discharge data
with open(
        '/home/jalcibar/Documents/Dropbox (MGEP)/PhD/PhD Documents/50 - Projects/55 - PHM_2024/Code/Dataset/External_dataset/5. Battery Data Set/6. BatteryAgingARC_53_54_55_56/B0054_discharge.json') as f:
    discharge_data_B0054 = json.load(f)
# Load the charge data
with open(
        '/home/jalcibar/Documents/Dropbox (MGEP)/PhD/PhD Documents/50 - Projects/55 - PHM_2024/Code/Dataset/External_dataset/5. Battery Data Set/6. BatteryAgingARC_53_54_55_56/B0054_charge.json') as f:
    charge_data_B0054 = json.load(f)

# %% Load the json B0055
# Load the impedance data
with open(
        '/home/jalcibar/Documents/Dropbox (MGEP)/PhD/PhD Documents/50 - Projects/55 - PHM_2024/Code/Dataset/External_dataset/5. Battery Data Set/6. BatteryAgingARC_53_54_55_56/B0055_impedance.json') as f:
    impedance_data_B0055 = json.load(f)
# Load the discharge data
with open(
        '/home/jalcibar/Documents/Dropbox (MGEP)/PhD/PhD Documents/50 - Projects/55 - PHM_2024/Code/Dataset/External_dataset/5. Battery Data Set/6. BatteryAgingARC_53_54_55_56/B0055_discharge.json') as f:
    discharge_data_B0055 = json.load(f)
# Load the charge data
with open(
        '/home/jalcibar/Documents/Dropbox (MGEP)/PhD/PhD Documents/50 - Projects/55 - PHM_2024/Code/Dataset/External_dataset/5. Battery Data Set/6. BatteryAgingARC_53_54_55_56/B0055_charge.json') as f:
    charge_data_B0055 = json.load(f)

# %% Load the json B0056
# Load the impedance data
with open(
        '/home/jalcibar/Documents/Dropbox (MGEP)/PhD/PhD Documents/50 - Projects/55 - PHM_2024/Code/Dataset/External_dataset/5. Battery Data Set/6. BatteryAgingARC_53_54_55_56/B0056_impedance.json') as f:
    impedance_data_B0056 = json.load(f)
# Load the discharge data
with open(
        '/home/jalcibar/Documents/Dropbox (MGEP)/PhD/PhD Documents/50 - Projects/55 - PHM_2024/Code/Dataset/External_dataset/5. Battery Data Set/6. BatteryAgingARC_53_54_55_56/B0056_discharge.json') as f:
    discharge_data_B0056 = json.load(f)
# Load the charge data
with open(
        '/home/jalcibar/Documents/Dropbox (MGEP)/PhD/PhD Documents/50 - Projects/55 - PHM_2024/Code/Dataset/External_dataset/5. Battery Data Set/6. BatteryAgingARC_53_54_55_56/B0056_charge.json') as f:
    charge_data_B0056 = json.load(f)

# %% some plots
for cycle in impedance_data_B0005.keys():
    plt.plot(cycle, impedance_data_B0005[cycle]["rct"], 'o')
    plt.ylabel('Charge transfer resistance')
    plt.xlabel('Cycle number')
    plt.title('Battery B0005')
plt.show()

for i, cycle in enumerate(discharge_data_B0005.keys()):
    plt.plot(discharge_data_B0005[cycle]["time"], discharge_data_B0005[cycle]["Capacity"], '-')
    plt.ylabel('Voltage')
    plt.xlabel('Time (s)')
plt.show()

cap = []
for cycle in discharge_data_B0005.keys():
    cap.append(discharge_data_B0005[cycle]["Capacity"][0])
len_cycles = len(discharge_data_B0005.keys())
plt.plot(range(0, len_cycles), cap, '-')
plt.ylabel('Capacity')
plt.xlabel('Time (s)')
plt.show()

last_known_capacity = 0
cap = []
for cycle in discharge_data_B0005.keys():
    # Check if 'Capacity' exists for the cycle and has at least one element
    if "Capacity" in discharge_data_B0005[cycle] and len(discharge_data_B0005[cycle]["Capacity"]) > 0:
        last_known_capacity = discharge_data_B0005[cycle]["Capacity"][0]
        cap.append(last_known_capacity)
    else:
        print(cycle)
        # Append the last known 'Capacity' value if the current cycle lacks 'Capacity'
        cap.append(last_known_capacity)

# %% Discharge Voltage
for cycle in discharge_data_B0005.keys():
    plt.plot(discharge_data_B0005[cycle]["time"], discharge_data_B0005[cycle]["voltage_battery"], '-')
    plt.ylabel('Voltage')
    plt.xlabel('Time (s)')
plt.show()
# %% Discharge Current
for cycle in discharge_data_B0005.keys():
    plt.plot(discharge_data_B0005[cycle]["time"], discharge_data_B0005[cycle]["current_battery"], '-')
    plt.ylabel('Current')
    plt.xlabel('Time (s)')
plt.show()
# %% Discharge Temperature
for cycle in discharge_data_B0005.keys():
    plt.plot(discharge_data_B0005[cycle]["time"], discharge_data_B0005[cycle]["temp_battery"], '-')
    plt.ylabel('Temperature')
    plt.xlabel('Time (s)')
plt.show()
# %%
plt.plot(discharge_data_B0005["1"]["time"], discharge_data_B0005["1"]["voltage_battery"], '-')
plt.plot(discharge_data_B0005["1"]["time"], discharge_data_B0005["1"]["current_battery"], '-')
plt.ylabel('Voltage')
plt.xlabel('Time (s)')
plt.show()
# %%
fig, ax1 = plt.subplots()  # Create a figure and an axis
# Plot voltage data on the primary y-axis
color = 'tab:blue'
ax1.set_xlabel('Time (s)')
ax1.set_ylabel('Voltage (V)', color=color)
ax1.plot(discharge_data_B0005["34"]["time"], discharge_data_B0005["34"]["voltage_battery"], color=color,
         label='Voltage')
ax1.tick_params(axis='y', labelcolor=color)
# Create a twin axis for the current data
ax2 = ax1.twinx()
color = 'tab:orange'
ax2.set_ylabel('Current (A)', color=color)  # we already handled the x-label with ax1
ax2.plot(discharge_data_B0005["34"]["time"], discharge_data_B0005["34"]["current_battery"], color=color, linestyle='-',
         label='Current')
ax2.tick_params(axis='y', labelcolor=color)
# Add a legend with a little trick
lines, labels = ax1.get_legend_handles_labels()
lines2, labels2 = ax2.get_legend_handles_labels()
ax2.legend(lines + lines2, labels + labels2, loc='upper left')

fig.tight_layout()  # To ensure there's no overlap
plt.show()


# %% calculate capacity
def battery_capacity(discharge_data) -> pd.DataFrame:
    capacity = []
    for cycle, key in enumerate(discharge_data):
        discharge_data[f'{key}'].pop("Capacity", None)
        df_cycle = pd.DataFrame.from_dict(discharge_data[f'{key}'])
        # filter by negative current battery including 0
        df_filtered = df_cycle[df_cycle['current_battery'] < 0.1]
        # calculate integral of current over time
        Cap = np.trapz(df_filtered['current_battery'], df_filtered['time']) / 3600
        print(f"**** Discharge Cycle = {cycle} -- Cap = {Cap * -1} ****")
        capacity.append(Cap)
    capacity = np.abs(np.squeeze(np.array(capacity)))

    # create dataframe
    df_capacity = pd.DataFrame({
        'Cycle': range(1, len(capacity) + 1),
        'Capacity': capacity
    })
    return df_capacity


df_capacity_B0005 = battery_capacity(discharge_data_B0005)
df_capacity_B0006 = battery_capacity(discharge_data_B0006)
df_capacity_B0007 = battery_capacity(discharge_data_B0007)
df_capacity_B0018 = battery_capacity(discharge_data_B0018)

df_capacity_B0025 = battery_capacity(discharge_data_B0025)
df_capacity_B0026 = battery_capacity(discharge_data_B0026)
df_capacity_B0027 = battery_capacity(discharge_data_B0027)
df_capacity_B0028 = battery_capacity(discharge_data_B0028)

df_capacity_B0045 = battery_capacity(discharge_data_B0045)
df_capacity_B0046 = battery_capacity(discharge_data_B0046)
df_capacity_B0047 = battery_capacity(discharge_data_B0047)
df_capacity_B0048 = battery_capacity(discharge_data_B0048)

df_capacity_B0049 = battery_capacity(discharge_data_B0049)
df_capacity_B0050 = battery_capacity(discharge_data_B0050)
df_capacity_B0051 = battery_capacity(discharge_data_B0051)
df_capacity_B0052 = battery_capacity(discharge_data_B0052)

df_capacity_B0053 = battery_capacity(discharge_data_B0053)
df_capacity_B0054 = battery_capacity(discharge_data_B0054)
df_capacity_B0055 = battery_capacity(discharge_data_B0055)
df_capacity_B0056 = battery_capacity(discharge_data_B0056)


# %% Caculate Energy

def battery_cumulative_energy(discharge_data) -> pd.DataFrame:
    cumulative_energy = 0  # Initialize cumulative energy
    cumulative_energies = []  # List to hold cumulative energy after each cycle

    for cycle, key in enumerate(discharge_data):
        discharge_data[f'{key}'].pop("Capacity", None)
        df_cycle = pd.DataFrame.from_dict(discharge_data[f'{key}'])
        # Filter by negative current battery including 0
        df_filtered = df_cycle[df_cycle['current_battery'] <= 0]
        # Calculate integral of voltage * current over time to get energy in Watt-seconds
        E = np.trapz(df_filtered['voltage_battery'] * df_filtered['current_battery'], df_filtered['time'])
        # Convert Watt-seconds to Watt-hours (/3600), then to kWh (/1000)
        E_kWh = E / 3600 / 1000
        # Add to cumulative energy
        cumulative_energy += E_kWh
        print(f"**** Discharge Cycle = {cycle} -- Cumulative Energy = {cumulative_energy * -1} kWh ****")
        cumulative_energies.append(cumulative_energy)

    cumulative_energies = np.abs(np.array(cumulative_energies))
    # Create dataframe for cumulative energies
    df_cumulative_energy = pd.DataFrame({
        'Cycle': range(1, len(cumulative_energies) + 1),
        'Cumulative Energy (kWh)': cumulative_energies
    })

    return df_cumulative_energy


df_energy_B0005 = battery_cumulative_energy(discharge_data_B0005)
df_energy_B0006 = battery_cumulative_energy(discharge_data_B0006)
df_energy_B0007 = battery_cumulative_energy(discharge_data_B0007)
df_energy_B0018 = battery_cumulative_energy(discharge_data_B0018)


# %% plot cumulative energy vs capacity
plt.figure()
plt.xlabel('Cumulative Energy (KWh)')
plt.ylabel('Capacity (Ah)')
plt.title(f'Degradation of Measured Capacity B0018')
plt.plot(df_energy_B0018["Cumulative Energy (kWh)"], df_capacity_B0018["Capacity"], linestyle='-', linewidth=1.5)
# plt.plot(df_capacity["Cycle"], df_capacity["Capacity"], marker='.', alpha=0.8)
plt.grid(linestyle='--', alpha=0.7)
plt.show()


# %% Save dataset with capacity

# %% plot capacity vs cycle of one battery
fig, ax = plt.subplots(figsize=(10, 6))
plt.xlabel('Cycles')
plt.ylabel('Measured Capacity (Ah)')
plt.title(f'Degradation of Measured Capacity {1}')
plt.plot(df_capacity_B0005["Cycle"], df_capacity_B0005["Capacity"], linestyle='-', linewidth=1.5)
# plt.plot(df_capacity["Cycle"], df_capacity["Capacity"], marker='.', alpha=0.8)
plt.grid(axis='y', linestyle='--', alpha=0.7)
plt.show()

# %% plot capacity vs cycle of all battery
dataframes = [df_capacity_B0005, df_capacity_B0006, df_capacity_B0007, df_capacity_B0018]
linestyles = ['-', '--', '-.', ':']
colors = ['blue', 'green', 'red', 'purple']  # Feel free to choose your preferred colors

fig, ax = plt.subplots(figsize=(10, 6))

for df, linestyle, color in zip(dataframes, linestyles, colors):
    plt.plot(df["Cycle"], df["Capacity"], linestyle=linestyle, linewidth=1.5, color=color)

plt.xlabel('Cycles')
plt.ylabel('Measured Capacity (Ah)')
plt.title('Degradation of Measured Capacity Over Cycles')
plt.grid(axis='y', linestyle='--', alpha=0.7)
plt.legend(['B0005', 'B0006', 'B0007', 'B0018'], loc='best')  # Update legend labels as per your DataFrame identifiers
plt.show()
# %% plot capacity vs cycle of all battery
dataframes = [df_capacity_B0005, df_capacity_B0006, df_capacity_B0007, df_capacity_B0018]
linestyles = ['-', '--', '-.', ':']
colors = ['blue', 'green', 'red', 'purple']  # Feel free to choose your preferred colors

fig, ax = plt.subplots(figsize=(10, 6))

for df, linestyle, color in zip(dataframes, linestyles, colors):
    plt.plot(df["Cycle"], df["Capacity"], linestyle=linestyle, linewidth=1.5, color=color)

plt.xlabel('Cycles', fontsize=14)
plt.ylabel('Measured Capacity (Ah)', fontsize=14)
plt.title('Degradation of Measured Capacity Over Cycles', fontsize=16)
plt.grid(axis='y', linestyle='--', alpha=0.7)
plt.legend(['B0005', 'B0006', 'B0007', 'B0018'], loc='best', fontsize=14)  # Update legend labels as per your DataFrame identifiers
plt.show()

# %% plot capacity vs cycle of all battery
dataframes = [df_capacity_B0025, df_capacity_B0026, df_capacity_B0027, df_capacity_B0028]
linestyles = ['-', '--', '-.', ':']
colors = ['blue', 'green', 'red', 'purple']  # Feel free to choose your preferred colors

fig, ax = plt.subplots(figsize=(10, 6))

for df, linestyle, color in zip(dataframes, linestyles, colors):
    plt.plot(df["Cycle"], df["Capacity"], linestyle=linestyle, linewidth=1.5, color=color)

plt.xlabel('Cycles')
plt.ylabel('Measured Capacity (Ah)')
plt.title('Degradation of Measured Capacity Over Cycles')
plt.grid(axis='y', linestyle='--', alpha=0.7)
plt.legend(['B0025', 'B0026', 'B0027', 'B0028'], loc='best')  # Update legend labels as per your DataFrame identifiers
plt.show()

# %% plot capacity vs cycle of all battery
dataframes = [df_capacity_B0049, df_capacity_B0050, df_capacity_B0051, df_capacity_B0052]
linestyles = ['-', '--', '-.', ':']
colors = ['blue', 'green', 'red', 'purple']  # Feel free to choose your preferred colors

fig, ax = plt.subplots(figsize=(10, 6))

for df, linestyle, color in zip(dataframes, linestyles, colors):
    plt.plot(df["Cycle"], df["Capacity"], linestyle=linestyle, linewidth=1.5, color=color)

plt.xlabel('Cycles')
plt.ylabel('Measured Capacity (Ah)')
plt.title('Degradation of Measured Capacity Over Cycles')
plt.grid(axis='y', linestyle='--', alpha=0.7)
plt.legend(['B0049', 'B0050', 'B0051', 'B0052'], loc='best')  # Update legend labels as per your DataFrame identifiers
plt.show()

# %% plot capacity vs cycle of all battery
dataframes = [df_capacity_B0053, df_capacity_B0054, df_capacity_B0055, df_capacity_B0056]
linestyles = ['-', '--', '-.', ':']
colors = ['blue', 'green', 'red', 'purple']  # Feel free to choose your preferred colors

fig, ax = plt.subplots(figsize=(10, 6))

for df, linestyle, color in zip(dataframes, linestyles, colors):
    plt.plot(df["Cycle"], df["Capacity"], linestyle=linestyle, linewidth=1.5, color=color)

plt.xlabel('Cycles')
plt.ylabel('Measured Capacity (Ah)')
plt.title('Degradation of Measured Capacity Over Cycles')
plt.grid(axis='y', linestyle='--', alpha=0.7)
plt.legend(['B0053', 'B0054', 'B0055', 'B0056'], loc='best')  # Update legend labels as per your DataFrame identifiers
plt.show()

# %% to know the cycle number
for cycle, cycle_id in enumerate(discharge_data_B0005):
    print(f"cycle {cycle} id: {cycle_id}")

# %% The voltage measurements evolve with the increment of discharge cycles for battery No. 5.

# fig, ax = plt.subplots(figsize=(10, 6))
plt.figure()
plt.xlabel('Time (s)', fontsize=14)
plt.ylabel('Voltage (V)', fontsize=14)
# plt.title(f'Degradation of Measured Capacity {1}')
plt.plot(discharge_data_B0005["125"]["time"], discharge_data_B0005["125"]["voltage_battery"], linestyle='-',
         color='blue', linewidth=1.5)
plt.plot(discharge_data_B0005["201"]["time"], discharge_data_B0005["201"]["voltage_battery"], linestyle='--',
         color='green', linewidth=1.5)
plt.plot(discharge_data_B0005["277"]["time"], discharge_data_B0005["277"]["voltage_battery"], linestyle='-.',
         color='red', linewidth=1.5)
plt.plot(discharge_data_B0005["355"]["time"], discharge_data_B0005["355"]["voltage_battery"], linestyle=':',
         color='purple', linewidth=1.5)
plt.plot(discharge_data_B0005["432"]["time"], discharge_data_B0005["432"]["voltage_battery"], linestyle='dashdot',
         color='orange', linewidth=1.5)
# plt.plot(df_capacity["Cycle"], df_capacity["Capacity"], marker='.', alpha=0.8)
plt.grid(axis='y', linestyle='--', alpha=0.7)
plt.legend(['40 cycles', '60 cycles', '80 cycles', '100 cycles', '120 cycles'], loc='best', fontsize=13)
plt.show()

# %% The current measurements evolve with the increment of discharge cycles for battery No. 5.

# fig, ax = plt.subplots(figsize=(10, 6))
plt.figure()
plt.xlabel('Time (s)', fontsize=14)
plt.ylabel('Current (A)', fontsize=14)
# plt.title(f'Degradation of Measured Capacity {1}')
plt.plot(discharge_data_B0005["125"]["time"], discharge_data_B0005["125"]["current_battery"], linestyle='-',
         color='blue', linewidth=1.5)
plt.plot(discharge_data_B0005["201"]["time"], discharge_data_B0005["201"]["current_battery"], linestyle='--',
         color='green', linewidth=1.5)
plt.plot(discharge_data_B0005["277"]["time"], discharge_data_B0005["277"]["current_battery"], linestyle='-.',
         color='red', linewidth=1.5)
plt.plot(discharge_data_B0005["355"]["time"], discharge_data_B0005["355"]["current_battery"], linestyle=':',
         color='purple', linewidth=1.5)
plt.plot(discharge_data_B0005["432"]["time"], discharge_data_B0005["432"]["current_battery"], linestyle='dashdot',
         color='orange', linewidth=1.5)
# plt.plot(df_capacity["Cycle"], df_capacity["Capacity"], marker='.', alpha=0.8)
plt.grid(axis='y', linestyle='--', alpha=0.7)
plt.legend(['40 cycles', '60 cycles', '80 cycles', '100 cycles', '120 cycles'], loc='best', fontsize=13)
plt.show()
# %% The temperature measurements evolve with the increment of discharge cycles for battery No. 5.

# fig, ax = plt.subplots(figsize=(10, 6))
plt.figure()
plt.xlabel('Time (s)', fontsize=14)
plt.ylabel('Temperature (C)', fontsize=14)
# plt.title(f'Degradation of Measured Capacity {1}')
plt.plot(discharge_data_B0005["125"]["time"], discharge_data_B0005["125"]["temp_battery"], linestyle='-',
         color='blue', linewidth=1.5)
plt.plot(discharge_data_B0005["201"]["time"], discharge_data_B0005["201"]["temp_battery"], linestyle='--',
         color='green', linewidth=1.5)
plt.plot(discharge_data_B0005["277"]["time"], discharge_data_B0005["277"]["temp_battery"], linestyle='-.',
         color='red', linewidth=1.5)
plt.plot(discharge_data_B0005["355"]["time"], discharge_data_B0005["355"]["temp_battery"], linestyle=':',
         color='purple', linewidth=1.5)
plt.plot(discharge_data_B0005["432"]["time"], discharge_data_B0005["432"]["temp_battery"], linestyle='dashdot',
         color='orange', linewidth=1.5)
# plt.plot(df_capacity["Cycle"], df_capacity["Capacity"], marker='.', alpha=0.8)
plt.grid(axis='y', linestyle='--', alpha=0.7)
plt.legend(['40 cycles', '60 cycles', '80 cycles', '100 cycles', '120 cycles'], loc='best', fontsize=13)
plt.show()

# %% to know the cycle number
for cycle, cycle_id in enumerate(charge_data_B0005):
    print(f"cycle {cycle} id: {cycle_id}")
# %% The voltage measurements evolve with the increment of charging cycles for battery No. 5.
# fig, ax = plt.subplots(figsize=(10, 6))
plt.figure()
plt.xlabel('Time (s)')
plt.ylabel('Voltage (V)')
# plt.title(f'Degradation of Measured Capacity {1}')
plt.plot(charge_data_B0005["115"]["time"][:1500], charge_data_B0005["115"]["voltage_battery"][:1500], linestyle='-',
         color='blue', linewidth=1.5)
plt.plot(charge_data_B0005["191"]["time"][:1500], charge_data_B0005["191"]["voltage_battery"][:1500], linestyle='--',
         color='green', linewidth=1.5)
plt.plot(charge_data_B0005["267"]["time"][:1500], charge_data_B0005["267"]["voltage_battery"][:1500], linestyle='-.',
         color='red', linewidth=1.5)
plt.plot(charge_data_B0005["349"]["time"][:1500], charge_data_B0005["349"]["voltage_battery"][:1500], linestyle=':',
         color='purple', linewidth=1.5)
plt.plot(charge_data_B0005["428"]["time"][:1500], charge_data_B0005["428"]["voltage_battery"][:1500],
         linestyle='dashdot',
         color='orange', linewidth=1.5)
# plt.plot(df_capacity["Cycle"], df_capacity["Capacity"], marker='.', alpha=0.8)
plt.grid(axis='y', linestyle='--', alpha=0.7)
plt.legend(['40 cycles', '60 cycles', '80 cycles', '100 cycles', '120 cycles'], loc='best')
plt.show()

# %% The current measurements evolve with the increment of charging cycles for battery No. 5.
# fig, ax = plt.subplots(figsize=(10, 6))
plt.figure()
plt.xlabel('Time (s)')
plt.ylabel('Current (A)')
# plt.title(f'Degradation of Measured Capacity {1}')
plt.plot(charge_data_B0005["115"]["time"][:2500], charge_data_B0005["115"]["current_battery"][:2500], linestyle='-',
         color='blue', linewidth=1.5)
plt.plot(charge_data_B0005["191"]["time"][:2500], charge_data_B0005["191"]["current_battery"][:2500], linestyle='--',
         color='green', linewidth=1.5)
plt.plot(charge_data_B0005["267"]["time"][:2500], charge_data_B0005["267"]["current_battery"][:2500], linestyle='-.',
         color='red', linewidth=1.5)
plt.plot(charge_data_B0005["349"]["time"][:2500], charge_data_B0005["349"]["current_battery"][:2500], linestyle=':',
         color='purple', linewidth=1.5)
plt.plot(charge_data_B0005["428"]["time"][:2500], charge_data_B0005["428"]["current_battery"][:2500],
         linestyle='dashdot',
         color='orange', linewidth=1.5)
# plt.plot(df_capacity["Cycle"], df_capacity["Capacity"], marker='.', alpha=0.8)
plt.grid(axis='y', linestyle='--', alpha=0.7)
plt.legend(['40 cycles', '60 cycles', '80 cycles', '100 cycles', '120 cycles'], loc='best')
plt.show()
# %% The temperature measurements evolve with the increment of charging cycles for battery No. 5.
# fig, ax = plt.subplots(figsize=(10, 6))
plt.figure()
plt.xlabel('Time (s)')
plt.ylabel('Temperature (C)')
# plt.title(f'Degradation of Measured Capacity {1}')
plt.plot(charge_data_B0005["115"]["time"][:2500], charge_data_B0005["115"]["temp_battery"][:2500], linestyle='-',
         color='blue', linewidth=1.5)
plt.plot(charge_data_B0005["191"]["time"][:2500], charge_data_B0005["191"]["temp_battery"][:2500], linestyle='--',
         color='green', linewidth=1.5)
plt.plot(charge_data_B0005["267"]["time"][:2500], charge_data_B0005["267"]["temp_battery"][:2500], linestyle='-.',
         color='red', linewidth=1.5)
plt.plot(charge_data_B0005["349"]["time"][:2500], charge_data_B0005["349"]["temp_battery"][:2500], linestyle=':',
         color='purple', linewidth=1.5)
plt.plot(charge_data_B0005["428"]["time"][:2500], charge_data_B0005["428"]["temp_battery"][:2500], linestyle='dashdot',
         color='orange', linewidth=1.5)
# plt.plot(df_capacity["Cycle"], df_capacity["Capacity"], marker='.', alpha=0.8)
plt.grid(axis='y', linestyle='--', alpha=0.7)
plt.legend(['40 cycles', '60 cycles', '80 cycles', '100 cycles', '120 cycles'], loc='best')
plt.show()

# %% Charging Current of four batteries at the cycle of 100
# cycle 100 id: 349 -> B0005
# cycle 100 id: 349 -> B0006
# cycle 100 id: 349 -> B0007
# cycle 100 id: 239 -> B0018

plt.figure()
plt.xlabel('Time (s)')
plt.ylabel('Current (A)')
# plt.title(f'Degradation of Measured Capacity {1}')
plt.plot(charge_data_B0005["349"]["time"][10:3200], charge_data_B0005["349"]["current_battery"][10:3200], linestyle='-',
         color='blue', linewidth=1.5)
plt.plot(charge_data_B0006["349"]["time"][10:3200], charge_data_B0006["349"]["current_battery"][10:3200],
         linestyle='--',
         color='green', linewidth=1.5)
plt.plot(charge_data_B0007["349"]["time"][10:3200], charge_data_B0007["349"]["current_battery"][10:3200],
         linestyle='-.',
         color='orange', linewidth=1.5)
plt.plot(charge_data_B0018["239"]["time"][10:1400], charge_data_B0018["239"]["current_battery"][10:1400], linestyle=':',
         color='purple', linewidth=1.5)
# plt.plot(df_capacity["Cycle"], df_capacity["Capacity"], marker='.', alpha=0.8)
plt.grid(axis='y', linestyle='--', alpha=0.7)
plt.legend(['B0005', 'B0006', 'B0007', 'B0018'], loc='best')
plt.show()

# %% Create batteries dataframe
path_to_save = "/home/jalcibar/Documents/Dropbox (MGEP)/PhD/PhD Documents/50 - Projects/55 - PHM_2024/Code/Dataset/NASA_Aging_Discharge_Prepro"

# %%% B0005
data_for_df = []
for cycle, (index, data) in enumerate(discharge_data_B0005.items()):
    print(len(data["current_battery"]))
    # Extract lists from the current item
    current_battery = data["current_battery"]
    voltage_battery = data["voltage_battery"]
    temp_battery = data["temp_battery"]
    time = data["time"]

    for i in range(len(current_battery)):
        row_data = {
            "cycle": cycle + 1,
            "current_battery": current_battery[i],
            "voltage_battery": voltage_battery[i],
            "temp_battery": temp_battery[i],
            "time": time[i]
        }
        data_for_df.append(row_data)

# Create DataFrame
df_B0005 = pd.DataFrame(data_for_df)

cap_B0005 = [discharge_data_B0005[cycle]["Capacity"][0] for cycle in discharge_data_B0005.keys()]
cycle_to_capacity_map = {cycle: capacity for cycle, capacity in
                         zip(df_B0005['cycle'].unique(), cap_B0005)}

df_B0005['capacity'] = df_B0005['cycle'].map(cycle_to_capacity_map)

# save dataframe
complete_path = os.path.join(path_to_save, "B0005.xlsx")
df_B0005.to_csv(complete_path, index=False)

# %%% B0006
data_for_df = []
for cycle, (index, data) in enumerate(discharge_data_B0006.items()):
    # Extract lists from the current item
    current_battery = data["current_battery"]
    voltage_battery = data["voltage_battery"]
    temp_battery = data["temp_battery"]
    time = data["time"]

    for i in range(len(current_battery)):
        row_data = {
            "cycle": cycle + 1,
            "current_battery": current_battery[i],
            "voltage_battery": voltage_battery[i],
            "temp_battery": temp_battery[i],
            "time": time[i]
        }
        data_for_df.append(row_data)

# Create DataFrame
df_B0006 = pd.DataFrame(data_for_df)
cap_B0006 = [discharge_data_B0006[cycle]["Capacity"][0] for cycle in discharge_data_B0006.keys()]
cycle_to_capacity_map = {cycle: capacity for cycle, capacity in
                         zip(df_B0006['cycle'].unique(), cap_B0006)}
df_B0006['capacity'] = df_B0006['cycle'].map(cycle_to_capacity_map)

# save dataframe
complete_path = os.path.join(path_to_save, "B0006.xlsx")
df_B0006.to_csv(complete_path, index=False)

# %%% B0007
data_for_df = []
for cycle, (index, data) in enumerate(discharge_data_B0007.items()):
    # Extract lists from the current item
    current_battery = data["current_battery"]
    voltage_battery = data["voltage_battery"]
    temp_battery = data["temp_battery"]
    time = data["time"]

    for i in range(len(current_battery)):
        row_data = {
            "cycle": cycle + 1,
            "current_battery": current_battery[i],
            "voltage_battery": voltage_battery[i],
            "temp_battery": temp_battery[i],
            "time": time[i]
        }
        data_for_df.append(row_data)

# Create DataFrame
df_B0007 = pd.DataFrame(data_for_df)
cap_B0007 = [discharge_data_B0007[cycle]["Capacity"][0] for cycle in discharge_data_B0007.keys()]
cycle_to_capacity_map = {cycle: capacity for cycle, capacity in
                         zip(df_B0007['cycle'].unique(), cap_B0007)}
df_B0007['capacity'] = df_B0007['cycle'].map(cycle_to_capacity_map)

# save dataframe
complete_path = os.path.join(path_to_save, "B0007.xlsx")
df_B0007.to_csv(complete_path, index=False)

# %%% B0018
data_for_df = []
for cycle, (index, data) in enumerate(discharge_data_B0018.items()):
    # Extract lists from the current item
    current_battery = data["current_battery"]
    voltage_battery = data["voltage_battery"]
    temp_battery = data["temp_battery"]
    time = data["time"]

    for i in range(len(current_battery)):
        row_data = {
            "cycle": cycle + 1,
            "current_battery": current_battery[i],
            "voltage_battery": voltage_battery[i],
            "temp_battery": temp_battery[i],
            "time": time[i]
        }
        data_for_df.append(row_data)

# Create DataFrame
df_B0018 = pd.DataFrame(data_for_df)
cap_B0018 = [discharge_data_B0018[cycle]["Capacity"][0] for cycle in discharge_data_B0018.keys()]
cycle_to_capacity_map = {cycle: capacity for cycle, capacity in
                         zip(df_B0018['cycle'].unique(), cap_B0018)}
df_B0018['capacity'] = df_B0018['cycle'].map(cycle_to_capacity_map)

# save dataframe
complete_path = os.path.join(path_to_save, "B0018.xlsx")
df_B0018.to_csv(complete_path, index=False)

# %%% B0049
data_for_df = []
for cycle, (index, data) in enumerate(discharge_data_B0049.items()):
    # Extract lists from the current item
    current_battery = data["current_battery"]
    voltage_battery = data["voltage_battery"]
    temp_battery = data["temp_battery"]
    time = data["time"]

    for i in range(len(current_battery)):
        row_data = {
            "cycle": cycle + 1,
            "current_battery": current_battery[i],
            "voltage_battery": voltage_battery[i],
            "temp_battery": temp_battery[i],
            "time": time[i]
        }
        data_for_df.append(row_data)

# Create DataFrame
df_B0049 = pd.DataFrame(data_for_df)
cap_B0049 = [discharge_data_B0049[cycle]["Capacity"][0] for cycle in discharge_data_B0049.keys()]
cycle_to_capacity_map = {cycle: capacity for cycle, capacity in
                         zip(df_B0049['cycle'].unique(), cap_B0049)}
df_B0049['capacity'] = df_B0049['cycle'].map(cycle_to_capacity_map)

# save dataframe
complete_path = os.path.join(path_to_save, "B0049.xlsx")
df_B0049.to_csv(complete_path, index=False)

# %%% B0050
data_for_df = []
for cycle, (index, data) in enumerate(discharge_data_B0050.items()):
    # Extract lists from the current item
    current_battery = data["current_battery"]
    voltage_battery = data["voltage_battery"]
    temp_battery = data["temp_battery"]
    time = data["time"]

    for i in range(len(current_battery)):
        row_data = {
            "cycle": cycle + 1,
            "current_battery": current_battery[i],
            "voltage_battery": voltage_battery[i],
            "temp_battery": temp_battery[i],
            "time": time[i]
        }
        data_for_df.append(row_data)

# Create DataFrame
df_B0050 = pd.DataFrame(data_for_df)
cap = []
for cycle in discharge_data_B0050.keys():
    print(cycle)
    cap.append(discharge_data_B0050[cycle]["Capacity"][0])
cap_B0050 = [discharge_data_B0050["0"]["Capacity"][0] for cycle in discharge_data_B0050.keys()]
cycle_to_capacity_map = {cycle: capacity for cycle, capacity in
                         zip(df_B0050['cycle'].unique(), cap_B0050)}
df_B0050['capacity'] = df_B0050['cycle'].map(cycle_to_capacity_map)

# save dataframe
complete_path = os.path.join(path_to_save, "B0050.xlsx")
df_B0050.to_csv(complete_path, index=False)

# %%% B0051
data_for_df = []
for cycle, (index, data) in enumerate(discharge_data_B0051.items()):
    # Extract lists from the current item
    current_battery = data["current_battery"]
    voltage_battery = data["voltage_battery"]
    temp_battery = data["temp_battery"]
    time = data["time"]

    for i in range(len(current_battery)):
        row_data = {
            "cycle": cycle + 1,
            "current_battery": current_battery[i],
            "voltage_battery": voltage_battery[i],
            "temp_battery": temp_battery[i],
            "time": time[i]
        }
        data_for_df.append(row_data)

# Create DataFrame
df_B0051 = pd.DataFrame(data_for_df)
cap_B0051 = [discharge_data_B0051[cycle]["Capacity"][0] for cycle in discharge_data_B0051.keys()]
cycle_to_capacity_map = {cycle: capacity for cycle, capacity in
                         zip(df_B0051['cycle'].unique(), cap_B0051)}
df_B0051['capacity'] = df_B0051['cycle'].map(cycle_to_capacity_map)

# save dataframe
complete_path = os.path.join(path_to_save, "B0051.xlsx")
df_B0051.to_csv(complete_path, index=False)

# %%% B0052
data_for_df = []
for cycle, (index, data) in enumerate(discharge_data_B0052.items()):
    # Extract lists from the current item
    current_battery = data["current_battery"]
    voltage_battery = data["voltage_battery"]
    temp_battery = data["temp_battery"]
    time = data["time"]

    for i in range(len(current_battery)):
        row_data = {
            "cycle": cycle + 1,
            "current_battery": current_battery[i],
            "voltage_battery": voltage_battery[i],
            "temp_battery": temp_battery[i],
            "time": time[i]
        }
        data_for_df.append(row_data)

# Create DataFrame
df_B0052 = pd.DataFrame(data_for_df)
cap_B0052 = [discharge_data_B0052[cycle]["Capacity"][0] for cycle in discharge_data_B0052.keys()]
cycle_to_capacity_map = {cycle: capacity for cycle, capacity in
                         zip(df_B0052['cycle'].unique(), cap_B0052)}
df_B0052['capacity'] = df_B0052['cycle'].map(cycle_to_capacity_map)

# save dataframe
complete_path = os.path.join(path_to_save, "B0052.xlsx")
df_B0052.to_csv(complete_path, index=False)
# %% preprocessing for all cycle same length


# %% Concatenate all dataframes
df_B0005['id'] = 'B0005'
df_B0006['id'] = 'B0006'
df_B0007['id'] = 'B0007'
df_B0018['id'] = 'B0018'

# Concatenate all dataframes into one
df_all = pd.concat([df_B0005, df_B0006, df_B0007, df_B0018], ignore_index=True)

# save dataframe
complete_path = os.path.join(path_to_save, "dataset.xlsx")
df_all.to_csv(complete_path, index=False)
