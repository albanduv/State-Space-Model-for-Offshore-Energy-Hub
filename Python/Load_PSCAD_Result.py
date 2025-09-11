# -*- coding: utf-8 -*-
"""
Created on Wed Jan 15 16:02:37 2025

@author: ajdu
"""

import os
import numpy as np
import re


def load_pscad_results(inf_file, out_file_template):
    """
    Processes PSCAD simulation results and extracts time, currents, voltages, P, and Q.

    Parameters:
        inf_file (str): Path to the PSCAD .inf file.
        out_file_template (str): Template path for the PSCAD .out files.

    Returns:
        dict: Dictionary containing time, currents, voltages, P, and Q.
    """
    variable_names = {}
    with open(inf_file, 'r') as f:
        for line in f:
            if line.startswith("PGB"):
                index = int(line.split('(')[1].split(')')[0])  # Extract index
                match = re.search(r'Desc="([^"]+)"', line)
                if match:
                    desc = match.group(1)
                    variable_names[index] = desc

    # Total number of variables
    total_variables = len(variable_names)

    variables_per_file = 10
    num_files = (total_variables + variables_per_file - 1) // variables_per_file  # Ceiling division

    # Initialize dictionaries to store time, currents, and voltages
    P_WF = {}
    Q_WF = {}
    P_conv = {}
    Q_conv = {}
    Pdc_conv1 = {}
    Pdc_conv3 = {}
    
    time = None  # Initialize to store time from the first file

    current_index = 1  # This will be used to match the variable_names with data
    for file_num in range(1, num_files + 1):
        out_file = out_file_template.format(file_num)  # Format the filename

        if os.path.exists(out_file):
            # data = np.genfromtxt(out_file, invalid_raise=False)
            data = np.genfromtxt(out_file, delimiter=None, invalid_raise=False)
            if time is None:
                time = data[:, 0]  # Store time from the first file

            # Process the data for each variable in the current file (up to 9 per file)
            for i in range(1, min(variables_per_file + 1, data.shape[1])):
                if current_index in variable_names:
                    desc = variable_names[current_index]
                    if desc == 'P_inst_WF':
                        P_WF[desc] = data[:, i]  # Store active power data
                    elif desc == 'Q_inst_WF':
                        Q_WF[desc] = data[:, i]  # Store reactive power data
                    elif desc == 'P_inst_conv':
                        P_conv[desc] = data[:, i]  # Store reactive power data
                    elif desc == 'Q_inst_conv':
                        Q_conv[desc] = data[:, i]  # Store reactive power data
                    elif desc == 'Pdc_conv1':
                        Pdc_conv1[desc] = data[:, i]  # Store reactive power data
                    elif desc == 'Pdc_conv3':
                        Pdc_conv3[desc] = data[:, i]  # Store reactive power data
                current_index += 1
                
                
    return {
        "time": time,
        "P_WF": P_WF,
        "Q_WF": Q_WF,
        "P_conv": P_conv,
        "Q_conv": Q_conv,
        "Pdc_conv1": Pdc_conv1,
        "Pdc_conv3": Pdc_conv3,
        }
