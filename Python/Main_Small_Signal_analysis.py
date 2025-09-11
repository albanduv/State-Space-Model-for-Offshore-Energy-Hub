# -*- coding: utf-8 -*-
"""
Created on Fri Sep 20 09:56:56 2024

@author: ajdu
"""
# ======================== PACKAGES ========================
import PowerFlow_46710 as pf # import Power Flow functions
import LoadNetworkData
import matplotlib.pyplot as plt
import numpy as np
import os, sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from CCM import ComponentConnectionMethod
import Models as mdl
import System_to_excel as StE
from numpy import linalg as LA
import time


# Param_list = np.linspace(-0.6, 0.6, 20)/4
Param_list = np.linspace(1.5, 2, 1)
# Param_list = np.logspace(-2, -1, 10)
Plot_ALL = True

# ======================== System for Power Flow ======================== 

Snom = 1000e6
Vnom300, Vnom66, Vnom400, VnomDC = 300e3, 66e3, 400e3, 525e3

V_LG_peak = Vnom300 * np.sqrt(2/3)
Idc = Snom / VnomDC
ZbaseDC = VnomDC**2 / Snom

Zb300 = Vnom300**2 / Snom
Zb400 = Vnom400**2 / Snom
Zb66 = Vnom66**2 / Snom
Ib = Snom / (np.sqrt(3) * Vnom300)

Fnom = 50
Wb = 2 * np.pi * Fnom
tb = 1 / Wb
Wpu = 1


lnd = LoadNetworkData.LoadNetworkData()

all_eigenvalues = []
participation_factors = []  # Store participation factors


for count, Param__ in enumerate(Param_list):
    # ======================== CONNECTION FLAGS ========================
    AC_connection = False
    DC_connection = True

    # ======================== COMPONENT PARAMETERS ========================
    # Transformers (400kV)
    R_trans_WF_pu = 0.0
    L_trans_WF_pu = 0.1

    R_trans_conv_pu = 0.015
    L_trans_conv_pu = 0.15


    # 66kV Cable Parameters
    R_line, L_Line, C_Line = 0.018904, 0.000212, 46e-6 / 2
    R_line_pu = R_line / Zb66
    L_Line_pu = Wb * L_Line / Zb66
    C_pu = C_Line * Wb * Zb66

    # DC Line Parameters
    C_LineDC = 1e-6
    C_MMC = 2800e-6
    Ldc = 0.015
    Rdc = 1

    CDC_pu = C_LineDC * Wb * ZbaseDC
    CMMC_pu = C_MMC * Wb * ZbaseDC
    Ldc_pu = Wb * Ldc / ZbaseDC
    Rdc_pu = Rdc / ZbaseDC

    # Interconnector (DC)
    Length_inter_DC = 1
    R_inter_DC = 0.03 * Length_inter_DC
    L_inter_DC = 0.004 * Length_inter_DC
    C_inter_DC = 0.3e-6 * Length_inter_DC

    R_inter_DC_pu = R_inter_DC / ZbaseDC
    L_inter_DC_pu = Wb * L_inter_DC / ZbaseDC
    C_inter_DC_pu = C_inter_DC * Wb * Zb400

    # Interconnector (AC)
    R_inter = 0.03
    L_inter = 0.004
    C_inter = 0.3e-6

    R_inter_pu = R_inter / Zb400
    L_inter_pu = Wb * L_inter / Zb400
    C_inter_pu = C_inter * Wb * Zb400

    # PSCAD Scaling
    R_line_300kV = R_line * (Vnom300 / Vnom66)**2
    L_line_300kV = L_Line * (Vnom300 / Vnom66)**2
    C_line_300kV = C_Line * (Vnom66 / Vnom300)**2
    C_line_400kV = C_Line * (66 / 400)**2

    # Converter Parameters
    R_Src = 0.0005
    L_Src = 0.05 + 0.00225
    R_Src_pu = R_Src / Zb300
    L_Src_pu = Wb * L_Src / Zb300 + 0.01

    # WF Converter Parameters
    R_WF = 0.0005
    L_WF = 0.002
    R_WF_pu = R_WF / Zb66
    L_WF_pu = Wb * L_WF / Zb66

    # ======================== SYSTEM SETUP ========================
    n_WF = 4  # Wind farms
    n_off = 4  # Offshore converters
    D1, D2, D3, D4 = 0.02, 0.02, 0.05, 0.05
    Droop = np.array([D1, D2, D3, D4])
    t_step = 2.

    # Scenario control
    VOLTAGE_STEP = True
    PHASE_JUMP = False

    # Input/Output configuration
    # input_System = [f'Pref{7}', f'Pref{8}', f'Pref{9}', f'Pref{10}']
    input_System = ['PrefDC2', 'PrefDC4', 'PrefDC6', 'PrefDC8']
    # output_System = ['Id31', 'Iq31', f'ThetaPLL{n_off+5}', 'P_conv2', 'Q_conv5', 'VD1', 'VQ1',
    #                  f'P_WF{n_off+5}', f'OmegaPLL{n_off+5}', f'Q_WF{n_off+5}', 'VDC1', 'IDC1', 'IDC51', 'VDC5','Pdc2','Pdc6']
    output_System = ['P_conv3', 'Q_conv3', f'P_WF{7}', f'Q_WF{7}', 'Pdc2', 'Pdc4']

    Pref, Qref = -0.2, 0.0

    print('P_WF =', Pref)
    print('Q_WF =', Qref)

    # ======================== POWER FLOW ========================
    file_path = 'converter_and_system.xlsx'
    lnd = LoadNetworkData.LoadNetworkData()
    use_second_bus = (n_WF > 2 or n_off > 2)

    # Define AC grid: lines, loads, gens
    for i in range(n_WF):
        busbar = 1 if i < 2 else 2
        bus_idx = i + n_off + (3 if use_second_bus else 2)
        lnd.add_line(busbar, bus_idx, R_line_pu + R_trans_WF_pu, L_Line_pu + L_trans_WF_pu, name=f'Line WF {i+1}', b=C_pu)
        lnd.add_load(bus_idx, Pref, Qref)

    for i in range(n_off):
        busbar = 1 if i < 2 else 2
        bus_idx = i + (3 if use_second_bus else 2)
        lnd.add_line(bus_idx, busbar, R_trans_conv_pu, L_trans_conv_pu, name=f'Transfo {i+1}', b=0)
        lnd.add_gen(bus_idx, 0, 0, v=1, theta=1)

    if AC_connection and use_second_bus:
        lnd.add_line(1, 2, R_inter_pu, L_inter_pu, name='Tie Line Bus 1-2', b=C_inter_pu)


    # Run power flow
    max_iter, err_tol = 30, 1e-6
    lnd.build()
    lnd.draw()

    V, success, n, J = pf.PowerFlowNewton(lnd.Ybus, lnd.Sbus, lnd.V0, lnd.pv_index, lnd.pq_index, max_iter, err_tol)
    V = V * np.exp(-1j * np.angle(V[0]))  # Angle shift reference

    if success:
        bus, branch = pf.DisplayResults(V, lnd, Print=False)

    # ======================== DC POWER FLOW ========================
    lndDC = LoadNetworkData.LoadNetworkData(f=0)
    for i in range(n_off):
        conv_bus = 2 * i + 1
        onsh_bus = 2 * i + 2
        Prefconv = bus['Generation', 'P'][(i + 3) if use_second_bus else (i + 2)]
        
        lndDC.add_line(conv_bus, onsh_bus, Rdc_pu, 0, name=f'Line WF {i+1}', b=CDC_pu)
        lndDC.add_load(conv_bus, Prefconv, 0)
        lndDC.add_gen(onsh_bus, 0, 0, v=1, theta=1)

    if DC_connection:
        lndDC.add_line(3, 7, R_inter_DC_pu, 0, name='DC Inter 1', b=C_inter_DC_pu)
        lndDC.add_line(1, 5, R_inter_DC_pu, 0, name='DC Inter 2', b=C_inter_DC_pu)

    lndDC.build()
    lnd.draw()

    Vdc, successDC, nDC, JDC = pf.PowerFlowNewton(lndDC.Ybus, lndDC.Sbus, lndDC.V0, lndDC.pv_index, lndDC.pq_index, max_iter, err_tol)
    busDC, branchDC = pf.DisplayResults(Vdc, lndDC, Print=False)


    #%%
    # ======================== SYSTEM MODEL CONSTRUCTION ========================
    SS_list = []


    hub = mdl.AC_bus(lnd=lnd, bus=1, V=bus['Voltage', 'Magn.'][1] * np.exp(1j*bus['Voltage', 'Angle'][1]*np.pi/180), Convbus=False)

    SS_list.append(hub)

    if use_second_bus:
        if AC_connection:
            InterConnector = mdl.ac_lineV2(fr=1, to=2, L=L_inter_pu, R=R_inter_pu,
                                        Vfr=bus['Voltage', 'Magn.'][1] * np.exp(1j*bus['Voltage', 'Angle'][1]*np.pi/180),
                                        Vto=bus['Voltage', 'Magn.'][2] * np.exp(1j*bus['Voltage', 'Angle'][2]*np.pi/180))
            SS_list.append(InterConnector)   
        
        hub2 = mdl.AC_bus(lnd=lnd, bus=2, V=bus['Voltage', 'Magn.'][2] * np.exp(1j*bus['Voltage', 'Angle'][2]*np.pi/180), Convbus=False)
        SS_list.append(hub2)


    for i in range(n_off):
        bus_idx = i+3 if use_second_bus else i+2
        busDC_idx = 2*i+1 
        busbar = 1 if i < 2 else 2
        busOnsh_idx = 2*i+1 
        conv = mdl.GFM_PSCAD(bus=bus_idx,
                            busDC=busDC_idx, Vdc=busDC['Voltage', 'Magn.'][busDC_idx],
                            R=R_Src_pu, L=L_Src_pu, 
                            Rv=0.04, Lv=0.4,
                            V=bus['Voltage', 'Magn.'][bus_idx] * np.exp(1j*bus['Voltage', 'Angle'][bus_idx]*np.pi/180), 
                            S=(bus['Generation', 'P'][bus_idx] + 1j*bus['Generation', 'Q'][bus_idx]),
                            Kpvc=1, Kivc=1/0.02, Kpcc = 1, Kicc = 1/0.005,
                            Pd = Droop[i])
        SS_list.append(conv)
        
        Transfo = mdl.Transfo(fr=busbar, to=bus_idx, L=L_trans_conv_pu, R=R_trans_conv_pu)
        SS_list.append(Transfo)   
        
        
        busDCoff = mdl.DC_bus(lnd=lndDC, R=0/ZbaseDC, bus=busDC_idx, V=busDC['Voltage', 'Magn.'][busDC_idx])
        SS_list.append(busDCoff) 
        
        ConvOnsh = mdl.VdcQ_v2(bus=busOnsh_idx,
                            busDC=busDC_idx+1, Vdc=busDC['Voltage', 'Magn.'][busDC_idx+1],
                            R=R_Src_pu, L=L_Src_pu, 
                            S=-busDC['Generation', 'P'][busDC_idx+1],
                            Kp_pll=50, Ki_pll=1/0.03, Kp_OL = 1, Ki_OL = 1/0.02, Kp = 1, Ki = 1/0.005,
                            Droop = -0.1)   
        SS_list.append(ConvOnsh)   
        
        
        

        DCline = mdl.dc_linev2(fr=busDC_idx, to=busDC_idx+1, R=Rdc_pu, L=Ldc_pu, Vfr=busDC['Voltage', 'Magn.'][busDC_idx], Vto=1)
        SS_list.append(DCline)

        busDConsh = mdl.DC_bus(lnd=lndDC, R=0./ZbaseDC, bus=busDC_idx+1, V=1,Cbus=CMMC_pu+CDC_pu)
        SS_list.append(busDConsh)

    if DC_connection:  
        DCinterpos = mdl.dc_linev2(fr=1, to=5, R=R_inter_DC_pu, L=L_inter_DC_pu, Vfr=busDC['Voltage', 'Magn.'][1], Vto=busDC['Voltage', 'Magn.'][5])
        DCinterneg = mdl.dc_linev2(fr=3, to=7, R=R_inter_DC_pu, L=L_inter_DC_pu, Vfr=busDC['Voltage', 'Magn.'][3], Vto=busDC['Voltage', 'Magn.'][7])
        SS_list.append(DCinterpos)
        SS_list.append(DCinterneg)


    for i in range(n_WF):
        busbar = 1 if i < 2 else 2
        bus_idx = i+n_off+ (3 if use_second_bus else 2)
        
        busAC = mdl.AC_bus(lnd=lnd, bus=bus_idx, V=bus['Voltage', 'Magn.'][bus_idx] * np.exp(1j*bus['Voltage', 'Angle'][bus_idx]*np.pi/180), Convbus=True)
      
        
        conv = mdl.PowerSourcev6(
            bus=bus_idx,
            V=bus['Voltage', 'Magn.'][bus_idx] * np.exp(1j*bus['Voltage', 'Angle'][bus_idx]*np.pi/180), 
            S=-(bus['Load', 'P'][bus_idx] + 1j*bus['Load', 'Q'][bus_idx]),
            Rt = R_WF_pu, Lt = L_WF_pu, 
            Kp_pll = 50, Ki_pll = 1/0.03,
            Kp = 10, Ki = 1/0.01,
            Kp_p=0.3, Ki_p=1/0.05,
            Kp_q=0.3, Ki_q=1/0.05)
        
        Line = mdl.ac_lineV2(fr=busbar, to=bus_idx, L=L_Line_pu + L_trans_WF_pu, R=R_line_pu + R_trans_WF_pu,
                                    Vfr=bus['Voltage', 'Magn.'][busbar] * np.exp(1j*bus['Voltage', 'Angle'][busbar]*np.pi/180),
                                    Vto=bus['Voltage', 'Magn.'][bus_idx] * np.exp(1j*bus['Voltage', 'Angle'][bus_idx]*np.pi/180))
        
        SS_list.append(conv)
        SS_list.append(busAC)
        SS_list.append(Line)
        
        

    # ======================== EXPORT AND ANALYSIS ========================
    StE.write_to_excel_and_print(SS_list, file_path, input_System, output_System, bus, branch, n_off, n_WF, lnd, Print=True)

    names = [state for comp in SS_list for state in comp.get_state_names()]
    ccm = ComponentConnectionMethod(file_path)
    eigenvalues, phi = LA.eig(ccm.F)
    psi = np.linalg.inv(phi)
    print('system eigenvalues', eigenvalues)

    # Modal analysis
    sigma = eigenvalues.real
    omega = eigenvalues.imag
    Frequency = omega / (2 * np.pi)
    Damping = -sigma / np.sqrt(sigma**2 + omega**2)
    P_2 = phi*psi.T


    for i in range(len(eigenvalues)):
        P_2[:, i] = P_2[:, i]/np.max(P_2[:, i])


    reference_pf=P_2
    all_eigenvalues.append(eigenvalues)  # Save eigenvalues for debugging
    time.sleep(1)
    
   
  
#%%
# Computation of the damping line
omega = np.linspace(-max(np.max(np.imag(arr))*Wb for arr in all_eigenvalues), 0, 10)
damping = -0.025
sigma_neg = omega/(np.sqrt(1/damping**2-1))
sigma_pos = omega/(np.sqrt(1/damping**2-1))
  
    
# Flatten data for plotting
eigen_real = []
eigen_imag = []
params = []
eigen_real2 = []
eigen_imag2 = []
params2 = []


if Plot_ALL:

    for idx, eigen_set in enumerate(all_eigenvalues):
        eigen_real2.extend([eig.real for eig in eigen_set])
        eigen_imag2.extend([eig.imag for eig in eigen_set])
        params2.extend([Param_list[idx]] * len(eigen_set))
    
    
    plt.figure(figsize=(10, 8))

    scatter = plt.scatter([num * Wb for num in eigen_real2], [num * Wb for num in eigen_imag2], c=params2, cmap='viridis', s=50)
    # scatter = plt.scatter(eigen_real2,eigen_imag2,edgecolors='k',c=params2,cmap='viridis', s=50,norm='log')

    # Add color bar
    cbar = plt.colorbar(scatter)
    cbar.set_label('DC cable length', fontsize=12)
    plt.plot(sigma_neg, omega, color="b")
    plt.plot(sigma_neg, -omega, color="b")
    
    # Plot settings
    plt.title("DC connected hubs", fontsize=14)
    plt.xlabel("Real Part", fontsize=12)
    plt.ylabel("Imaginary Part", fontsize=12)
    plt.grid(True)
    plt.axhline(0, color='black', linewidth=0.8, linestyle='--')
    plt.axvline(0, color='black', linewidth=0.8, linestyle='--')
    
    plt.show()
    
    
    
    
def find_eigenvalues_in_range(eigenvalues, real_range, imag_range):
    real_part = np.real(eigenvalues)
    imag_part = np.imag(eigenvalues)

    # Find indices where eigenvalues are within the given range
    mask = ((real_part >= real_range[0]) & (real_part <= real_range[1]) & 
            (imag_part >= imag_range[0]) & (imag_part <= imag_range[1]))

    selected_eigenvalues = eigenvalues[mask]
    indices = np.where(mask)[0]  # Get indices of selected eigenvalues

    return selected_eigenvalues, indices

#%%

real_range = (0, 50)  # Example: real part between -0.5 and 0.1
imag_range = (-1, 1)   # Example: imaginary part between 2.0 and 3.5

selected_eigenvalues, indices = find_eigenvalues_in_range(eigenvalues * Wb, real_range, imag_range)

print("Selected Eigenvalues:", selected_eigenvalues)
print("Indices in Eigenvalue List:", indices)


# Assume P_2 is your 98x98 NumPy array
# Define the mode indices (assuming 0-based index)
modes = indices

# Extract relevant data for the three modes
P_selected = P_2[:, modes]  # Shape will be (98, 3)

# Find indices where any participation factor is greater than 0.65
mask = (P_selected > 0.05).any(axis=1)

# Filter states and get corresponding names
P_filtered = P_selected[mask]
state_names = np.array(names)[mask]  # Use names instead of indices

# Plot the data
x_labels = state_names  # State names for labeling
bar_width = 0.25
x = np.arange(len(x_labels))

fig, ax = plt.subplots(figsize=(12, 6))

# Define colors for each mode
colors = ['#1f77b4', '#ff7f0e', '#2ca02c']

# Plot bars for each mode
for i, mode in enumerate(modes):
    ax.bar(x + i * bar_width, P_filtered[:, i], width=bar_width, label=f'Modes {mode}, {mode+1}', color=colors[i])

# Formatting
ax.set_xlabel("States", fontsize=15)
ax.set_ylabel("Participation Factor", fontsize=15)
ax.set_xticks(x + bar_width)
ax.set_xticklabels(x_labels, rotation=90, ha="right", fontsize=15)  # Rotate for readability
ax.tick_params(axis='y', labelsize=15)  # Increase y-tick font size
ax.legend(fontsize=14)  # Increase legend font size

plt.show()



