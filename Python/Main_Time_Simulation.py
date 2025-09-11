# -*- coding: utf-8 -*-
"""
Created on Tue Jul  1 10:30:21 2025

@author: ajdu
"""
# ======================== IMPORTS ========================
import os, sys
import numpy as np
import matplotlib.pyplot as plt
# import pandas as pd
from scipy.integrate import solve_ivp
from numpy import linalg as LA
import PowerFlow_46710 as pf
import LoadNetworkData
from CCM import ComponentConnectionMethod
import Models as mdl
import System_to_excel as StE
from Load_PSCAD_Result import load_pscad_results

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# ======================== SYSTEM BASE VALUES ========================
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
C_MMC = 36.8e-6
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
R_Src = 0.000
L_Src = 0.05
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
D1, D2, D3, D4 = 0.05, 0.05, 0.05, 0.05
Droop = np.array([D1, D2, D3, D4])
t_step = 2.5

# Scenario control
VOLTAGE_STEP = True
PHASE_JUMP = False

# Input/Output configuration
# input_System = [f'Pref{7}', f'Pref{8}', f'Pref{9}', f'Pref{10}']
input_System = ['PrefDC2', 'PrefDC4', 'PrefDC6', 'PrefDC8']
output_System = ['P_conv3', 'Q_conv3', f'P_WF{7}', f'Q_WF{7}', 'Pdc2', 'Pdc6']


# ======================== LOAD PSCAD DATA ========================
inf_file = r"PSCAD\MMC_HalfB_bipole_DC_BRK.gf46\MMC.inf"
out_file_template = r"PSCAD\MMC_HalfB_bipole_DC_BRK.gf46\MMC_{:02d}.out"


results = load_pscad_results(inf_file, out_file_template)
time = results["time"]
P_conv_PSCAD = results["P_conv"]["P_inst_conv"]
Q_conv_PSCAD = results["Q_conv"]["Q_inst_conv"]
P_WF_PSCAD   = results["P_WF"]["P_inst_WF"]
Q_WF_PSCAD   = results["Q_WF"]["Q_inst_WF"]
P_conv1_PSCAD   = results["Pdc_conv1"]["Pdc_conv1"]/1e3
P_conv3_PSCAD   = results["Pdc_conv3"]["Pdc_conv3"]/1e3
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
                        Droop = 0.1)   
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

# Mode shape normalization
P_matrix = phi @ psi.T
P_matrix = np.array([col / np.max(col) for col in P_matrix.T]).T


#%% Voltage step

if VOLTAGE_STEP:
    t_init = t_step-0.1
    t_end = t_step+1
    T_step = 1e-6
    
    t_span = (t_init/tb, t_end/tb)
    t_eval = np.linspace(*t_span, round((t_end-t_init)/T_step))  # Time points where the solution is evaluated
    
    Vstep = 0.1

    def input_function(t):
        return [Vstep,Vstep,-Vstep,-Vstep] if ((t > t_step/tb) & (t < 20/tb)) else [0,0,0,0]
    
    # Initial conditions
    x0 = np.zeros(len(names))
    
    # System of differential equations
    def system_equations_ccm(t, x):
        u = input_function(t)
        return ccm.F @ x + ccm.G @ u

    # Solve the system
    solution_ccm = solve_ivp(system_equations_ccm, t_span, x0, t_eval=t_eval, method='RK45')
    
    inputfct = [input_function(t) for t in solution_ccm.t]
    inputfct = np.transpose(inputfct)
    Iconv = ccm.H @ solution_ccm.y +  ccm.J @ inputfct
    
    #%%
    
    plt.figure(figsize=(6, 5))
    
    #First plot: Wind Farm P
    plt.subplot(2, 2, 1)
    plt.xlim([t_step-0.05, t_step+1])
    plt.ylim([-Pref-0.01, -Pref+0.07])
    plt.plot(time, P_WF_PSCAD, label='EMT')   
    plt.plot(solution_ccm.t*tb, Iconv[2]-Pref, label='SSM')
    plt.grid()
    plt.legend(fontsize=12)
    # plt.ylabel('Active Power [pu]',fontsize=12)
    # plt.title('WF Active Power')    
    
    
    #Second plot: Wind Farm Q
    plt.subplot(2, 2, 2)
    plt.xlim([t_step-0.05, t_step+1])
    plt.ylim([-0.01, 0.01])
    plt.plot(time, Q_WF_PSCAD, label='EMT')   
    plt.plot(solution_ccm.t*tb, Iconv[3]-Qref, label='SSM')
    ax = plt.gca()
    ax.yaxis.tick_right()
    ax.yaxis.set_label_position("right")
    plt.grid()
    plt.legend(fontsize=12)
    # plt.ylabel('Reactive Power [pu]',fontsize=12)
    # plt.title('WF Reactive Power')        
    
    
    #First plot: HVDC Converter P
    plt.subplot(2, 2, 3) 
    mask = (time >= t_step - 0.2) & (time <= t_step )
    Pconv0 = P_conv_PSCAD[mask].mean()    
    plt.xlim([t_step-0.05, t_step+1])
    plt.ylim([-0.3, -0.16])
    plt.plot(time, P_conv_PSCAD, label='EMT')   
    plt.plot(solution_ccm.t*tb, Iconv[0]+Pconv0, label='SSM')
    plt.grid()
    plt.legend(fontsize=12)
    plt.xlabel('Time [s]',fontsize=12)
    # plt.ylabel('Active Power [pu]',fontsize=12)
    # plt.title('HVDC Active Power')  
    
    
    #Second plot: HVDC Converter Q    
    plt.subplot(2, 2, 4) 
    plt.xlim([t_step-0.05, t_step+1])
    mask = (time >= t_step - 0.2) & (time <= t_step )
    Qconv0 = Q_conv_PSCAD[mask].mean()
    plt.ylim([-0.06, -0.005])
    plt.plot(time, Q_conv_PSCAD, label='EMT')   
    plt.plot(solution_ccm.t*tb, Iconv[1]+Qconv0, label='SSM')
    ax = plt.gca()
    ax.yaxis.tick_right()
    ax.yaxis.set_label_position("right")
    plt.grid()
    plt.legend(fontsize=12)
    plt.xlabel('Time [s]',fontsize=12)
    # plt.ylabel('Reactive Power [pu]',fontsize=12)
    # plt.title('HVDC Reactive Power') 
     
    
    
    plt.figure(figsize=(10, 4))
    plt.subplot(1, 2, 1)
    Pdc0 = (P_conv1_PSCAD[np.abs(time - t_step*0.999).argmin()])
    plt.xlim([t_step-0.05, t_step+1])
    plt.ylim([-0.20, -0.08])
    plt.plot(time, P_conv1_PSCAD,'--', label='EMT')   
    plt.plot(solution_ccm.t*tb, (Iconv[4]+Pdc0), label='SSM', linewidth=2)
    plt.grid()
    plt.legend(fontsize=15)
    plt.ylabel('Active Power [pu]',fontsize=12)
    plt.xlabel('Time [s]',fontsize=12)
    plt.title('Pdc Onshore conv1')
    plt.show() 
    
    plt.subplot(1, 2, 2)
    plt.xlim([t_step-0.05, t_step+1])
    plt.ylim([-0.29, -0.17])
    Pdc0 = (P_conv3_PSCAD[np.abs(time - t_step*0.999).argmin()])
    plt.plot(time, P_conv3_PSCAD,'--', label='EMT')   
    plt.plot(solution_ccm.t*tb, (Iconv[5]+Pdc0), label='SSM', linewidth=2)
    plt.grid()
    plt.legend(fontsize=15)
    plt.xlabel('Time [s]',fontsize=12)
    plt.title('Pdc Onshore conv3')
    plt.show() 

    
    
    
