# -*- coding: utf-8 -*-
"""
Created on Wed Sep  7 13:37:00 2022

@author: bvilm
"""
import pandas as pd
import networkx as nx
import numpy as np
from numpy import diag
from numpy.linalg import inv
from scipy.optimize import fsolve

# Calculate mismatch function
def calculate_F(Ybus,Sbus,V,pv_index,pq_index):

    Delta_S = Sbus - V * (Ybus @ V).conj()
    Delta_P = np.real(Delta_S)    
    Delta_Q = np.imag(Delta_S)    
    
    F = np.concatenate((Delta_P[pv_index],Delta_P[pq_index],Delta_Q[pq_index]),axis=0)
    
    return F

# Check tolerances
def CheckTolerance(F,n,err_tol = 1e-7):
    # Take the infinity norm of the mismatch function (taking the largest mismatch)
    normF = np.linalg.norm(F,np.inf)
    print(f'Iteration {n} - error: {normF}')

    # Checking if the largest mismatch is less than the tolerance
    success = (0,1)[normF < err_tol]

    return success

def generate_Derivatives(Ybus,V):
    
    # Partial derivative with respect to voltage magnitude V
    J_ds_dVm= diag(V/np.absolute(V)) @ diag((Ybus.dot(V)).conj())+ \
        diag(V) @ (Ybus @ np.diag(V/np.absolute(V))).conj()
    
    # Partial derivative with respect to voltage angle theta
    J_dS_dTheta = 1j*np.diag(V) @ (np.diag(Ybus.dot(V))-Ybus.dot(np.diag(V))).conj()    
    
    return J_ds_dVm, J_dS_dTheta

def generate_Jacobian(J_dS_dVm,J_dS_dTheta,pv_index,pq_index):

    # Append PV and PQ indices for convenience
    pvpq_ind = np.append(pv_index, pq_index)

    # Create the sub-matrices
    J_11 = np.real(J_dS_dTheta[np.ix_(pvpq_ind, pvpq_ind)])
    J_12 = np.real(J_dS_dVm[np.ix_(pvpq_ind, pq_index)])
    J_21 = np.imag(J_dS_dTheta[np.ix_(pq_index, pvpq_ind)])
    J_22 = np.imag(J_dS_dVm[np.ix_(pq_index, pq_index)])
    
    # Partitioning
    J = np.block([[J_11,J_12],[J_21,J_22]])
    
    return J

def Update_Voltages(dx,V,pv_index,pq_index):
    # Note: difference between Python and Matlab when using indices
    N1 = 0; N2 = len(pv_index) # dx[N1:N2]-ang. on the pv buses
    N3 = N2; N4 = N3 + len(pq_index) # dx[N3:N4]-ang. on the pq buses
    N5 = N4; N6 = N5 + len(pq_index) # dx[N5:N6]-mag. on the pq buses

    Theta = np.angle(V); Vm = np.absolute(V)
    if len(pv_index)>0:
        Theta[pv_index] += dx[N1:N2]
    if len(pq_index)>0:
        Theta[pq_index] += dx[N3:N4]
        Vm[pq_index] += dx[N5:N6]

    V = Vm * np.exp(1j*Theta)

    return V


def calculate_vm0(R_line_pu, L_Line_pu, C_pu, S, n_WF, n_off, R_Src_pu, L_Src_pu):
    """
    Calculate Vm0 based on the given parameters.

    Parameters:
    R_line_pu   : float - Real part of series impedance in pu
    L_Line_pu   : float - Imaginary part of series impedance in pu
    C_pu        : float - Shunt admittance in pu
    Pref        : float - Active power at the source (in pu)
    n_WF, n_off : float - Scaling factors
    R_Src_pu    : float - Real part of source impedance in pu
    L_Src_pu    : float - Imaginary part of source impedance in pu

    Returns:
    Vm0         : float - Voltage magnitude at the receiving end
    """

    Z = R_line_pu + 1j * L_Line_pu  # Series impedance
    Y = C_pu * 2  # Shunt admittance

    Vr = 1  # Receiving end voltage (per unit)

    # Calculate Ir using real-imaginary decomposition
    A = 1 + (Z * Y) / 2
    B = Z
    C = Y * (1 + (Z * Y) / 4)
    D = 1 + (Z * Y) / 2
    
    def compute_Vs(Ir): return A * Vr + B * Ir

    def func(variables):
        Ir = variables[0] + 1j * variables[1]
        Vs = compute_Vs(Ir)
        Is = np.conj(S / Vs)
        eq1, eq2 = (C * Vr + D * Ir - Is).real, (C * Vr + D * Ir - Is).imag
        return [eq1, eq2]

    Ir_guess = (S.real, S.imag)
    Ir_solution = fsolve(func, Ir_guess)
    Ir = Ir_solution[0] + 1j * Ir_solution[1]

    # Scale current as per n_WF and n_off
    Ir = Ir * (n_WF / n_off)

    # Calculate Vm0
    Z_src = R_Src_pu + 1j * L_Src_pu
    Vm0 = abs(1 - Z_src * Ir)

    return Vm0



def PowerFlowNewton(Ybus,Sbus,V0,pv_index,pq_index,max_iter,err_tol):
    success = 0 # Initialization of flag, counter and voltage
    n = 0
    V = V0
    print(' iteration maximum P & Q mismatch (pu)')
    print(' --------- ---------------------------')
    # Determine mismatch between initial guess and and specified value for P and Q
    F = calculate_F(Ybus,Sbus,V,pv_index,pq_index)

    success = CheckTolerance(F,n,err_tol) # Check if the desired tolerance is reached

    # Iterative newton-rhapson method
    while (not success) and (n < max_iter): # Start Newton iterations
        # Update counter
        n += 1

        # Generate the Jacobian matrix
        J_dS_dVm,J_dS_dTheta = generate_Derivatives(Ybus,V)
        J = generate_Jacobian(J_dS_dVm,J_dS_dTheta,pv_index,pq_index)

        # Compute step
        dx = np.linalg.solve(J,F)
        # print(dx)
        # print(np.linalg.inv(J) @ F)
        
        # Update voltages and check if tolerance is now reached
        V = Update_Voltages(dx,V,pv_index,pq_index)

        # Calculate mismatch function        
        F = calculate_F(Ybus,Sbus,V,pv_index,pq_index)
        
        # Check if infinity norm of F < epsilon
        success = CheckTolerance(F,n,err_tol)

    if success:
        print(f'The Newton Rapson Power Flow Converged in {n} iterations!\nError tolerance: {err_tol}')
    else:
        print('No Convergence!!\n Stopped after %d iterations without solution...' % (n,))
    return V,success,n, J
        




def DCPowerFlowNewton(Ybus, P_specified, V0, ref_bus=0, max_iter=20, err_tol=1e-6):
    V = V0.copy()
    buses = np.arange(len(V))
    calc_buses = np.delete(buses, ref_bus)  # Indices of buses to solve for

    n_iter = 0
    success = False
    while n_iter < max_iter:
        # Calculate power injection P_i = V_i * sum(Y_ij * V_j)
        I = Ybus @ V
        P_calc = V * I
        mismatch = P_specified - P_calc

        # Remove ref_bus mismatch
        mismatch = mismatch[calc_buses]

        if np.linalg.norm(mismatch, np.inf) < err_tol:
            success = True
            break

        # Build Jacobian J_ij = dP_i/dV_j = delta_ij * sum(Y_ik * V_k) + V_i * Y_ij
        J_full = np.diag(Ybus @ V) + np.diag(V) @ Ybus

        # Remove rows and columns related to ref_bus
        J = J_full[np.ix_(calc_buses, calc_buses)]

        # Solve for voltage updates
        dV = np.linalg.solve(J, mismatch)
        V[calc_buses] += dV
        n_iter += 1

    return V, success, n_iter, J_full






def DisplayResults(V, lnd, n_digits = 3, Print=True):
    # Creating print values
    vm, vphi = abs(V), np.angle(V)*180/np.pi
    S = V * (lnd.Ybus.dot(V)).conj()
    P = np.real(S)
    Q = np.imag(S)
    # Pgen = np.where((P>0) & (lnd.buscode != 1),P,np.nan)
    # Qgen = np.where((P>0) & (lnd.buscode != 1),Q,np.nan)
    Pgen = np.where((lnd.buscode != 1),P,np.nan)
    Qgen = np.where((lnd.buscode != 1),Q,np.nan)
    Pload = np.where((lnd.buscode == 1),P,np.nan)
    Qload = np.where((lnd.buscode == 1),Q,np.nan)

    # ==================== BUS PRINT ====================
    arrays = [['Bus', 'Voltage', 'Voltage', 'Generation', 'Generation', 'Load', 'Load'], ['Type', 'Magn.', 'Angle', 'P', 'Q', 'P', 'Q']]
    cols = pd.MultiIndex.from_arrays(arrays).values
    bus = pd.DataFrame(columns=cols)    
    bus.columns = pd.MultiIndex.from_tuples(cols)
    for i in range(len(V)):
        bus.at[i,cols[0]] = lnd.buscode[i]
        bus.at[i,cols[1]] = round(vm[i],n_digits)
        bus.at[i,cols[2]] = round(vphi[i],n_digits)
        bus.at[i,cols[3]] = round(Pgen[i],n_digits)
        bus.at[i,cols[4]] = round(Qgen[i],n_digits)
        bus.at[i,cols[5]] = -round(Pload[i],n_digits)
        bus.at[i,cols[6]] = -round(Qload[i],n_digits)

    bus.index.name = '#'
    bus.index += 1
    bus = bus.fillna('-')
    if Print:
        print('#======================================================#')
        print('#                      BUS RESULTS                     #')
        print('#======================================================#')
        print(bus)
        print('#======================================================#\n')

    # ==================== BRANCH PRINT ====================
    # lnd.Ybus, lnd.Y_from, lnd.Y_to, lnd.br_f, lnd.br_t, lnd.buscode
    # P = V
    Sfrom = V[lnd.br_f] * (lnd.Y_from.dot(V)).conj()
    Pfrom = np.real(Sfrom)
    Qfrom = np.imag(Sfrom)

    Sto = V[lnd.br_t] * (lnd.Y_to.dot(V)).conj()
    Pto = np.real(Sto)
    Qto = np.imag(Sto)

    Pload = np.where(P<0,P,np.nan)
    Qload = np.where(Q<0,Q,np.nan)
    
    arrays = [['From', 'To', 'From Bus Inj.', 'From Bus Inj.', 'To Bus Inj.', 'To Bus Inj.'], ['Bus', 'Bus','P', 'Q', 'P', 'Q']]
    cols = pd.MultiIndex.from_arrays(arrays).values
    branch = pd.DataFrame(columns=cols)    
    branch.columns = pd.MultiIndex.from_tuples(cols)
    for i in range(len(lnd.br_f)):
        branch.at[i,cols[0]] = lnd.br_f[i] + 1
        branch.at[i,cols[1]] = lnd.br_t[i] + 1
        branch.at[i,cols[2]] = round(Pfrom[i],n_digits)
        branch.at[i,cols[3]] = round(Qfrom[i],n_digits)
        branch.at[i,cols[4]] = round(Pto[i],n_digits)
        branch.at[i,cols[5]] = round(Qto[i],n_digits)

    # bus = bus.set_index(('Bus','#'))
    # for col in bus.columns:
    #     bus[col] = round(bus[col],3)
    branch.index.name = '#'
    branch.index += 1
    branch = branch.fillna('-')
    if Print:
        print('#======================================================#')
        print('#                      BRANCH FLOW                     #')
        print('#======================================================#')
        print(branch)
        print('#======================================================#\n')
        
    return bus, branch


import matplotlib.pyplot as plt
import matplotlib

def plot_pf(bus,branch,n_pos,seed = 2000):
    # Creating directional graph
    G = nx.DiGraph()
    
    # Appending edges to graph
    for i, row in branch.iterrows():
        # Order of edges (direction of the edge) depends on power flow
        if row[('From Bus Inj.','P')] < 0:
            G.add_edge(int(row[('To','Bus')]), int(row[('From','Bus')]), S_in = -complex(row[('To Bus Inj.','P')],row[('To Bus Inj.','Q')]),S_out = -complex(row[('From Bus Inj.','P')],row[('From Bus Inj.','Q')]),d='->')
        else:
            G.add_edge(int(row[('From','Bus')]), int(row[('To','Bus')]), S_in = -complex(row[('From Bus Inj.','P')],row[('From Bus Inj.','Q')]),S_out = -complex(row[('To Bus Inj.','P')],row[('To Bus Inj.','Q')]),d='->')

    # Update nodes with power generation and load
    for i,row  in bus.iterrows():
        # If bus generates or consumes power
        if isinstance( row[('Generation','P')],float):            
            nx.set_node_attributes(G, {i: {'gen':complex(row[('Generation','P')],row[('Generation','Q')])}})        
        elif isinstance( row[('Load','P')],float):            
            nx.set_node_attributes(G, {i: {'gen':-complex(row[('Load','P')],row[('Load','Q')])}})
        else:
            nx.set_node_attributes(G, {i: {'gen':0}})

        # Create the node label for plotting        
        nx.set_node_attributes(G, {i: {'name':f'{i}\n{G.nodes[i]["gen"]}'}})        

    # Create the edge label for plotting
    for e in list(G.edges):
        nx.set_edge_attributes(G, {e: {'name': f'IN: {-G.edges[e]["S_in"]}\nOUT: {G.edges[e]["S_out"]}'}})

    # Find maximum power flow in the system to colormap power flow in lines.
    Smax = max([abs(G[e[0]][e[1]]['S_in']) for e in list(G.edges)])
    cmap=plt.get_cmap('RdYlGn_r')
    
    # Append colormapped power flow 
    clrs = []
    for k, v in nx.get_edge_attributes(G,'S_in').items():
        clrs.append(abs(v)/Smax)

    # Convert rgba-tuples to hex
    clrs = [matplotlib.colors.to_hex(cmap(abs(abs(v)/Smax))) for k,v in nx.get_edge_attributes(G,'S_in').items()]

    # Create figure and draw network
    fig, ax = plt.subplots(1,1,figsize=(12,8),dpi=200)
    nx.draw_networkx_edges(G,edge_color='k',width=5.,pos=n_pos,ax=ax,arrowstyle='-|>')

    nx.draw(G,n_pos,width=5,with_labels=True, arrowsize=30,edge_color=clrs,node_size = [2000]*len(G.nodes), labels=nx.get_node_attributes(G,'name'),ax=ax,font_size=16)

    nx.draw_networkx_edge_labels(G, n_pos, edge_labels=nx.get_edge_attributes(G,'name'),font_color='black',ax=ax,font_size=14)

    # hardcoded xlim to ensure plot is visible
    ax.set_xlim(-1,6)

    return G, fig, ax

