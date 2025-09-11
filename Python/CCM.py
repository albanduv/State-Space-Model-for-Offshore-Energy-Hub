# -*- coding: utf-8 -*-
"""
Created on Fri Nov 10 08:50:37 2023

@author: bvilm
"""
import networkx as nx
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
from scipy.linalg import block_diag
from numpy.linalg import inv,eig
from StateSpaceModelling import StateSpaceModelling as SSM
from numpy import sin, cos
from pandas import ExcelFile
import numpy as np
import networkx as nx

import control
import matplotlib.cm as cm


#%%
class StateSpaceSystem:
    def __init__(self,file_path:str,ss,vals:dict={},verbose=False,comp_id=1):
        self.ssm = ssm = SSM(file_path,f'var',f'SS{ss}')
        self.L = df = pd.read_excel(file_path, sheet_name=f'L_map')

        self.name = f'{comp_id}'

        self.u = u = df[(df.group == 'comp') & (df.vector == 'input') & (df.comp == ss)].sort_values(['comp','idx'], inplace=False)
        self.y = y = df[(df.group == 'comp') & (df.vector == 'output') & (df.comp == ss)].sort_values(['comp','idx'], inplace=False)
        self.x = x = df[(df.group == 'comp') & (df.vector == 'state') & (df.comp == ss)].sort_values(['comp','idx'], inplace=False)
        self.a = a = df[(df.group == 'sys') & (df.vector == 'input') & (df.comp == ss)].sort_values(['comp','idx'], inplace=False)
        self.b = b = df[(df.group == 'sys') & (df.vector == 'output') & (df.comp == ss)].sort_values(['comp','idx'], inplace=False)

        # Change values based on input
        # for k, v in vals.items():
            # ssm.store.data[k] = v
        
        # Evaluate the numerical state space model
        ssm.eval_num_ss()

        # Identifying A, B, C, D matrices based on column and row names
        self.idx_row = idx_row = len([c for c in ssm.ss_eval.index if c[0].lower() == 'd' or c[0].lower() == 'x'])
        self.idx_col = idx_col = len([c for c in ssm.ss_eval.columns if c[0].lower() == 'x'])
        self.A = ssm.ss_num[:idx_row,:idx_col]
        self.B = ssm.ss_num[:idx_row,idx_col:]
        self.C = ssm.ss_num[idx_row:,:idx_col]
        self.D = ssm.ss_num[idx_row:,idx_col:]

        # Verbose print statement
        if verbose:
            print(f'A{ss}',self.A.shape,idx_row,idx_col,'\n',self.A)
            print(f'B{ss}',self.B.shape,idx_row,idx_col,'\n',self.B)
            print(f'C{ss}',self.C.shape,idx_row,idx_col,'\n',self.C)
            print(f'D{ss}',self.D.shape,idx_row,idx_col,'\n',self.D)
        
        return 
    
def get_ABCD(self):
    return self.A, self.B, self.C, self.D




def write_L_map_to_df(SS_list, input_System, output_System, Print=True):
    """
    Generates the L_map dataframe from subsystem models.

    Args:
        SS_list (list): list of dynamic models
        input_System (list): list of input names
        output_System (list): list of output names
        Print (bool): whether to print entries for debugging

    Returns:
        pd.DataFrame: L_map DataFrame
    """

    records = []

    # Loop over all subsystems
    for group_index, SS in enumerate(SS_list, start=1):
        # Get names from subsystem
        state_names = SS.get_state_names()
        input_names = SS.get_input_names()
        output_names = SS.get_output_names()

        # Add state entries
        for idx, name in enumerate(state_names, start=1):
            records.append({
                "group": "comp",
                "comp": group_index,
                "idx": idx,
                "vector": "state",
                "name": name,
                "latex_name": name
            })
            if Print:
                print(SS.get_label(), group_index, idx, "state", name)

        # Add input entries
        for idx, name in enumerate(input_names, start=1):
            records.append({
                "group": "comp",
                "comp": group_index,
                "idx": idx,
                "vector": "input",
                "name": name,
                "latex_name": name
            })
            if Print:
                print(SS.get_label(), group_index, idx, "input", name)

        # Add output entries
        for idx, name in enumerate(output_names, start=1):
            records.append({
                "group": "comp",
                "comp": group_index,
                "idx": idx,
                "vector": "output",
                "name": name,
                "latex_name": name
            })
            if Print:
                print(SS.get_label(), group_index, idx, "output", name)

    # Add system-level inputs
    for idx, name in enumerate(input_System, start=1):
        records.append({
            "group": "sys",
            "comp": 0,
            "idx": idx,
            "vector": "input",
            "name": name,
            "latex_name": name
        })
        if Print:
            print("sys", 0, idx, "input", name)

    # Add system-level outputs
    for idx, name in enumerate(output_System, start=1):
        records.append({
            "group": "sys",
            "comp": 0,
            "idx": idx,
            "vector": "output",
            "name": name,
            "latex_name": name
        })
        if Print:
            print("sys", 0, idx, "output", name)

    # Convert to DataFrame
    L_map_df = pd.DataFrame.from_records(records, columns=["group", "comp", "idx", "vector", "name", "latex_name"])
    return L_map_df






#%%

class ComponentConnectionMethodFromList:
    def __init__(self, SS_list, input_System, output_System, bus, branch, n_off, n_wf, lnd, Print=False, comp_id='CCM'):
        self.name = self.suffix = comp_id
        self.subsystems = []
        I = lambda x: np.diag(np.ones(x))

        # Extract ABCD matrices
        self.A, self.B, self.C, self.D = {}, {}, {}, {}

        self.u, self.x, self.y = [], [], []
        self.L_map = write_L_map_to_df(SS_list, input_System, output_System, Print=Print)

        for i, SS in enumerate(SS_list):
            xo = SS.init_state()
            uo = SS.get_initial_input()
            A, B, C, D = SS.abcd_linear(xo, uo)

            self.A[i + 1] = A
            self.B[i + 1] = B
            self.C[i + 1] = C
            self.D[i + 1] = D

            self.u.append(SS.inputs)
            self.x.append(SS.states)
            self.y.append(SS.output)
            self.subsystems.append(SS)

        # Combine u, x, y
        
        self.u = [pd.Series(u) for u in self.u]  # Convert each list to a Series
        self.u = pd.concat(self.u, axis=0).reset_index(drop=True)  # Now you can safely concat
        self.x = [pd.Series(x) for x in self.x]  # Convert each list to a Series
        self.x = pd.concat(self.x, axis=0).reset_index(drop=True)  # Now you can safely concat        
        self.y = [pd.Series(y) for y in self.y]  # Convert each list to a Series
        self.y = pd.concat(self.y, axis=0).reset_index(drop=True)  # Now you can safely concat
        
        # self.u = pd.concat(self.u, axis=0)
        # self.x = pd.concat(self.x, axis=0)
        # self.y = pd.concat(self.y, axis=0)

        # Block diagonal matrices
        self.A[0] = block_diag(*[self.A[k] for k in sorted(self.A) if k != 0])
        self.B[0] = block_diag(*[self.B[k] for k in sorted(self.B) if k != 0])
        self.C[0] = block_diag(*[self.C[k] for k in sorted(self.C) if k != 0])
        self.D[0] = block_diag(*[self.D[k] for k in sorted(self.D) if k != 0])

        # Determine system input/output
        self.system_input = input_System
        self.system_output = output_System

        # Filter L_map for system-level
        self.L_map = self.L_map[((self.L_map['name'].isin(input_System)) & (self.L_map['group'] == 'sys') & (self.L_map['vector'] == 'input')) |
                                ((self.L_map['name'].isin(output_System)) & (self.L_map['group'] == 'sys') & (self.L_map['vector'] == 'output')) |
                                (self.L_map['group'] == 'comp')]

        # Get interconnection matrices
        self.L = self.get_interconnection_matrices(self.L_map)
        for k, v in self.L.items():
            setattr(self, f'L{k}', v)

        # Calculate Composite State Space Model
        A, B, C, D, L = self.A, self.B, self.C, self.D, self.L
        nx = len(A[0])
        ny = len(D[0] @ L["L1"])

        self.F = A[0] + B[0] @ L["L1"] @ inv(I(ny) - D[0] @ L["L1"]) @ C[0]
        self.G = B[0] @ L["L1"] @ inv(I(ny) - D[0] @ L["L1"]) @ D[0] @ L["L2"] + B[0] @ L["L2"]
        self.H = L["L3"] @ inv(I(ny) - D[0] @ L["L1"]) @ C[0]
        self.J = L["L3"] @ inv(I(ny) - D[0] @ L["L1"]) @ D[0] @ L["L2"] + L["L4"]

        self.sys = {'F': self.F, 'G': self.G, 'H': self.H, 'J': self.J}
        
        
        
    def get_interconnection_matrices(self, L_map):
        """
        Computes interconnection matrices from the L_map DataFrame.
    
        Args:
            L_map (pd.DataFrame): DataFrame describing vector elements of all subsystems and system-level IOs.
    
        Returns:
            dict: Dictionary containing interconnection matrices L1, L2, L3, L4
        """
    
        # Filter the L_map based on group and vector type
        u_c = L_map[(L_map.group == 'comp') & (L_map.vector == 'input')].sort_values(['comp', 'idx']).reset_index(drop=True)
        y_c = L_map[(L_map.group == 'comp') & (L_map.vector == 'output')].sort_values(['comp', 'idx']).reset_index(drop=True)
        u_s = L_map[(L_map.group == 'sys')  & (L_map.vector == 'input')].sort_values(['comp', 'idx']).reset_index(drop=True)
        y_s = L_map[(L_map.group == 'sys')  & (L_map.vector == 'output')].sort_values(['comp', 'idx']).reset_index(drop=True)
    
        # Initialize interconnection matrices
        L = {}
    
        # Define pairs of (from, to) groups
        connection_pairs = [
            (y_c, u_c),  # L1: comp outputs → comp inputs
            (u_s, u_c),  # L2: sys inputs   → comp inputs
            (y_c, y_s),  # L3: comp outputs → sys outputs
            (u_s, y_s)   # L4: sys inputs   → sys outputs
        ]
    
        for i, (source_df, target_df) in enumerate(connection_pairs, start=1):
            rows = len(target_df)
            cols = len(source_df)
            matrix = np.zeros((rows, cols))
    
            for row_idx, target in target_df.iterrows():
                for col_idx, source in source_df.iterrows():
                    if target["name"] == source["name"]:
                        matrix[row_idx, col_idx] = 1  # or any desired interconnection logic
    
            L[f"L{i}"] = matrix
    
        return L




























class ComponentConnectionMethod:
    def __init__(self,file_path,params:dict={},comp_id:str='CCM',system_input:list=None, system_output:list=None):
        # -------- Store data --------
       
        with ExcelFile(file_path) as xls:
            ss_sheets_count = len([1 for sheet in xls.sheet_names if sheet.startswith('SS')])
        # ss_sheets_count = len([1 for sheet in pd.ExcelFile(file_path).sheet_names if sheet.startswith('SS')])

        # Read file
        subsystems = [StateSpaceSystem(file_path, i, vals=params, comp_id=comp_id) for i in range(0,ss_sheets_count)]

        #print(subsystems)

        # -------- Store data --------
        self.name = self.suffix = comp_id
        self.subsystems = subsystems
        I = lambda x: np.diag(np.ones(x))
        self.L = L_map = subsystems[0].L
        self.L_map = subsystems[0].L
        self.a = subsystems[0].a
        self.b = subsystems[0].b
        if system_input is None:
            self.system_input = list(L_map[(L_map['group'] == 'sys') & (L_map['vector'] == 'input')].name.values)
        else:
            self.system_input = system_input
        if system_output is None:
            self.system_output = list(L_map[(L_map['group'] == 'sys') & (L_map['vector'] == 'output')].name.values)
        else:
            self.system_output = system_output

        # -------- Composite system state model (CSSM) --------
        # Prepare dictionary for subsystem matrices
        for M in ['A','B','C','D']:
            setattr(self,M,{})
        
        # Get state space models of subsystems
        for i, ss in enumerate(subsystems):     
            self.A[i+1] = ss.A
            self.B[i+1] = ss.B
            self.C[i+1] = ss.C
            self.D[i+1] = ss.D

        self.u = u = pd.concat([ss.u for ss in subsystems], axis=0)
        self.x = x = pd.concat([ss.x for ss in subsystems], axis=0)
        self.y = y = pd.concat([ss.y for ss in subsystems], axis=0)

        # Create block diagonal matrix
        for M in ['A','B','C','D']:
            matrices = [matrix for key, matrix in getattr(self,M).items()]
            # print(M,'\n',getattr(self,M))
            getattr(self,M)[0] = block_diag(*matrices)
        
        # -------- L-map --------
        if system_input is not None and system_output is not None:
            L_map = L_map[((L_map['name'].isin(system_input)) & (L_map['group']=='sys') & (L_map['vector']=='input')) \
                          |((L_map['name'].isin(system_output)) & (L_map['group']=='sys') & (L_map['vector']=='output')) \
                          |(L_map['group']=='comp')]
        # Get L-map
        self.L = L = self.get_interconnection_matrices(L_map)
        for k,v in L.items():
            setattr(self,f'L{k}',v)
        
        # -------- Composite system state model (CSSM) --------
        # Ease notation
        A = self.A; B = self.B; C = self.C; D = self.D
        nx = len(A[0])
        ny = len(D[0] @ L[1])

        # Calcualte the composite system state model (CSSM)
        self.F =  F =  A[0] + B[0] @ L[1] @ inv(I(ny)-D[0] @ L[1]) @ C[0]
        self.G =  G =  B[0] @ L[1] @ inv(I(ny)-D[0] @ L[1]) @ D[0] @ L[2]+B[0] @ L[2]
        self.H = H = L[3] @ inv(I(ny)-D[0] @ L[1]) @ C[0]
        self.J = J = L[3] @ inv(I(ny)-D[0] @ L[1]) @ D[0] @ L[2]+L[4]

        # Store data in dictionary
        self.sys = {'F':F,
                    'G':G,
                    'H':H,
                    'J':J}

        return

    def __repr__(self):
        data = {
            'F': pd.DataFrame(self.F,index=self.x.name.values,columns=self.x.name.values),
            'G': pd.DataFrame(self.G,index=self.x.name.values,columns=self.a.name.values),
            'H': pd.DataFrame(self.H,index=self.b.name.values,columns=self.x.name.values),
            'J': pd.DataFrame(self.J,index=self.b.name.values,columns=self.a.name.values)
        }
        print_str = ''
        for k, v in data.items():
            print_str += f'# ============== [{k}] ============== #\n{v}\n\n'
        return print_str

    def show(self,save:bool = False,fontsize = 20,ccsm_tick_fontsize= 16,cssm_tick_fontsize=16,boldfacecolor='grey',text_alpha = 0.25):
        # ====================== CCSM ======================
        fig, ax = plt.subplots(1,1,dpi=150)
        M = np.vstack([np.hstack([self.A[0],self.B[0]]),
                      np.hstack([self.C[0],self.D[0]])])

        ax.imshow(np.where(M==0,np.nan,0.75), cmap='gray', vmin=0, vmax=2)

        xlabels = ['$' + n + '$' for n in self.x.latex_name] + ['$' + n + '$' for n in self.u.latex_name]
        ylabels = ['$' + n + '$' for n in self.x.latex_name] + ['$' + n + '$' for n in self.y.latex_name]

        ax.set_xticks([i for i in range(len(xlabels))])
        ax.set_yticks([i for i in range(len(ylabels))])
        ax.set_xticklabels(xlabels,fontsize=ccsm_tick_fontsize)
        ax.set_yticklabels(ylabels,fontsize=ccsm_tick_fontsize)

        # Minor ticks
        ax.set_xticks(np.arange(-.5, len(xlabels), 1), minor=True)
        ax.set_yticks(np.arange(-.5, len(ylabels), 1), minor=True)

        ax.axvline(self.x.shape[0]-.5,color='magenta',zorder=6)
        ax.axhline(self.x.shape[0]-.5,color='magenta',zorder=6)


        x_, y_, u_ = 0,0,0
        for ss in self.subsystems[:-1]:
            x_ += len(ss.x)
            u_ += len(ss.u)
            y_ += len(ss.y)

            # x lines
            ax.axhline(x_ - .5, color='cyan',ls = '--')
            ax.axvline(x_ - .5, color='cyan',ls = '--')

            # u line
            ax.axvline(self.x.shape[0] + u_ - .5, color='cyan',ls = '--')

            # y line
            ax.axhline(self.x.shape[0] + y_ - .5, color='cyan',ls = '--')

        ax.text(self.x.shape[0]/2-.5,self.x.shape[0]/2-.5, "A",ha='center',va='center', fontweight="bold",color=boldfacecolor,fontsize=fontsize,alpha=text_alpha,zorder=1)
        ax.text(self.x.shape[0]+self.u.shape[0]/2-.5,self.x.shape[0]/2-.5, "B",ha='center',va='center', fontweight="bold",color=boldfacecolor,fontsize=fontsize,alpha=text_alpha,zorder=1)
        ax.text(self.x.shape[0]/2-.5,self.x.shape[0]+self.y.shape[0]/2-.5, "C",ha='center',va='center', fontweight="bold",color=boldfacecolor,fontsize=fontsize,alpha=text_alpha,zorder=1)
        ax.text(self.x.shape[0]+self.u.shape[0]/2-.5,self.x.shape[0]+self.y.shape[0]/2-.5, "D",ha='center',va='center', fontweight="bold",color=boldfacecolor,fontsize=fontsize,alpha=text_alpha,zorder=1)
        ax.xaxis.set_label_position('top')
        ax.xaxis.tick_top()

        # Gridlines based on minor ticks
        ax.grid(which='minor', color='lightgrey', linestyle=':', linewidth=0.5)
        fig.tight_layout()

        if not save:
            plt.show()
        else:
            plt.savefig('CCSM_matrix.pdf',bbox_inches='tight')
        plt.close()

        # ====================== CSSM SYSTEM ======================
        fig, ax = plt.subplots(1,1,dpi=150)
        M = np.vstack([np.hstack([self.F,self.G]),
                      np.hstack([self.H,self.J])])

        ax.imshow(np.where(M==0,np.nan,0.75), cmap='gray', vmin=0, vmax=2)

        u = ['$' + n[1].latex_name + '$' for n in self.L_map.iterrows() if n[1].group =='sys' and n[1]['name'] in self.system_input]
        y = ['$' + n[1].latex_name + '$' for n in self.L_map.iterrows() if n[1].group =='sys' and n[1]['name'] in self.system_output]
        xlabels = ['$' + n + '$' for n in self.x.latex_name] + u
        ylabels = ['$' + n + '$' for n in self.x.latex_name] + y

        ax.set_xticks([i for i in range(len(xlabels))])
        ax.set_yticks([i for i in range(len(ylabels))])
        ax.set_xticklabels(xlabels,fontsize=cssm_tick_fontsize)
        ax.set_yticklabels(ylabels,fontsize=cssm_tick_fontsize)

        # Minor ticks
        ax.set_xticks(np.arange(-.5, len(xlabels), 1), minor=True)
        ax.set_yticks(np.arange(-.5, len(ylabels), 1), minor=True)

        ax.axvline(self.x.shape[0]-.5,color='magenta')
        ax.axhline(self.x.shape[0]-.5,color='magenta')

        ax.text(self.x.shape[0]/2-.5,self.x.shape[0]/2-.5, "F",ha='center',va='center', fontweight="bold",color=boldfacecolor,fontsize=fontsize,alpha=text_alpha,zorder=1)
        ax.text(self.x.shape[0]+len(u)/2-.5,self.x.shape[0]/2-.5, "G",ha='center',va='center', fontweight="bold",color=boldfacecolor,fontsize=fontsize,alpha=text_alpha,zorder=1)
        ax.text(self.x.shape[0]/2-.5,self.x.shape[0]+len(y)/2-.5, "H",ha='center',va='center', fontweight="bold",color=boldfacecolor,fontsize=fontsize,alpha=text_alpha,zorder=1)
        ax.text(self.x.shape[0]+len(u)/2-.5,self.x.shape[0]+len(y)/2-.5, "J",ha='center',va='center', fontweight="bold",color=boldfacecolor,fontsize=fontsize,alpha=text_alpha,zorder=1)
        ax.xaxis.set_label_position('top')
        ax.xaxis.tick_top()

        # Gridlines based on minor ticks
        ax.grid(which='minor', color='lightgrey', linestyle=':', linewidth=0.5)

        fig.tight_layout()

        if not save:
            plt.show()
        else:
            plt.savefig('CSSM_matrix.pdf',bbox_inches='tight')
        plt.close()

        return



    def get_interconnection_matrices(self,L_map):
        
        # Read the specific sheet 'L_map'
        df = L_map

        # df now contains the data from the 'L_map' sheet
        u_c = df[(df.group == 'comp') & (df.vector == 'input')].sort_values(['comp','idx'], inplace=False)
        y_c = df[(df.group == 'comp') & (df.vector == 'output')].sort_values(['comp','idx'], inplace=False)
        u_s = df[(df.group == 'sys') & (df.vector == 'input')].sort_values(['comp','idx'], inplace=False)
        y_s = df[(df.group == 'sys') & (df.vector == 'output')].sort_values(['comp','idx'], inplace=False)

        # Create a directed graph
        G = nx.DiGraph()

        # Add any additional vertices if needed
        G.add_nodes_from([ f"{n['group'][0]}{n['vector'][0]}_{n['name']}" for i, n in u_c.iterrows()])
        G.add_nodes_from([ f"{n['group'][0]}{n['vector'][0]}_{n['name']}" for i, n in y_c.iterrows()])
        G.add_nodes_from([ f"{n['group'][0]}{n['vector'][0]}_{n['name']}" for i, n in u_s.iterrows()])
        G.add_nodes_from([ f"{n['group'][0]}{n['vector'][0]}_{n['name']}" for i, n in y_s.iterrows()])

        L = {}
        edges = []
        edge_clrs = []
        # Set the seed for reproducibility
        for i, pair in enumerate([(y_c,u_c),(u_s,u_c),(y_c,y_s),(u_s,y_s)]):
            from_,to_ = pair   
            from_ = from_.reset_index()
            to_ = to_.reset_index()
            L[int(f'{i+1}')] = np.zeros((len(to_),len(from_)))
            # print(L[int(f'{i+1}')].shape)
            for j, node_j in to_.iterrows():
                # print(j,node_j['name'])
                for k, node_k in from_.iterrows():
                    # print(k,node_k['name'])
                    # print(j,k)
                    if node_j['name'] == node_k['name']:
                        L[int(f'{i+1}')][j,k] = 1

        return L

    def dynamic_simulation(self,x0,t0,t1,dt = 0.001):
        t = np.arange(t0,t1,dt)

        dx = np.zeros((len(self.lamb),len(t)), dtype=np.complex)
        
        for k in range(0,len(t)):
            dx[:,k] = self.Phi.dot(np.exp(self.lamb*t[k])*(self.Psi).dot(x0))

        data = {f'${self.ltx_names[i,0][0]}$': list(dx[i,:]) for i in range(len(self.lamb))}
        df = pd.DataFrame(data,index=list(t))        

        return df


    def plot_time_response(self, fig, ax, x0, t0=0, t1=5, xlabel=False):        

        fig, ax = plt.subplots(1,1)

   
        ax.plot(self.t_plot_tr, self.dx_plot_tr[0], label=self.filename)
        
        ax.grid(linestyle='-.', linewidth=.25)
        ax.grid(linestyle=':', which='minor', linewidth=.25, alpha=.5)
        if xlabel:
            ax.set_xlabel('time [s]')
        ax.set_ylabel(self.filename)

        fig.tight_layout()        

        plt.savefig(f'C:\\Users\\bvilm\\Dropbox\\Apps\\Overleaf\\46710 - Stability and control - A3\\img\\{self.filename}_series.pdf')
        
        return fig, ax


    
    def solve(self):
        
        return

    
    def participation_factor(self,vmax=1.):
        lamb, R = eig(self.A)
        L = inv(R)
        P = self.P
                
        if P.shape[0] > 24:
            fig,ax = plt.subplots(1,1,figsize=(9,9),dpi=200)
        elif P.shape[0] == 24:
            fig,ax = plt.subplots(1,1,figsize=(8,8),dpi=200)
        else:
            fig,ax = plt.subplots(1,1,figsize=(6,6),dpi=200)
        im = ax.imshow(np.where((abs(P)>0.02) & (abs(P)<=vmax),abs(P),np.nan),vmin=0, vmax=vmax)
        ax.imshow(np.where(abs(P)>vmax,1,np.nan),vmin=0, vmax=vmax,cmap='Reds',alpha=0.25)
        ax.set_xticks([i for i in range(len(self.x))])
        ax.set_yticks([i for i in range(len(self.x))])
        ax.set_xticklabels(['$\\lambda_{' + str(i) +'}$' for i in range(1,len(self.x)+1)])
        ax.set_yticklabels(['$'+str(x)+'$' for x in self.x['latex_name']])


        from mpl_toolkits.axes_grid1 import make_axes_locatable
    
        divider = make_axes_locatable(ax)
    
        ax_cb = divider.append_axes("right", size="5%", pad=0.1)
        fig = ax.get_figure()
        fig.add_axes(ax_cb)
        
        norm = matplotlib.colors.Normalize(vmin=0, vmax=vmax)
        plt.colorbar(matplotlib.cm.ScalarMappable(norm=norm), cax=ax_cb,extend = 'max')

        ax_cb.yaxis.tick_right()

        # Minor ticks
        ax.set_xticks(np.arange(-.5, P.shape[0], 1), minor=True)
        ax.set_yticks(np.arange(-.5, P.shape[0], 1), minor=True)

        # Gridlines based on minor ticks
        ax.grid(which='minor', color='lightgrey', linestyle=':', linewidth=0.5)

        fig.tight_layout()

        plt.show()
        plt.close()

        return


