# -*- coding: utf-8 -*-
"""
Created on Wed Sep  7 14:10:34 2022

@author: bvilm
"""
import numpy as np
import networkx as nx
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import ReadNetworkData as rd

# pd.set_option('max_columns', None)

class LoadNetworkData:
    def __init__(self,f = 50,V0=1):
        # System settings
        self.f = f
        self.V_init = V0
        self.omega = f*2*np.pi        
        self.G = nx.Graph()
        return
    
    # Method for adding a line to the system
    def add_line(self,bus1,bus2,r,x,g=0,b=0,name=None):
        z = complex(r,abs(x))
        yc = complex(g,abs(b))

        self.G.add_edge(bus1,bus2,z=z,y=1/z,yc=yc,r=r,x=x,g=g,b=b,t='line',name=f'{name}' + ("\n","")[name is None] +f'{z}')

        attrs = {bus1: {"v": None, "theta": None},bus2: {"v": None, "theta": None}}
        nx.set_node_attributes(self.G, attrs)        

        return
    
    # Method for adding a transformer to the system
    def add_transformer(self,bus1,bus2,r,x,n=1,alpha=0,name=None):
        
        # Impedance
        z = complex(r,abs(x))
        y = 1/z

        # Phase shifting
        shift = n*(np.cos(alpha*np.pi/180)+np.sin(alpha*np.pi/180)*1j)
        a, b = np.real(shift), np.imag(shift)
                
        
        self.shift = shift
        # Phase shifting equation
        Y = np.array([[y/(a**2+b**2), -y/(a-1j*b)],
                      [-y/(a+1j*b), y]])

        name=f'{name}' + ("\n","")[name is None] +f'{z}'

        Z = Y**(-1)
        
        # Add transformer branch
        self.G.add_edge(bus1,bus2,y=y,Y=Y,y12=Y[0,1],y21=Y[1,0],y11=Y[0,0],y22=Y[1,1],bus1=bus1,bus2=bus2,t='transformer',name=name,alpha=alpha)

        # update eventual nodes
        attrs = {bus1: {"v": None, "theta": None},bus2: {"v": None, "theta": None}}
        nx.set_node_attributes(self.G, attrs)        
        return

    
    def add_gen(self,bus,p,q,v=None,theta=None):
        attrs = {bus: {"pgen": p, "qgen": q,'v':v,'theta':theta}}
        nx.set_node_attributes(self.G, attrs)        
        return

    def add_load(self,bus,p,q):
        attrs = {bus: {"pload": p, "qload": q}}
        nx.set_node_attributes(self.G, attrs)        
        return
        
    def build(self):
        # Ybus, Sbus, V0, buscode, pq_index, pv_index, Y_from, Y_to, br_f, br_t, br_Y        
        N = len(self.G.nodes) # Number of nodes

        # CREATING INITIAL VOLTAGE GUESSES
        self.V0 = self.V_init*np.ones(N,dtype=complex)            

        # CONSTRUCTING ADMITTANCE BUS
        Y = np.zeros((N,N),dtype=complex)                
        for i, n in enumerate(self.G.nodes):
            for e in self.G.edges(i+1):
                if self.G[e[0]][e[1]]['t'] == 'line':
                    Y[i,i] += self.G[e[0]][e[1]]['y'] + self.G[e[0]][e[1]]['yc'] 

        for e in self.G.edges:
            i, j = e[0] - 1, e[1] - 1
            if self.G[e[0]][e[1]]['t'] == 'line':
                Y[i,j] = -self.G[e[0]][e[1]]['y']
                Y[j,i] = -self.G[e[0]][e[1]]['y']            
            elif self.G[e[0]][e[1]]['t'] == 'transformer':
                Y[np.ix_(np.array(e)-1,np.array(e)-1)] +=  self.G[e[0]][e[1]]['Y']
        
        self.Ybus = Y
                
        # CONSTRUCTING SBUS
        buscode = np.zeros((N),dtype=int)     
        S = np.zeros((N),dtype=complex)     
        pq_index = []
        pv_index = []
        for i, n in enumerate(self.G.nodes):
            if 'pgen' in self.G.nodes[i+1]:
                S[i] += complex(self.G.nodes[i+1]['pgen'],self.G.nodes[i+1]['qgen'])
            if 'pload' in self.G.nodes[i+1]:
                S[i] -= complex(self.G.nodes[i+1]['pload'],self.G.nodes[i+1]['qload'])

            # defining bus codes
            if self.G.nodes[i+1]['v'] is not None and self.G.nodes[i+1]['theta'] is not None:
                buscode[i] = 3
                self.V0[i] = self.G.nodes[i+1]['v']
            elif self.G.nodes[i+1]['v'] is not None:
                buscode[i] = 2             
                self.V0[i] = self.G.nodes[i+1]['v']                       
            else:
                buscode[i] = 1                    

        self.Sbus = S
        self.buscode = buscode
        self.pq_index = np.where(buscode == 1)[0] # Find indices for all PQ-busses
        self.pv_index = np.where(buscode == 2)[0] # Find indices for all PV-busses
        self.ref = np.where(buscode == 3)[0] # Find index for ref bus
        
        # CREATING BRANCH MATRICES
        n_br, n_bus = len(self.G.edges), len(self.G.nodes)
        
        Y_from = np.zeros((n_br,n_bus),dtype=complex)
        Y_to = np.zeros((n_br,n_bus),dtype=complex)
        Yshunt = np.zeros(N, dtype=complex)
        br_f = np.array(self.G.edges)[:,0] -1 # The from busses (python indices start at 0)
        br_t = np.array(self.G.edges)[:,1] -1 # The to busses

        for i, e in enumerate(list(self.G.edges)): # Fill in the matrices
            if self.G.edges[e]['t'] == 'line':
                Y_from[i,br_f[i]]   = self.G.edges[e]['y']
                Y_from[i,br_t[i]]   = -self.G.edges[e]['y']
                Y_to[i,br_f[i]]     = -self.G.edges[e]['y']
                Y_to[i,br_t[i]]     = self.G.edges[e]['y']

            elif self.G.edges[e]['t'] == 'transformer':
                Y_from[i,br_f[i]]   = (self.G.edges[e]['y11'])
                Y_from[i,br_t[i]]   = (self.G.edges[e]['y12'])
                Y_to[i,br_f[i]]     = (self.G.edges[e]['y21'])
                Y_to[i,br_t[i]]     = (self.G.edges[e]['y22'])

        self.Y_from = Y_from
        self.Y_to = Y_to
        self.br_f = br_f
        self.br_t = br_t
        
        for i, n in enumerate(self.G.nodes):
            for e in self.G.edges(i+1):
                if self.G[e[0]][e[1]]['t'] == 'line':
                    Yshunt[i] += self.G[e[0]][e[1]]['yc']
        self.Yshunt = Yshunt

        return

    def draw(self,seed=20):
        np.random.seed(seed)
        pos = nx.spring_layout(self.G)
        np.random.seed(seed)
        nx.draw_networkx(self.G,with_labels=True, node_size = [500]*len(self.G.nodes))
        np.random.seed(seed)
        nx.draw_networkx_edge_labels(self.G,pos, edge_labels=nx.get_edge_attributes(self.G,'name'),font_color='red')
        plt.close()
        return
    

def LoadNetworkTXTData(filename):
    global Ybus, Sbus, V0, buscode, pq_index, pv_index, Y_fr, Y_to, br_f,br_t,br_Y,S_LD, \
           ind_to_bus, bus_to_ind, MVA_base, bus_labels           
    #read in the data from the file...
    bus_data,load_data,gen_data,line_data, tran_data,mva_base, bus_to_ind, ind_to_bus = \
    rd.read_network_data_from_file(filename)

    ######################################################################### 
    # Construct the Ybus matrix from elements in the line_data and trans_data
    # 
    # Sweep over the data arrays to get th
    #
    ##########################################################################
    MVA_base = mva_base   
    N = len(bus_data) #Number of buses
    M_lines = len(line_data)
    M_trans = len(tran_data)
    M_branches = M_lines + M_trans
    Ybus = np.zeros((N,N),dtype=complex)
    
    # Add line admittances to the Ybus
    for line in line_data:
        bus_fr, bus_to, id_, R,X,B = line #unpack
        ind_fr = bus_to_ind[bus_fr]    
        ind_to = bus_to_ind[bus_to] 
        Z_se = R + 1j*X; Y_se = 1/Z_se
        Y_sh_2 = 1j*B/2
        
        #Update the bus admittance matrix
        Ybus[ind_fr,ind_fr]+= Y_se + Y_sh_2
        Ybus[ind_to,ind_to]+= Y_se + Y_sh_2
        Ybus[ind_fr,ind_to]+= -Y_se
        Ybus[ind_to,ind_fr]+= -Y_se

    # Add the transformer model to Ybus
    for line in tran_data:
        bus_fr, bus_to, id_, R,X,n,ang1 = line #unpack
        ind_fr = bus_to_ind[bus_fr]  # get the matrix index corresponding to the bus    
        ind_to = bus_to_ind[bus_to]  # same here
        Zeq = R+1j*X; Yeq = 1/Zeq    # transformer impedance, pu on system base
        c = n*np.exp(1j*ang1/180*np.pi) # Complex pu. turns ratio
        ### adminttance matrix
        Yps_mat = np.zeros((2,2),dtype=complex)
        Yps_mat[0,0] = Yeq/np.abs(c)**2;  Yps_mat[0,1] = -Yeq/c.conj()
        Yps_mat[1,0] = -Yeq/c;            Yps_mat[1,1] = Yeq
        # indices
        ind_ = np.array([ind_fr,ind_to])
        Ybus[np.ix_(ind_,ind_)] += Yps_mat
       

    # create the Sbus, V and other bus related arrays
    V0 = np.ones(N,dtype=complex) # the inital guess for the bus voltages
    
    # to be changed here
    # V0[0] = 1.1
    
    
    
    #Get the bus data
    bus_kv = []
    buscode = []
    bus_labels = []
    for line in bus_data:
        b_nr, label, kv, code = line
        buscode.append(code)
        bus_labels.append(label)
        bus_kv.append(kv)
    buscode = np.array(buscode)
    bus_kv = np.array(bus_kv)
    
    # Create the Sbus vector (bus injections)
    Sbus = np.zeros(N,dtype=complex)
    S_LD = np.zeros(N,dtype=complex)
        
    for line in load_data:
        bus_nr, PLD, QLD = line
        ind_nr = bus_to_ind[bus_nr]
        SLD_val =(PLD+1j*QLD)/MVA_base
        Sbus[ind_nr] += -SLD_val # load is a negative injection...
        S_LD[ind_nr] +=  SLD_val # Keep track of the loads
        
    for line in gen_data:
        bus_nr, MVA_size, p_gen = line
        ind_nr = bus_to_ind[bus_nr]
        SLD = (p_gen)/MVA_base
        Sbus[ind_nr] += SLD # gen is a negative injection...

    
    pq_index = np.where(buscode== 1)[0]# Find indices for all PQ-busses 
    pv_index = np.where(buscode== 2)[0]# Find indices for all PV-busses
    ref = np.where(buscode== 3)[0] # Find index for ref bus
 
    
    
    ###################################################################
    # Create the matrices Yfr and Yto that can used to determine the 
    # branch currents in the 'from' and the 'to' end of the lines: 
    # 
    #    Ifr = Yfr*V       Ito = Yt*V 
    #
    #  we would like to determine the line flows by:
    #
    #   Sfr = Ifr.conj()*V[fr_ind]; Sto = Ito.conj()*V[to_ind]; 
    #
    #   Where V is the bus voltage vector
    #
    ###################################################################

    #Suggested approach:
    # 1 Sweep over the line_data to get the line parameters and bus indices
    #   and update the Yfr and Yto matrices in every step
    # 2 Sweep over the tran_data to get the transformer parameters and indices
    #   and update the Yfr and Yto matrices in every step


    #bus-branch matrices
    br_f = -np.ones(M_branches,dtype=int)
    br_t = -np.ones(M_branches,dtype=int)
    
    Y_fr = np.zeros((M_branches,N),dtype=complex)
    Y_to = np.zeros((M_branches,N),dtype=complex)
        
    for line,i in zip(line_data,range(len(line_data))):
        bus_fr, bus_to, id_, R,X,B = line #unpack
        ind_fr = bus_to_ind[bus_fr]    
        ind_to = bus_to_ind[bus_to] 
        Z_se = R + 1j*X; Y_se = 1/Z_se
        Y_sh_2 = 1j*B/2
        # update the entries
        Y_fr[i,ind_fr] =  Y_se + Y_sh_2       
        Y_fr[i,ind_to] = -Y_se
        Y_to[i,ind_to] =  Y_se + Y_sh_2       
        Y_to[i,ind_fr] = -Y_se
        br_f[i] = ind_fr
        br_t[i] = ind_to
    
    for line,i in zip(tran_data,range(len(line_data),M_branches)):
        bus_fr, bus_to, id_, R,X,n,ang1 = line #unpack
        ind_fr = bus_to_ind[bus_fr]    
        ind_to = bus_to_ind[bus_to] 
        Zeq = R+1j*X; Yeq = 1/Zeq
        c = n*np.exp(1j*ang1/180*np.pi)
        ### adminttance matrix
        Yps_mat = np.zeros((2,2),dtype=complex)
        Yps_mat[0,0] = Yeq/np.abs(c)**2;    Yps_mat[0,1] = -Yeq/c.conj()
        Yps_mat[1,0] = -Yeq/c;              Yps_mat[1,1] = Yeq
        br_f[i] = ind_fr
        br_t[i] = ind_to
        # update the entries
        Y_fr[i,ind_fr] =  Yps_mat[0,0]      
        Y_fr[i,ind_to] =  Yps_mat[0,1]
        Y_to[i,ind_to] =  Yps_mat[1,1]       
        Y_to[i,ind_fr] =  Yps_mat[1,0]

    return

