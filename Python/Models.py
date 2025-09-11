# -*- coding: utf-8 -*-
"""
Created on Tue Sep 10 11:35:59 2024

@author: ajdu
"""
from sympy import latex
import numpy as np
import sympy as sp
from sympy import lambdify

class dynamic_model:
    def __init__(self):
        self.states = []
        self.inputs = []
        self.nx = len(self.states)
        self.nu = len(self.inputs)
        self.calc_params = []
        self._dx_dt = []

    def dq_to_DQ_linear(self, delta_0, delta_dq, I_od, I_oq, delta_delta):
        """
        Perform the extended dq to DQ transformation.
    
        Args:
            delta_0 (float): The angle delta_0 (in radians).
            delta_dq (np.ndarray): The dq vector as a 2-element numpy array [Δi_d, Δi_q].
            I_od (float): The d-axis current I_od.
            I_oq (float): The q-axis current I_oq.
            delta_delta (float): The small delta change Δδ.
    
        Returns:
            np.ndarray: The transformed DQ vector [Δi_D, Δi_Q].
        """
        
        
        # Transformation matrix
        transformation_matrix = np.array([
            [sp.cos(delta_0), -sp.sin(delta_0)],
            [sp.sin(delta_0), sp.cos(delta_0)]
        ])
    
        # First term: Transformation of dq vector
        term1 = np.dot(transformation_matrix, delta_dq)
    
        # Second term: Additional contribution from Id_o, Iq_o, and Δδ
        term2 = np.array([
            -I_od * sp.sin(delta_0) - I_oq * sp.cos(delta_0),
            +I_od * sp.cos(delta_0) - I_oq * sp.sin(delta_0)
        ]) * delta_delta
    
        # Add the two terms to get the result
        delta_DQ = term1 + term2
    
        return delta_DQ

    def DQ_to_dq_linear(self, delta_0, delta_dq, V_oD, V_oQ, delta_delta):
        """
        Perform the extended dq to DQ transformation.
    
        Args:
            delta_0 (float): The angle delta_0 (in radians).
            delta_dq (np.ndarray): The DQ vector as a 2-element numpy array [Δi_D, Δi_Q].
            V_oD (float): The d-axis current I_od.
            V_oQ (float): The q-axis current I_oq.
            delta_delta (float): The small delta change Δδ.
    
        Returns:
            np.ndarray: The transformed DQ vector [Δv_d, Δv_q].
        """
        # Transformation matrix
        transformation_matrix = np.array([
            [sp.cos(delta_0), sp.sin(delta_0)],
            [-sp.sin(delta_0), sp.cos(delta_0)]
        ])
    
        # First term: Transformation of dq vector
        term1 = np.dot(transformation_matrix, delta_dq)
    
        # Second term: Additional contribution from Id_o, Iq_o, and Δδ
        term2 = np.array([
            -V_oD * sp.sin(delta_0) + V_oQ * sp.cos(delta_0),
            -V_oD * sp.cos(delta_0) - V_oQ * sp.sin(delta_0)
        ]) * delta_delta
    
        # Add the two terms to get the result
        delta_DQ = term1 + term2
    
        return delta_DQ

    def dq_to_DQ(self, delta_0, delta_dq):
        
        transformation_matrix = np.array([
            [sp.cos(delta_0), -sp.sin(delta_0)],
            [sp.sin(delta_0), sp.cos(delta_0)]
        ])
        
        # Perform the matrix multiplication
        delta_DQ = np.dot(transformation_matrix, delta_dq)
        
        return delta_DQ
    
    def DQ_to_dq(self, delta_0, V_DQ):
        """
        Perform the dq to DQ transformation.
        
        Args:
            delta_0 (float): The angle delta_0 (in radians).
            V_DQ (np.ndarray): The dq vector as a 2-element numpy array [Δv_D, Δv_Q].
        
        Returns:
            np.ndarray: The transformed DQ vector [Δi_D, Δi_Q].
        """
        
        # Transformation matrix
        transformation_matrix = np.array([
            [sp.cos(delta_0), sp.sin(delta_0)],
            [-sp.sin(delta_0), sp.cos(delta_0)]
        ])
        
        # Perform the matrix multiplication
        V_dq = np.dot(transformation_matrix, V_DQ)
        
        return V_dq

    def abcd_linear(self, xo, uo):
        """
        Compute the state-space matrices A, B, C, D based on the current state and inputs.
        To make things clear
        - self._Asym is the symbolic form of the A matrix ([[    0, P[0]],[-P[0],    0]])
        - self._A is a python function that takes ['X', 'U', 'P', 'R'] as input, and return the A matrix with value
        - abcd_linear takes the function _A and return the matrix with the actual values
        
        Parameters:
        xo : array_like
            Current states.
        uo : array_like
            Current inputs.
            
        Returns:
        tuple
            A, B, C, D matrices as numpy arrays.
        """
        A = self._A(xo, uo, self._Params, self._Refs)
        B = self._B(xo, uo, self._Params, self._Refs)
        C = self._C(xo, uo, self._Params, self._Refs)
        D = self._D(xo, uo, self._Params, self._Refs)
        return A, B, C, D
    
    def update_arrays(self):
        self._Refs = np.array(self._rfunc(self))
        # self._Params = np.array(self._pfunc(self))
        self._Params = np.array(list(self._parameter_dict.values()))
        
    def dx_dt(self, xo, uo):
        return self._dx_dt(xo, uo, self._Params, self._Refs)
    
    def initialize_model(self):
        """
        Initialize the model by defining state-space matrices, parameters, and symbolic representations.
        """
        self.nx = len(self.states)
        self.nu = len(self.inputs)
        self.nr = len(self.refs)
        self.npr = len(self.parameters)

        dx_comp = []

        # Build symbolic derivatives and outputs
        dx_sym, self._y_sym = self.make_dx_y()
        self._dx_sym = dx_sym + dx_comp

        # Define parameter and reference lambdify functions
        p_symbols = sp.symbols([f'self.{p}' for p in self.parameters + self.calc_params])
        self._pfunc = lambdify('self', p_symbols, 'numpy', cse=False)

        r_symbols = sp.symbols([f'self.{r}' for r in self.refs])
        self._rfunc = lambdify('self', r_symbols, 'numpy', cse=False)

        self.x_idx = dict(zip(self.states, np.arange(self.nx)))

        # Create A, B, C, D matrices
        self._Asym, self._Bsym, self._Csym, self._Dsym = self.make_abcd(self._dx_sym, self._y_sym) #symbolic matrix
        
        # Define lambdify functions for matrices - lambdify converts sympy expressions into a function with numpy
        values = ['X', 'U', 'P', 'R']
        self._A = lambdify(values, self._Asym, 'numpy', cse=True)
        self._B = lambdify(values, self._Bsym, 'numpy', cse=True)
        self._C = lambdify(values, self._Csym, 'numpy', cse=True)
        self._D = lambdify(values, self._Dsym, 'numpy', cse=True)
        self._dx_dt = lambdify(values, self._dx_sym, 'numpy', cse=True)

        # Parameter dictionary
        self._parameter_dict = dict(zip(self.parameters + self.calc_params, self._pfunc(self)))

        # Update arrays
        self.update_arrays()
              
    def make_abcd(self, dx, y):
        """
        Create functions for the state-space matrices of the system.
        
        Parameters:
        dx : sympy expression
            Symbolic representation of state derivatives.
        y : sympy expression
            Symbolic representation of system outputs.
        
        Returns:
        tuple
            Symbolic A, B, C, D matrices.
        """
        X = dict(zip(self.states, sp.symbols([f'X[{i}]' for i in range(self.nx)])))
        U = dict(zip(self.inputs, sp.symbols([f'U[{i}]' for i in range(self.nu)])))

        # State and input vectors
        x = list(X.values())
        u = list(U.values())

        # Compute partial derivatives with sympy (symbolic math)
        A = sp.Matrix(dx).jacobian(x) if self.states else []
        B = sp.Matrix(dx).jacobian(u) if self.states else []
        C = sp.Matrix(y).jacobian(x) if self.states else []
        D = sp.Matrix(y).jacobian(u)

        return A, B, C, D
    
    def get_state_names(self):
        return self.states
    
    def get_output_names(self):
        return self.output
    
    def get_input_names(self):
        return self.inputs
    
    def get_bus_number(self):
        return self.bus
        
    def get_type(self):
        return self.type
    
    def get_label(self):
        return self.label
    
    
def compute_state_space_matrices(model):
    dx, y = model.make_dx_y()
    
    # Create symbolic state and input vectors in order
    x_syms = sp.Matrix(sp.symbols(['X[{:d}]'.format(i) for i in range(len(model.states))]))
    u_syms = sp.Matrix(sp.symbols(['U[{:d}]'.format(i) for i in range(len(model.inputs))]))
    
    dx_syms = sp.Matrix(dx)
    y_syms = sp.Matrix(y)
    
    # Compute Jacobians
    A = dx_syms.jacobian(x_syms)
    B = dx_syms.jacobian(u_syms)
    C = y_syms.jacobian(x_syms)
    D = y_syms.jacobian(u_syms)
    
    return A, B, C, D
   
   
    

class PowerSourcev2(dynamic_model):
    """
    - Outer and inner loops
    - Outer loop without proportionnal gain
    - No power filters
    - Pll
    
    """
    def __init__(self, bus=1, V=1, S=0, Rt = 0.01, Lt = 0.15, Kp_pll = 50, Ki_pll = 0.1, Kp=300, Ki=1000, Kp_p=0, Ki_p=1/0.005,Tm=0.01):
        super().__init__()
    
        self.wn = 1
        self.Sn = 1e9
        self.Sb = 1e9
        self.bus = bus
        self.Tm = Tm
        
        self.angle = np.angle(V)
        self.S = S
        self.V = V
        
        self.Lt = Lt
        self.Rt = Rt
        
        self.Kp_pll = Kp_pll/(100*np.pi)
        self.Ki_pll = Ki_pll/(100*np.pi)**2
        
        self.Kpc = Kp
        self.Kic = Ki/(100*np.pi)

        self.Kpp = Kp_p
        self.Kip = Ki_p/(100*np.pi)
        
        self.VD0 = np.real(self.V)
        self.VQ0 = np.imag(self.V)        
        
        self.ID0 = (np.real(self.S) * self.VD0 + np.imag(self.S) * self.VQ0) / (self.VD0**2 + self.VQ0**2)
        self.IQ0 = -(np.imag(self.S) * self.VD0 - np.real(self.S) * self.VQ0) / (self.VD0**2 + self.VQ0**2)
        
        
        [self.Vd0,self.Vq0] = self.DQ_to_dq(self.angle, np.array([self.VD0, self.VQ0]))
        
        self.Id0, self.Iq0 = self.DQ_to_dq(self.angle, np.array([self.ID0, self.IQ0]))        

        self.states = [f'Xpll{bus}', f'Theta{bus}', f'Id{self.bus}', f'Iq{self.bus}', f'Md{self.bus}', f'Mq{self.bus}', f'Xd{self.bus}',f'Pm{self.bus}',f'Qm{self.bus}']
        self.inputs = [f'VD{self.bus}', f'VQ{self.bus}', f'Pref{bus}', f'Qref{bus}', 'Omega_REF']
        self.refs = []
        self.parameters = ['wn','Sn','Sb','Kp_pll','Ki_pll', 'Rt', 'Lt', 'Kpc', 'Kic', 'Kpp', 'Kip','Tm']
        self.output = [f'ID{self.bus}1',f'IQ{self.bus}1', f'ThetaPLL{self.bus}', f'P_WF{self.bus}', f'Q_WF{self.bus}',  f'OmegaPLL{self.bus}']

        self.label = 'vsc'
        self.type = 'load'
        
        self.initialize_model()
        
    def make_dx_y(self):
        x = dict(zip(self.states,sp.symbols(['X[{:d}]'.format(i) for i in range(len(self.states))])))
        u = dict(zip(self.inputs,sp.symbols(['U[{:d}]'.format(i) for i in range(len(self.inputs))])))
        r = dict(zip(self.refs,sp.symbols(['R[{:d}]'.format(i) for i in range(len(self.refs))])))
        p = dict(zip(self.parameters,sp.symbols(['P[{:d}]'.format(i) for i in range(len(self.parameters))])))
        
        
        #### Reference frame conversion
        Vd, Vq = self.DQ_to_dq_linear(self.angle, np.array([u[f'VD{self.bus}'], u[f'VQ{self.bus}']]), self.VD0, self.VQ0, x[f'Theta{self.bus}'])
        P = self.Vd0*x[f'Id{self.bus}'] + self.Vq0*x[f'Iq{self.bus}'] + self.Id0*Vd + self.Iq0*Vq
        Q = self.Vq0*x[f'Id{self.bus}'] - self.Vd0*x[f'Iq{self.bus}'] + self.Id0*Vq - self.Iq0*Vd


        #### Calculations
        wpll = (p['Kp_pll']*Vq+x[f'Xpll{self.bus}']*p['Ki_pll'])
        
        iq_ref = u[f'Qref{self.bus}']
        
        id_ref = p['Kpp']*(u[f'Pref{self.bus}']-x[f'Pm{self.bus}']) + p['Kip']*x[f'Xd{self.bus}']
        
        vmd = - p['Lt']*iq_ref + (p['Kpc']*(id_ref-x[f'Id{self.bus}']) + p['Kic']*x[f'Md{self.bus}'])
        vmq = + p['Lt']*id_ref + (p['Kpc']*(iq_ref-x[f'Iq{self.bus}']) + p['Kic']*x[f'Mq{self.bus}'])
        
        #### Differential equations 
        f0 = Vq # dXpll
        f1 = wpll  # dtheta
        f2 = 1/p['Lt']*(vmd-Vd-p['Rt']*x[f'Id{self.bus}']+(1+wpll)*p['Lt']*x[f'Iq{self.bus}']) # dId
        f3 = 1/p['Lt']*(vmq-Vq-p['Rt']*x[f'Iq{self.bus}']-(1+wpll)*p['Lt']*x[f'Id{self.bus}']) # dIq
        f4 = (id_ref-x[f'Id{self.bus}']) # dMd
        f5 = (iq_ref-x[f'Iq{self.bus}']) # dMq
        f6 = (u[f'Pref{self.bus}']-x[f'Pm{self.bus}']) # dXd
        f7 = (P-x[f'Pm{self.bus}'])/p['Tm']
        f8 = (Q-x[f'Qm{self.bus}'])/p['Tm']
        
        dx = [f0,f1,f2,f3,f4,f5,f6,f7,f8]
        
        ID, IQ = self.dq_to_DQ_linear(self.angle, np.array([x[f'Id{self.bus}'],x[f'Iq{self.bus}']]), self.Id0, self.Iq0, x[f'Theta{self.bus}'])

        y = np.array([ID, IQ, x[f'Theta{self.bus}'], x[f'Pm{self.bus}'], x[f'Qm{self.bus}'], wpll])

        return dx, y

    
    def init_state(self, V, S):
       
        Theta = np.angle(V)
        P = S.real
        Q = S.imag
       
        VD = V.real
        VQ = V.imag
        
        ID = (P*VD+Q*VQ)/(VD**2+VQ**2)
        IQ = (P*VQ-Q*VD)/(VD**2+VQ**2)
        
        Id, Iq = self.DQ_to_dq(self.angle, np.array([ID, IQ]))   
        Vd, Vq = self.DQ_to_dq(self.angle, np.array([VD, VQ]))   

        x = np.zeros(self.nx)
        x[self.x_idx[f'Xpll{self.bus}']] = 0
        x[self.x_idx[f'Theta{self.bus}']] = Theta
        x[self.x_idx[f'Id{self.bus}']] = Id
        x[self.x_idx[f'Iq{self.bus}']] = Iq
        x[self.x_idx[f'Md{self.bus}']] = Vd
        x[self.x_idx[f'Mq{self.bus}']] = Vq
        x[self.x_idx[f'Xd{self.bus}']] = Id
        x[self.x_idx[f'Pm{self.bus}']] = Q
        x[self.x_idx[f'Qm{self.bus}']] = P
        return x
    
    
    def get_initial_input(self, V, S):
        # f'VD{self.bus}', f'VQ{self.bus}', f'Pref{bus}', f'Qref{bus}', 'Omega_REF'        
        return self.VD0, self.VD0, 0, 0, 0
    
    def set_ref(self, P=None, Q=None):
        if P is not None: self.Pref = P
        if Q is not None: self.Qref = Q
        self.update_arrays()



class PowerSourcev3(dynamic_model):
    """
    - Outer and inner loops
    - Outer loop without proportionnal gain
    - No power filters
    - Pll
    
    """
    def __init__(self, bus=1, V=1, S=0, Rt = 0.01, Lt = 0.15, Kp_pll = 50, Ki_pll = 0.1, Kp=300, Ki=1000, Kp_q=0, Ki_q=5, Kp_p=0, Ki_p=1/0.005):
        super().__init__()
    
        self.wn = 1
        self.Sn = 1e9
        self.Sb = 1e9
        self.bus = bus
        
        self.angle = np.angle(V)
        self.S = S
        self.V = V
        
        self.Lt = Lt
        self.Rt = Rt
        
        # self.Kp_pll = Kp_pll/(100*np.pi)
        # self.Ki_pll = Ki_pll/(100*np.pi)
        
        self.Kp_pll = Kp_pll/(100*np.pi)
        self.Ki_pll = Ki_pll/((100*np.pi)**2)
        
        self.Kpc = Kp
        self.Kic = Ki/(100*np.pi)

        self.Kpp = Kp_p
        self.Kip = Ki_p/(100*np.pi)

        self.Kpq = Kp_q
        self.Kiq = Ki_q/(100*np.pi)
        
        self.VD0 = np.real(self.V)
        self.VQ0 = np.imag(self.V)        
        
        self.ID0 = (np.real(self.S) * self.VD0 + np.imag(self.S) * self.VQ0) / (self.VD0**2 + self.VQ0**2)
        self.IQ0 = -(np.imag(self.S) * self.VD0 - np.real(self.S) * self.VQ0) / (self.VD0**2 + self.VQ0**2)
        
        
        [self.Vd0,self.Vq0] = self.DQ_to_dq(self.angle, np.array([self.VD0, self.VQ0]))
        
        self.Id0, self.Iq0 = self.DQ_to_dq(self.angle, np.array([self.ID0, self.IQ0]))        

        self.states = [f'Xpll{bus}', f'Theta{bus}', f'Id{self.bus}', f'Iq{self.bus}', f'Md{self.bus}', f'Mq{self.bus}', f'Xd{self.bus}', f'Xq{self.bus}']
        self.inputs = [f'VD{self.bus}', f'VQ{self.bus}', f'Pref{bus}', f'Qref{bus}', 'Omega_REF']
        self.refs = []
        self.parameters = ['wn','Sn','Sb','Kp_pll','Ki_pll', 'Rt', 'Lt', 'Kpc', 'Kic', 'Kpp', 'Kip', 'Kpq', 'Kiq']
        self.output = [f'ID{self.bus}1',f'IQ{self.bus}1', f'ThetaPLL{self.bus}', f'P_WF{self.bus}', f'Q_WF{self.bus}',  f'OmegaPLL{self.bus}']

        self.label = 'vsc'
        self.type = 'load'
        
        self.initialize_model()
        
    def make_dx_y(self):
        x = dict(zip(self.states,sp.symbols(['X[{:d}]'.format(i) for i in range(len(self.states))])))
        u = dict(zip(self.inputs,sp.symbols(['U[{:d}]'.format(i) for i in range(len(self.inputs))])))
        r = dict(zip(self.refs,sp.symbols(['R[{:d}]'.format(i) for i in range(len(self.refs))])))
        p = dict(zip(self.parameters,sp.symbols(['P[{:d}]'.format(i) for i in range(len(self.parameters))])))
        
        
        #### Reference frame conversion
        Vd, Vq = self.DQ_to_dq_linear(self.angle, np.array([u[f'VD{self.bus}'], u[f'VQ{self.bus}']]), self.VD0, self.VQ0, x[f'Theta{self.bus}'])
        P = self.Vd0*x[f'Id{self.bus}'] + self.Vq0*x[f'Iq{self.bus}'] + self.Id0*Vd + self.Iq0*Vq
        Q = self.Vq0*x[f'Id{self.bus}'] - self.Vd0*x[f'Iq{self.bus}'] + self.Id0*Vq - self.Iq0*Vd


        #### Calculations
        wpll = (p['Kp_pll']*Vq+x[f'Xpll{self.bus}']*p['Ki_pll'])
        
        iq_ref = p['Kpq']*(-u[f'Qref{self.bus}']+Q) + p['Kiq']*x[f'Xq{self.bus}']
        id_ref = p['Kpp']*(u[f'Pref{self.bus}']-P) + p['Kip']*x[f'Xd{self.bus}']
        
        vmd = - p['Lt']*iq_ref + (p['Kpc']*(id_ref-x[f'Id{self.bus}']) + p['Kic']*x[f'Md{self.bus}'])
        vmq = + p['Lt']*id_ref + (p['Kpc']*(iq_ref-x[f'Iq{self.bus}']) + p['Kic']*x[f'Mq{self.bus}'])
        
        #### Differential equations 
        f0 = Vq # dXpll
        f1 = wpll  # dtheta

        f2 = 1/p['Lt']*(vmd-Vd-p['Rt']*x[f'Id{self.bus}']+(1+wpll)*p['Lt']*x[f'Iq{self.bus}']) # dId
        f3 = 1/p['Lt']*(vmq-Vq-p['Rt']*x[f'Iq{self.bus}']-(1+wpll)*p['Lt']*x[f'Id{self.bus}']) # dIq
        
        f4 = (id_ref-x[f'Id{self.bus}']) # dMd
        f5 = (iq_ref-x[f'Iq{self.bus}']) # dMq
        
        f6 = (u[f'Pref{self.bus}']-P) # dXd
        f7 = (-u[f'Qref{self.bus}']+Q) # dXd
        
        dx = [f0,f1,f2,f3,f4,f5,f6,f7]
        
        ID, IQ = self.dq_to_DQ_linear(self.angle, np.array([x[f'Id{self.bus}'],x[f'Iq{self.bus}']]), self.Id0, self.Iq0, x[f'Theta{self.bus}'])

        y = np.array([ID, IQ, x[f'Theta{self.bus}'], P, Q, wpll])

        return dx, y

    
    def init_state(self, V, S):
       
        Theta = np.angle(V)
        P = S.real
        Q = S.imag
       
        VD = V.real
        VQ = V.imag
        
        ID = (P*VD+Q*VQ)/(VD**2+VQ**2)
        IQ = (P*VQ-Q*VD)/(VD**2+VQ**2)
        
        Id, Iq = self.DQ_to_dq(self.angle, np.array([ID, IQ]))   
        Vd, Vq = self.DQ_to_dq(self.angle, np.array([VD, VQ]))   

        x = np.zeros(self.nx)
        x[self.x_idx[f'Xpll{self.bus}']] = 0
        x[self.x_idx[f'Theta{self.bus}']] = Theta
        x[self.x_idx[f'Id{self.bus}']] = Id
        x[self.x_idx[f'Iq{self.bus}']] = Iq
        x[self.x_idx[f'Md{self.bus}']] = Vd
        x[self.x_idx[f'Mq{self.bus}']] = Vq
        x[self.x_idx[f'Xd{self.bus}']] = Id
        x[self.x_idx[f'Xq{self.bus}']] = Iq
        return x
    
    
    def get_initial_input(self, V, S):
        # f'VD{self.bus}', f'VQ{self.bus}', f'Pref{bus}', f'Qref{bus}', 'Omega_REF'        
        return self.VD0, self.VD0, 0, 0, 0
    
    def set_ref(self, P=None, Q=None):
        if P is not None: self.Pref = P
        if Q is not None: self.Qref = Q
        self.update_arrays()

class PowerSourcev4(dynamic_model):
    """
    - Outer and inner loops
    - Outer loop with proportionnal gain
    - Power filters
    - Pll
    
    """
    def __init__(self, bus=1, V=1, S=0, Rt = 0.01, Lt = 0.15, Kp_pll = 50, Ki_pll = 0.1, Kp=300, Ki=1000, Kp_q=0, Ki_q=5, Kp_p=0, Ki_p=1/0.005, Tm=0.01):
        super().__init__()
    
        self.wn = 1
        self.Sn = 1e9
        self.Sb = 1e9
        self.bus = bus
        
        self.Tm=Tm*(100*np.pi)
        
        self.angle = np.angle(V)
        self.S = S
        self.V = V
        
        self.Lt = Lt
        self.Rt = Rt
        
        # self.Kp_pll = Kp_pll/(100*np.pi)
        # self.Ki_pll = Ki_pll/(100*np.pi)
        
        self.Kp_pll = Kp_pll/(100*np.pi)
        self.Ki_pll = Ki_pll/(100*np.pi)**2
        
        self.Kpc = Kp
        self.Kic = Ki/(100*np.pi)

        self.Kpp = Kp_p
        self.Kip = Ki_p/(100*np.pi)

        self.Kpq = Kp_q
        self.Kiq = Ki_q/(100*np.pi)
        
        self.VD0 = np.real(self.V)
        self.VQ0 = np.imag(self.V)        
        
        self.ID0 = (np.real(self.S) * self.VD0 + np.imag(self.S) * self.VQ0) / (self.VD0**2 + self.VQ0**2)
        self.IQ0 = -(np.imag(self.S) * self.VD0 - np.real(self.S) * self.VQ0) / (self.VD0**2 + self.VQ0**2)
        
        
        [self.Vd0,self.Vq0] = self.DQ_to_dq(self.angle, np.array([self.VD0, self.VQ0]))
        
        self.Id0, self.Iq0 = self.DQ_to_dq(self.angle, np.array([self.ID0, self.IQ0]))        

        self.states = [f'Xpll{bus}', f'Theta{bus}', f'Id{self.bus}', f'Iq{self.bus}', f'Md{self.bus}', f'Mq{self.bus}', f'Xd{self.bus}', f'Xq{self.bus}',f'Pm{self.bus}',f'Qm{self.bus}']
        self.inputs = [f'VD{self.bus}', f'VQ{self.bus}', f'Pref{bus}', f'Qref{bus}', 'Omega_REF']
        self.refs = []
        self.parameters = ['wn','Sn','Sb','Kp_pll','Ki_pll', 'Rt', 'Lt', 'Kpc', 'Kic', 'Kpp', 'Kip', 'Kpq', 'Kiq']
        self.output = [f'ID{self.bus}1',f'IQ{self.bus}1', f'ThetaPLL{self.bus}', f'P_WF{self.bus}', f'Q_WF{self.bus}',  f'OmegaPLL{self.bus}']

        self.label = 'vsc'
        self.type = 'load'
        
        self.initialize_model()
        
    def make_dx_y(self):
        x = dict(zip(self.states,sp.symbols(['X[{:d}]'.format(i) for i in range(len(self.states))])))
        u = dict(zip(self.inputs,sp.symbols(['U[{:d}]'.format(i) for i in range(len(self.inputs))])))
        r = dict(zip(self.refs,sp.symbols(['R[{:d}]'.format(i) for i in range(len(self.refs))])))
        p = dict(zip(self.parameters,sp.symbols(['P[{:d}]'.format(i) for i in range(len(self.parameters))])))
        
        
        #### Reference frame conversion
        Vd, Vq = self.DQ_to_dq_linear(self.angle, np.array([u[f'VD{self.bus}'], u[f'VQ{self.bus}']]), self.VD0, self.VQ0, x[f'Theta{self.bus}'])
        P = self.Vd0*x[f'Id{self.bus}'] + self.Vq0*x[f'Iq{self.bus}'] + self.Id0*Vd + self.Iq0*Vq
        Q = self.Vq0*x[f'Id{self.bus}'] - self.Vd0*x[f'Iq{self.bus}'] + self.Id0*Vq - self.Iq0*Vd


        #### Calculations
        wpll = (p['Kp_pll']*Vq+x[f'Xpll{self.bus}']*p['Ki_pll'])
        
        id_ref = p['Kpp']*(u[f'Pref{self.bus}']-x[f'Pm{self.bus}']) + p['Kip']*x[f'Xd{self.bus}']
        iq_ref = p['Kpq']*(-u[f'Qref{self.bus}']+x[f'Qm{self.bus}']) + p['Kiq']*x[f'Xq{self.bus}']
        
        vmd = - p['Lt']*iq_ref + (p['Kpc']*(id_ref-x[f'Id{self.bus}']) + p['Kic']*x[f'Md{self.bus}'])
        vmq = + p['Lt']*id_ref + (p['Kpc']*(iq_ref-x[f'Iq{self.bus}']) + p['Kic']*x[f'Mq{self.bus}'])
        
        #### Differential equations 
        f0 = Vq # dXpll
        f1 = wpll  # dtheta

        f2 = 1/p['Lt']*(vmd-Vd-p['Rt']*x[f'Id{self.bus}']+(1+wpll)*p['Lt']*x[f'Iq{self.bus}']) # dId
        f3 = 1/p['Lt']*(vmq-Vq-p['Rt']*x[f'Iq{self.bus}']-(1+wpll)*p['Lt']*x[f'Id{self.bus}']) # dIq
        
        f4 = (id_ref-x[f'Id{self.bus}']) # dMd
        f5 = (iq_ref-x[f'Iq{self.bus}']) # dMq
        
        f6 = (u[f'Pref{self.bus}']-x[f'Pm{self.bus}']) # dXd
        f7 = (-u[f'Qref{self.bus}']+x[f'Qm{self.bus}']) # dXq
        f8 = (P-x[f'Pm{self.bus}'])/self.Tm
        f9 = (Q-x[f'Qm{self.bus}'])/self.Tm
        
        dx = [f0,f1,f2,f3,f4,f5,f6,f7,f8,f9]
        
        ID, IQ = self.dq_to_DQ_linear(self.angle, np.array([x[f'Id{self.bus}'],x[f'Iq{self.bus}']]), self.Id0, self.Iq0, x[f'Theta{self.bus}'])

        y = np.array([ID, IQ, x[f'Theta{self.bus}'], P, Q, wpll])

        return dx, y

    
    def init_state(self, V, S):
       
        Theta = np.angle(V)
        P = S.real
        Q = S.imag
       
        VD = V.real
        VQ = V.imag
        
        ID = (P*VD+Q*VQ)/(VD**2+VQ**2)
        IQ = (P*VQ-Q*VD)/(VD**2+VQ**2)
        
        Id, Iq = self.DQ_to_dq(self.angle, np.array([ID, IQ]))   
        Vd, Vq = self.DQ_to_dq(self.angle, np.array([VD, VQ]))   

        x = np.zeros(self.nx)
        x[self.x_idx[f'Xpll{self.bus}']] = 0
        x[self.x_idx[f'Theta{self.bus}']] = Theta
        x[self.x_idx[f'Id{self.bus}']] = Id
        x[self.x_idx[f'Iq{self.bus}']] = Iq
        x[self.x_idx[f'Md{self.bus}']] = Vd
        x[self.x_idx[f'Mq{self.bus}']] = Vq
        x[self.x_idx[f'Xd{self.bus}']] = Id
        x[self.x_idx[f'Xq{self.bus}']] = Iq
        x[self.x_idx[f'Pm{self.bus}']] = P
        x[self.x_idx[f'Qm{self.bus}']] = Q
        return x
    
    
    def get_initial_input(self, V, S):
        # f'VD{self.bus}', f'VQ{self.bus}', f'Pref{bus}', f'Qref{bus}', 'Omega_REF'        
        return self.VD0, self.VD0, 0, 0, 0
    
    def set_ref(self, P=None, Q=None):
        if P is not None: self.Pref = P
        if Q is not None: self.Qref = Q
        self.update_arrays()


class PowerSourcev5(dynamic_model):
    """
    - Outer and inner loops
    - Outer loop with proportionnal gain and feedforward
    - Power filters
    - Pll
    
    """
    def __init__(self, bus=1, V=1, S=0, Rt = 0.01, Lt = 0.15, Kp_pll = 50, Ki_pll = 0.1, Kp=300, Ki=1000, Kp_q=0, Ki_q=5, Kp_p=0, Ki_p=1/0.005, Tm=0.01, K=1):
        super().__init__()
    
        self.wn = 1
        self.Sn = 1e9
        self.Sb = 1e9
        self.bus = bus
        
        self.Tm=Tm*(100*np.pi)
        
        self.angle = np.angle(V)
        self.S = S
        self.V = V
        
        self.Lt = Lt
        self.Rt = Rt
        
        self.K=K
        
        # self.Kp_pll = Kp_pll/(100*np.pi)
        # self.Ki_pll = Ki_pll/(100*np.pi)
        
        self.Kp_pll = Kp_pll/(100*np.pi)
        self.Ki_pll = Ki_pll/(100*np.pi)**2
        
        self.Kpc = Kp
        self.Kic = Ki/(100*np.pi)

        self.Kpp = Kp_p
        self.Kip = Ki_p/(100*np.pi)

        self.Kpq = Kp_q
        self.Kiq = Ki_q/(100*np.pi)
        
        self.VD0 = np.real(self.V)
        self.VQ0 = np.imag(self.V)        
        
        self.ID0 = (np.real(self.S) * self.VD0 + np.imag(self.S) * self.VQ0) / (self.VD0**2 + self.VQ0**2)
        self.IQ0 = -(np.imag(self.S) * self.VD0 - np.real(self.S) * self.VQ0) / (self.VD0**2 + self.VQ0**2)
        
        
        [self.Vd0,self.Vq0] = self.DQ_to_dq(self.angle, np.array([self.VD0, self.VQ0]))
        
        self.Id0, self.Iq0 = self.DQ_to_dq(self.angle, np.array([self.ID0, self.IQ0]))        

        self.states = [f'Xpll{bus}', f'Theta{bus}', f'Id{self.bus}', f'Iq{self.bus}', f'Md{self.bus}', f'Mq{self.bus}', f'Xd{self.bus}', f'Xq{self.bus}',f'Pm{self.bus}',f'Qm{self.bus}',f'Vm{self.bus}']
        self.inputs = [f'VD{self.bus}', f'VQ{self.bus}', f'Pref{bus}', f'Qref{bus}', 'Omega_REF']
        self.refs = []
        self.parameters = ['wn','Sn','Sb','Kp_pll','Ki_pll', 'Rt', 'Lt', 'Kpc', 'Kic', 'Kpp', 'Kip', 'Kpq', 'Kiq']
        self.output = [f'ID{self.bus}1',f'IQ{self.bus}1', f'ThetaPLL{self.bus}', f'P_WF{self.bus}', f'Q_WF{self.bus}',  f'OmegaPLL{self.bus}']

        self.label = 'vsc'
        self.type = 'load'
        
        self.initialize_model()
        
    def make_dx_y(self):
        x = dict(zip(self.states,sp.symbols(['X[{:d}]'.format(i) for i in range(len(self.states))])))
        u = dict(zip(self.inputs,sp.symbols(['U[{:d}]'.format(i) for i in range(len(self.inputs))])))
        r = dict(zip(self.refs,sp.symbols(['R[{:d}]'.format(i) for i in range(len(self.refs))])))
        p = dict(zip(self.parameters,sp.symbols(['P[{:d}]'.format(i) for i in range(len(self.parameters))])))
        
        
        #### Reference frame conversion
        Vd, Vq = self.DQ_to_dq_linear(self.angle, np.array([u[f'VD{self.bus}'], u[f'VQ{self.bus}']]), self.VD0, self.VQ0, x[f'Theta{self.bus}'])
        P = self.Vd0*x[f'Id{self.bus}'] + self.Vq0*x[f'Iq{self.bus}'] + self.Id0*Vd + self.Iq0*Vq
        Q = self.Vq0*x[f'Id{self.bus}'] - self.Vd0*x[f'Iq{self.bus}'] + self.Id0*Vq - self.Iq0*Vd


        #### Calculations
        wpll = (p['Kp_pll']*Vq+x[f'Xpll{self.bus}']*p['Ki_pll'])
        
        # id_ref = p['Kpp']*(u[f'Pref{self.bus}']-x[f'Pm{self.bus}']) + p['Kip']*x[f'Xd{self.bus}'] + u[f'Pref{self.bus}']/(x[f'Vm{self.bus}'])
        # iq_ref = p['Kpq']*(-u[f'Qref{self.bus}']+x[f'Qm{self.bus}']) + p['Kiq']*x[f'Xq{self.bus}'] - u[f'Qref{self.bus}']/(x[f'Vm{self.bus}'])
        
        id_ref = p['Kpp']*(u[f'Pref{self.bus}']-x[f'Pm{self.bus}']) + p['Kip']*x[f'Xd{self.bus}'] + self.K*(1/self.Vd0*u[f'Pref{self.bus}'] - np.real(self.S)/(self.Vd0**2)*(x[f'Vm{self.bus}']))
        iq_ref = p['Kpq']*(-u[f'Qref{self.bus}']+x[f'Qm{self.bus}']) + p['Kiq']*x[f'Xq{self.bus}'] - self.K*(1/self.Vd0*u[f'Qref{self.bus}'] - np.imag(self.S)/(self.Vd0**2)*(x[f'Vm{self.bus}']))
        
        vmd = - p['Lt']*iq_ref + (p['Kpc']*(id_ref-x[f'Id{self.bus}']) + p['Kic']*x[f'Md{self.bus}'])
        vmq = + p['Lt']*id_ref + (p['Kpc']*(iq_ref-x[f'Iq{self.bus}']) + p['Kic']*x[f'Mq{self.bus}'])
        
        #### Differential equations 
        f0 = Vq # dXpll
        f1 = wpll  # dtheta

        f2 = 1/p['Lt']*(vmd-Vd-p['Rt']*x[f'Id{self.bus}']+(1+wpll)*p['Lt']*x[f'Iq{self.bus}']) # dId
        f3 = 1/p['Lt']*(vmq-Vq-p['Rt']*x[f'Iq{self.bus}']-(1+wpll)*p['Lt']*x[f'Id{self.bus}']) # dIq
        
        f4 = (id_ref-x[f'Id{self.bus}']) # dMd
        f5 = (iq_ref-x[f'Iq{self.bus}']) # dMq
        
        f6 = (u[f'Pref{self.bus}']-x[f'Pm{self.bus}']) # dXd
        f7 = (-u[f'Qref{self.bus}']+x[f'Qm{self.bus}']) # dXq
        f8 = (P-x[f'Pm{self.bus}'])/self.Tm
        f9 = (Q-x[f'Qm{self.bus}'])/self.Tm
        f10 = (Vd-x[f'Vm{self.bus}'])/self.Tm
        
        dx = [f0,f1,f2,f3,f4,f5,f6,f7,f8,f9,f10]
        
        ID, IQ = self.dq_to_DQ_linear(self.angle, np.array([x[f'Id{self.bus}'],x[f'Iq{self.bus}']]), self.Id0, self.Iq0, x[f'Theta{self.bus}'])

        y = np.array([ID, IQ, x[f'Theta{self.bus}'], P, Q, wpll])

        return dx, y

    
    def init_state(self, V, S):
       
        Theta = np.angle(V)
        P = S.real
        Q = S.imag
       
        VD = V.real
        VQ = V.imag
        
        ID = (P*VD+Q*VQ)/(VD**2+VQ**2)
        IQ = (P*VQ-Q*VD)/(VD**2+VQ**2)
        
        Id, Iq = self.DQ_to_dq(self.angle, np.array([ID, IQ]))   
        Vd, Vq = self.DQ_to_dq(self.angle, np.array([VD, VQ]))   

        x = np.zeros(self.nx)
        x[self.x_idx[f'Xpll{self.bus}']] = 0
        x[self.x_idx[f'Theta{self.bus}']] = Theta
        x[self.x_idx[f'Id{self.bus}']] = Id
        x[self.x_idx[f'Iq{self.bus}']] = Iq
        x[self.x_idx[f'Md{self.bus}']] = Vd
        x[self.x_idx[f'Mq{self.bus}']] = Vq
        x[self.x_idx[f'Xd{self.bus}']] = Id
        x[self.x_idx[f'Xq{self.bus}']] = Iq
        x[self.x_idx[f'Pm{self.bus}']] = P
        x[self.x_idx[f'Qm{self.bus}']] = Q
        x[self.x_idx[f'Vm{self.bus}']] = Vd
        return x
    
    
    def get_initial_input(self, V, S):
        # f'VD{self.bus}', f'VQ{self.bus}', f'Pref{bus}', f'Qref{bus}', 'Omega_REF'        
        return self.VD0, self.VD0, 0, 0, 0
    
    def set_ref(self, P=None, Q=None):
        if P is not None: self.Pref = P
        if Q is not None: self.Qref = Q
        self.update_arrays()

class PowerSourcev6(dynamic_model):
    """
    - Outer and inner loops
    - Outer loop with proportionnal gain
    - Q droop for the votlage
    - Power filters
    - Pll
    
    """
    def __init__(self, bus=1, V=1, S=0, Rt = 0.01, Lt = 0.15, Kp_pll = 50, Ki_pll = 0.1, Kp=300, Ki=1000, Kp_q=0, Ki_q=5, Kp_p=0, Ki_p=1/0.005, Tm=0.05, Qdroop=0):
        super().__init__()
    
        self.wn = 1
        self.Sn = 1e9
        self.Sb = 1e9
        self.bus = bus
        
        self.Tm=Tm*(100*np.pi)
        
        self.angle = np.angle(V)
        self.S = S
        self.V = V
        self.Qdroop = Qdroop
        
        self.Lt = Lt
        self.Rt = Rt
        
        # self.Kp_pll = Kp_pll/(100*np.pi)
        # self.Ki_pll = Ki_pll/(100*np.pi)
        
        self.Kp_pll = Kp_pll/(100*np.pi)
        self.Ki_pll = Ki_pll/(100*np.pi)**2
        
        self.Kpc = Kp
        self.Kic = Ki/(100*np.pi)

        self.Kpp = Kp_p
        self.Kip = Ki_p/(100*np.pi)

        self.Kpq = Kp_q
        self.Kiq = Ki_q/(100*np.pi)
        
        self.VD0 = np.real(self.V)
        self.VQ0 = np.imag(self.V)        
        
        self.ID0 = (np.real(self.S) * self.VD0 + np.imag(self.S) * self.VQ0) / (self.VD0**2 + self.VQ0**2)
        self.IQ0 = -(np.imag(self.S) * self.VD0 - np.real(self.S) * self.VQ0) / (self.VD0**2 + self.VQ0**2)
        
        
        [self.Vd0,self.Vq0] = self.DQ_to_dq(self.angle, np.array([self.VD0, self.VQ0]))
        
        self.Id0, self.Iq0 = self.DQ_to_dq(self.angle, np.array([self.ID0, self.IQ0]))        

        self.states = [f'Xpll{bus}', f'Theta{bus}', f'Id{self.bus}', f'Iq{self.bus}', f'Md{self.bus}', f'Mq{self.bus}', f'Xd{self.bus}', f'Xq{self.bus}',f'Pm{self.bus}',f'Qm{self.bus}',f'Vm{self.bus}']
        self.inputs = [f'VD{self.bus}', f'VQ{self.bus}', f'Pref{bus}', f'Qref{bus}', 'Omega_REF']
        self.refs = []
        self.parameters = ['wn','Sn','Sb','Kp_pll','Ki_pll', 'Rt', 'Lt', 'Kpc', 'Kic', 'Kpp', 'Kip', 'Kpq', 'Kiq']
        self.output = [f'ID{self.bus}',f'IQ{self.bus}', f'ThetaPLL{self.bus}', f'P_WF{self.bus}', f'Q_WF{self.bus}',  f'OmegaPLL{self.bus}']

        self.label = f'WF{self.bus}'
        self.type = 'GFL'
        
        self.initialize_model()
        
    def make_dx_y(self):
        x = dict(zip(self.states,sp.symbols(['X[{:d}]'.format(i) for i in range(len(self.states))])))
        u = dict(zip(self.inputs,sp.symbols(['U[{:d}]'.format(i) for i in range(len(self.inputs))])))
        r = dict(zip(self.refs,sp.symbols(['R[{:d}]'.format(i) for i in range(len(self.refs))])))
        p = dict(zip(self.parameters,sp.symbols(['P[{:d}]'.format(i) for i in range(len(self.parameters))])))
        
        
        #### Reference frame conversion
        Vd, Vq = self.DQ_to_dq_linear(self.angle, np.array([u[f'VD{self.bus}'], u[f'VQ{self.bus}']]), self.VD0, self.VQ0, x[f'Theta{self.bus}'])
        P = self.Vd0*x[f'Id{self.bus}'] + self.Vq0*x[f'Iq{self.bus}'] + self.Id0*Vd + self.Iq0*Vq
        Q = self.Vq0*x[f'Id{self.bus}'] - self.Vd0*x[f'Iq{self.bus}'] + self.Id0*Vq - self.Iq0*Vd


        #### Calculations
        wpll = (p['Kp_pll']*Vq+x[f'Xpll{self.bus}']*p['Ki_pll'])
                
        Qdr = self.Qdroop*(-x[f'Vm{self.bus}'])
        
        id_ref = p['Kpp']*(u[f'Pref{self.bus}']-x[f'Pm{self.bus}']) + p['Kip']*x[f'Xd{self.bus}']
        iq_ref = p['Kpq']*(-u[f'Qref{self.bus}']-Qdr+x[f'Qm{self.bus}']) + p['Kiq']*x[f'Xq{self.bus}']
        
        vmd = - 0.21*x[f'Iq{self.bus}'] + (p['Kpc']*(id_ref-x[f'Id{self.bus}']) + p['Kic']*x[f'Md{self.bus}'])
        vmq = + 0.21*x[f'Id{self.bus}'] + (p['Kpc']*(iq_ref-x[f'Iq{self.bus}']) + p['Kic']*x[f'Mq{self.bus}'])
        
        #### Differential equations 
        f0 = Vq # dXpll
        f1 = wpll  # dtheta

        f2 = 1/p['Lt']*(vmd-Vd-p['Rt']*x[f'Id{self.bus}']+(1+wpll)*p['Lt']*x[f'Iq{self.bus}']) # dId
        f3 = 1/p['Lt']*(vmq-Vq-p['Rt']*x[f'Iq{self.bus}']-(1+wpll)*p['Lt']*x[f'Id{self.bus}']) # dIq
        f4 = (id_ref-x[f'Id{self.bus}']) # dMd
        f5 = (iq_ref-x[f'Iq{self.bus}']) # dMq
        f6 = (u[f'Pref{self.bus}']-x[f'Pm{self.bus}']) # dXd
        f7 = (-u[f'Qref{self.bus}']-Qdr+x[f'Qm{self.bus}']) # dXq
        f8 = (P-x[f'Pm{self.bus}'])/self.Tm
        f9 = (Q-x[f'Qm{self.bus}'])/self.Tm
        f10 = (Vd-x[f'Vm{self.bus}'])/self.Tm
        
        dx = [f0,f1,f2,f3,f4,f5,f6,f7,f8,f9,f10]
        
        ID, IQ = self.dq_to_DQ_linear(self.angle, np.array([x[f'Id{self.bus}'],x[f'Iq{self.bus}']]), self.Id0, self.Iq0, x[f'Theta{self.bus}'])

        y = np.array([ID, IQ, x[f'Theta{self.bus}'], P, Q, wpll])

        return dx, y

    
    def init_state(self):
        
        V = self.V
        S = self.S
       
        Theta = np.angle(V)
        P = S.real
        Q = S.imag
       
        VD = V.real
        VQ = V.imag
        
        ID = (P*VD+Q*VQ)/(VD**2+VQ**2)
        IQ = (P*VQ-Q*VD)/(VD**2+VQ**2)
        
        Id, Iq = self.DQ_to_dq(self.angle, np.array([ID, IQ]))   
        Vd, Vq = self.DQ_to_dq(self.angle, np.array([VD, VQ]))   

        x = np.zeros(self.nx)
        x[self.x_idx[f'Xpll{self.bus}']] = 0
        x[self.x_idx[f'Theta{self.bus}']] = Theta
        x[self.x_idx[f'Id{self.bus}']] = Id
        x[self.x_idx[f'Iq{self.bus}']] = Iq
        x[self.x_idx[f'Md{self.bus}']] = Vd - Iq*self.Lt
        x[self.x_idx[f'Mq{self.bus}']] = Vq + Id*self.Lt
        x[self.x_idx[f'Xd{self.bus}']] = Id
        x[self.x_idx[f'Xq{self.bus}']] = Iq
        x[self.x_idx[f'Pm{self.bus}']] = P
        x[self.x_idx[f'Qm{self.bus}']] = Q
        x[self.x_idx[f'Vm{self.bus}']] = Vd
        return x
    
    
    def get_initial_input(self):
        # f'VD{self.bus}', f'VQ{self.bus}', f'Pref{bus}', f'Qref{bus}', 'Omega_REF'        
        return self.VD0, self.VD0, 0, 0, 0
    
    def set_ref(self, P=None, Q=None):
        if P is not None: self.Pref = P
        if Q is not None: self.Qref = Q
        self.update_arrays()    
        
class VdcQ_v2(dynamic_model):
    """
    - Outer and inner loops
    - Outer loop with proportionnal gain
    - P droop for the DC votlage
    - Power filters
    - Pll
    
    """
    def __init__(self, bus, busDC, Vdc, S, R = 0.01, L = 0.15, Droop = 0.05, Kp_pll = 50, Ki_pll = 0.1, Kp=300, Ki=1000, Kp_OL=0, Ki_OL=1/0.005, Tm=0.05):
        super().__init__()
    
        self.wn = 1
        self.Sn = 1e9
        self.Sb = 1e9
        self.bus = bus
        self.busDC = busDC
        self.Vdc0 = Vdc
        
        self.Tm=Tm*(100*np.pi)
        
        self.S = S
        self.V = 1
        self.angle = np.angle(self.V)
        self.Droop = Droop
        
        self.L = L
        self.R = R
        
        # self.Kp_pll = Kp_pll/(100*np.pi)
        # self.Ki_pll = Ki_pll/(100*np.pi)
        
        self.Kp_pll = Kp_pll/(100*np.pi)
        self.Ki_pll = Ki_pll/(100*np.pi)**2
        
        self.Kp = Kp
        self.Ki = Ki/(100*np.pi)

        self.Kp_OL = Kp_OL
        self.Ki_OL = Ki_OL/(100*np.pi)
        
        self.VD0 = 1
        self.VQ0 = 0
    
        self.ID0 = (np.real(self.S) * self.VD0 + np.imag(self.S) * self.VQ0) / (self.VD0**2 + self.VQ0**2)
        self.IQ0 = -(np.imag(self.S) * self.VD0 - np.real(self.S) * self.VQ0) / (self.VD0**2 + self.VQ0**2)
        
        self.VmD0 = self.VD0 + R*self.ID0 - L*self.IQ0
        self.VmQ0 = self.VQ0 + R*self.IQ0 + L*self.ID0
        self.Pdc0 = self.VmD0*self.ID0 + self.VmQ0*self.IQ0        
        
        [self.Vmd0,self.Vmq0]  = self.DQ_to_dq(self.angle, np.array([self.VmD0, self.VmQ0]))        
        [self.Vd0,self.Vq0]  = self.DQ_to_dq(self.angle, np.array([self.VD0, self.VQ0]))        
        self.Id0, self.Iq0 = self.DQ_to_dq(self.angle, np.array([self.ID0, self.IQ0]))   
        
        self.states = [f'Xpll{bus}', f'Theta{bus}', f'Id{self.bus}', f'Iq{self.bus}', f'Xd_OL{self.bus}', f'Xd{self.bus}', f'Xq{self.bus}',f'Pm{self.bus}']
        self.inputs = [f'VDC{busDC}', f'PrefDC{busDC}']
        self.refs = []
        self.parameters = ['wn','Sn','Sb','Kp_pll','Ki_pll', 'R', 'L', 'Kp_OL', 'Ki_OL', 'Kp', 'Ki']
        self.output = [f'IDC{busDC}',f'Pdc{busDC}']

        self.label = f'VdcQ{self.bus}'
        self.type = 'VdcQ'
        
        self.initialize_model()
        
    def make_dx_y(self):
        x = dict(zip(self.states,sp.symbols(['X[{:d}]'.format(i) for i in range(len(self.states))])))
        u = dict(zip(self.inputs,sp.symbols(['U[{:d}]'.format(i) for i in range(len(self.inputs))])))
        r = dict(zip(self.refs,sp.symbols(['R[{:d}]'.format(i) for i in range(len(self.refs))])))
        p = dict(zip(self.parameters,sp.symbols(['P[{:d}]'.format(i) for i in range(len(self.parameters))])))
        
        
        #### Reference frame conversion
        Vd, Vq = self.DQ_to_dq_linear(self.angle, np.array([0, 0]), self.VD0, self.VQ0, x[f'Theta{self.bus}'])
        P = self.Vd0*x[f'Id{self.bus}'] + self.Vq0*x[f'Iq{self.bus}'] + self.Id0*Vd + self.Iq0*Vq


        #### Calculations
        wpll = (p['Kp_pll']*Vq+x[f'Xpll{self.bus}']*p['Ki_pll'])
        
        VdcRef = self.Droop*(u[f'PrefDC{self.busDC}']-x[f'Pm{self.bus}'])
        
        id_ref = p['Kp_OL']*(VdcRef-u[f'VDC{self.busDC}']) + p['Ki_OL']*x[f'Xd_OL{self.bus}']
        iq_ref = 0
        
        vmd = - p['L']*iq_ref + (p['Kp']*(id_ref-x[f'Id{self.bus}']) + p['Ki']*x[f'Xd{self.bus}'])
        vmq = + p['L']*id_ref + (p['Kp']*(iq_ref-x[f'Iq{self.bus}']) + p['Ki']*x[f'Xq{self.bus}'])
        
        #### Differential equations 
        VmD, VmQ = self.dq_to_DQ_linear(self.angle, np.array([vmd, vmq]), self.Vmd0, self.Vmd0, x[f'Theta{self.bus}'])

        Pdc = self.VmD0*x[f'Id{self.bus}'] + self.VmQ0*x[f'Iq{self.bus}'] + self.ID0*VmD + self.IQ0*VmQ
        Idc = 1/self.Vdc0*Pdc - self.Pdc0/(self.Vdc0**2)*u[f'VDC{self.busDC}']
        
        
        f0 = Vq # dXpll
        f1 = wpll  # dtheta
        f2 = 1/p['L']*(vmd-Vd-p['R']*x[f'Id{self.bus}']+(1+wpll)*p['L']*x[f'Iq{self.bus}']) # dId
        f3 = 1/p['L']*(vmq-Vq-p['R']*x[f'Iq{self.bus}']-(1+wpll)*p['L']*x[f'Id{self.bus}']) # dIq
        f4 = (VdcRef-u[f'VDC{self.busDC}']) # dXd_OL Wrong
        f5 = (id_ref-x[f'Id{self.bus}']) # dXd
        f6 = (iq_ref-x[f'Iq{self.bus}']) # dXq
        f7 = (P-x[f'Pm{self.bus}'])/self.Tm
        
        dx = [f0,f1,f2,f3,f4,f5,f6,f7]
        
        ID, IQ = self.dq_to_DQ_linear(self.angle, np.array([x[f'Id{self.bus}'],x[f'Iq{self.bus}']]), self.Id0, self.Iq0, x[f'Theta{self.bus}'])

        y = np.array([Idc, Pdc])

        return dx, y

    
    def init_state(self):
        
        V = self.V
        S = self.S
       
        Theta = np.angle(V)
        P = S.real
        Q = S.imag
       
        VD = V.real
        VQ = V.imag
        
        ID = (P*VD+Q*VQ)/(VD**2+VQ**2)
        IQ = (P*VQ-Q*VD)/(VD**2+VQ**2)
        
        Id, Iq = self.DQ_to_dq(self.angle, np.array([ID, IQ]))   
        Vd, Vq = self.DQ_to_dq(self.angle, np.array([VD, VQ]))   
        #f'Xpll{bus}', f'Theta{bus}', f'Id{self.bus}', f'Iq{self.bus}', f'Xd_OL{self.bus}', f'Xd{self.bus}', f'Xq{self.bus}',f'Pm{self.bus}'

        x = np.zeros(self.nx)
        x[self.x_idx[f'Xpll{self.bus}']] = 0
        x[self.x_idx[f'Theta{self.bus}']] = Theta
        x[self.x_idx[f'Id{self.bus}']] = Id
        x[self.x_idx[f'Iq{self.bus}']] = Iq
        x[self.x_idx[f'Xd_OL{self.bus}']] = Id
        x[self.x_idx[f'Xd{self.bus}']] = Vd + Id*self.L
        x[self.x_idx[f'Xq{self.bus}']] = Vq - Iq*self.L
        x[self.x_idx[f'Pm{self.bus}']] = P
        return x
    
    
    def get_initial_input(self):
        # f'VD{self.bus}', f'VQ{self.bus}', Vdc   
        return self.VD0, self.VD0, self.Vdc0
    
    def set_ref(self, P=None, Q=None):
        if P is not None: self.Pref = P
        if Q is not None: self.Qref = Q
        self.update_arrays()
              
class GFM_v1(dynamic_model):
    """
    Includes
    - Outer reactive power loop
    - Voltage support with Q droop
    - No inner loop
    """
    def __init__(self, bus=1, R=0.01, L=0.001, Rv=0.04, Lv=0.4, V=1, S=0, Pd = 0.025, Qd = 0.02, Kpvc=0, Kivc=1/0.01, Kpcc = 0.1, Kicc = 1/0.1, Tm = 0.05):
        super().__init__()
        
        self.R = R
        self.L = L
        
        self.Rv = Rv
        self.Lv = Lv
        
        self.Tm = Tm*(100*np.pi)
        
        self.wn = 1
        self.bus = bus
        n=bus
        
        self.Pdroop = Pd
        self.Qdroop = Qd
        
        self.Kpvc = Kpvc
        self.Kivc = Kivc/(100*np.pi)
        
        self.Kpcc = Kpcc
        self.Kicc = Kicc/(100*np.pi)
        
        self.angle = np.angle(V)
        self.S = S
        self.V = V
        self.Vnrm = np.abs(V)
        
        self.VD0 = np.real(self.V)
        self.VQ0 = np.imag(self.V)        
        
        self.ID0 = (np.real(self.S) * self.VD0 + np.imag(self.S) * self.VQ0) / (self.VD0**2 + self.VQ0**2)
        self.IQ0 = -(np.imag(self.S) * self.VD0 - np.real(self.S) * self.VQ0) / (self.VD0**2 + self.VQ0**2)
               
        self.VmD0 = self.VD0 + R*self.ID0 - L*self.IQ0
        self.VmQ0 = self.VQ0 + R*self.IQ0 + L*self.ID0
        # self.Vmd0 = 1
        # self.Vmq0 = 0
        
        [self.Vmd0,self.Vmq0]  = self.DQ_to_dq(self.angle, np.array([self.VmD0, self.VmQ0]))        
        [self.Vd0,self.Vq0]  = self.DQ_to_dq(self.angle, np.array([self.VD0, self.VQ0]))        
        self.Id0, self.Iq0 = self.DQ_to_dq(self.angle, np.array([self.ID0, self.IQ0]))   
        
        self.states = [f'Id{n}',f'Iq{n}', f'theta{n}', f'Xvcd{n}', f'Xvcq{n}', f'Pm{n}', f'Qm{n}']
        self.inputs = [f'VD{n}',f'VQ{n}','V01', 'dTheta', 'Omega_REF']
        self.refs = []
        self.parameters = ['wn','R','L', 'Pdroop', 'Qdroop', 'Kpcc', 'Kicc', 'Kpvc', 'Kivc']
        self.output = [f'ID{n}1',f'IQ{n}1', f'Omega{n}', f'P_conv{n}', f'Q_conv{n}', f'Id{n}1',f'Iq{n}1']
        
        self.label = 'GFM_Conv'
        self.type = 'gen'

        self.initialize_model()
    
    def make_dx_y(self):
        
        x = dict(zip(self.states,sp.symbols(['X[{:d}]'.format(i) for i in range(len(self.states))])))
        u = dict(zip(self.inputs,sp.symbols(['U[{:d}]'.format(i) for i in range(len(self.inputs))])))
        r = dict(zip(self.refs,sp.symbols(['R[{:d}]'.format(i) for i in range(len(self.refs))])))
        p = dict(zip(self.parameters+self.calc_params,sp.symbols(['P[{:d}]'.format(i) for i in range(len(self.parameters+self.calc_params))])))
    
        #### Calculations
        
        theta = x[f'theta{self.bus}'] + u['dTheta']
        
        Id, Iq = self.DQ_to_dq_linear(self.angle, np.array([x[f'Id{self.bus}'], x[f'Iq{self.bus}']]), self.ID0, self.IQ0, theta)
        Vd, Vq = self.DQ_to_dq_linear(self.angle, np.array([u[f'VD{self.bus}'], u[f'VQ{self.bus}']]), self.VD0, self.VQ0, theta)
       
        P = self.VD0*x[f'Id{self.bus}'] + self.VQ0*x[f'Iq{self.bus}'] + self.ID0*u[f'VD{self.bus}'] + self.IQ0*u[f'VQ{self.bus}']
        Q = self.VQ0*x[f'Id{self.bus}'] - self.VD0*x[f'Iq{self.bus}'] + self.ID0*u[f'VQ{self.bus}'] - self.IQ0*u[f'VD{self.bus}']
        
        V_norm = self.Vd0/self.Vnrm*Vd + self.Vq0/self.Vnrm*Vq
               
        # Vd_ref = p['Kpcc']*(-x[f'Qm{self.bus}'] + V_norm*self.Qdroop) + p['Kicc']*x[f'Xq{self.bus}']
        # Vq_ref = 0
        
        Vd_ref = p['Kpvc']*(-x[f'Qm{self.bus}'])
        Vq_ref = 0
      
        Vmd = p['Kpcc']*(Vd_ref - Vd) + p['Kicc']*x[f'Xvcd{self.bus}']
        Vmq = p['Kpcc']*(Vq_ref - Vq) + p['Kicc']*x[f'Xvcq{self.bus}']
        # Vmd = Vd_ref 
        # Vmq = Vq_ref 
        
        
        VmD, VmQ = self.dq_to_DQ_linear(self.angle, np.array([Vmd, Vmq]), self.Vmd0, self.Vmq0, theta)

        Wn = -(x[f'Pm{self.bus}'])*p['Pdroop']
        
        dId = 1/p['L']*(VmD - u[f'VD{self.bus}'] - p['R']*x[f'Id{self.bus}'] + p['wn']*p['L']*x[f'Iq{self.bus}'])
        dIq = 1/p['L']*(VmQ - u[f'VQ{self.bus}'] - p['R']*x[f'Iq{self.bus}'] - p['wn']*p['L']*x[f'Id{self.bus}'])
     
        #### Differential equations 
        f1=dId # dId
        f2=dIq # dIq
        f3=Wn #dtheta
        f5= Vd_ref - Vd
        f6= Vq_ref - Vq
        f7= (P-x[f'Pm{self.bus}'])/self.Tm
        f8= (Q-x[f'Qm{self.bus}'])/self.Tm


        dx = [f1,f2,f3,f5,f6,f7,f8]
        
        #### Output: current injected on system base
        y = np.array([x[f'Id{self.bus}'],x[f'Iq{self.bus}'], Wn, P, Q, Id, Iq])

        return dx, y
    
    def init_state(self, V, S):
        
        I = (S/V).conjugate()
        P = S.real
        Q = S.imag
       
        VD = V.real
        VQ = V.imag
   
        ID = (P*VD+Q*VQ)/(VD**2+VQ**2)
        IQ = (P*VQ-Q*VD)/(VD**2+VQ**2)
        
        Id, Iq = self.DQ_to_dq(self.angle, np.array([ID, IQ]))        
        
        mVx = VD+self.R*ID-self.L*IQ
        mVy = VQ+self.R*IQ+self.L*ID
        
        Vd, Vq = self.DQ_to_dq(self.angle, np.array([mVx, mVy])) 
        
        
        self.V0 = abs(mVx+1j*mVy)

        x = np.zeros(self.nx)
        x[self.x_idx[f'Id{self.bus}']] = Id
        x[self.x_idx[f'Iq{self.bus}']] = Iq
        x[self.x_idx[f'theta{self.bus}']] = self.angle
        x[self.x_idx[f'Xvcd{self.bus}']] = Vd
        x[self.x_idx[f'Xvcq{self.bus}']] = Vq
        x[self.x_idx[f'Pm{self.bus}']] = P
        x[self.x_idx[f'Qm{self.bus}']] = Q

        
        return x    
    
    def get_initial_input(self, V, S): 
        # 'VD1','VQ1','V01', 'dTheta', 'Omega_REF'
        return self.VD0, self.VQ0, 0, 0, 0  

class GFM_v3(dynamic_model):
    def __init__(self, bus=1, R=0.01, L=0.001, V=1, S=0, Pd = 0.025, Kp=1, Ki=10, Tm=0.05):
        super().__init__()
        
        self.R = R
        self.L = L
        self.wn = 1
        self.bus = bus
        n=bus
        
        self.Pdroop = Pd
        self.Qdroop = 0.01
        
        self.Kp = Kp
        self.Ki = Ki/(100*np.pi)
        
        self.Tm = Tm*(100*np.pi)
        
        self.angle = np.angle(V)
        self.S = S
        self.V = V
        
        self.VD0 = np.real(self.V)
        self.VQ0 = np.imag(self.V)        
        
        self.ID0 = (np.real(self.S) * self.VD0 + np.imag(self.S) * self.VQ0) / (self.VD0**2 + self.VQ0**2)
        self.IQ0 = -(np.imag(self.S) * self.VD0 - np.real(self.S) * self.VQ0) / (self.VD0**2 + self.VQ0**2)

    
        self.VmD0 = self.VD0 + R*self.ID0 - L*self.IQ0
        self.VmQ0 = self.VQ0 + R*self.IQ0 + L*self.ID0      
        self.delta0 = np.arctan(self.VmQ0/self.VmD0)
        
        [self.Vmd0,self.Vmq0]  = self.DQ_to_dq(self.delta0, np.array([self.VmD0, self.VmQ0]))        
        [self.Vd0,self.Vq0]  = self.DQ_to_dq(self.delta0, np.array([self.VD0, self.VQ0]))
        [self.Id0, self.Iq0] = self.DQ_to_dq(self.delta0, np.array([self.ID0, self.IQ0]))        

        
        self.states = [f'Id{n}',f'Iq{n}', f'theta{n}', f'Xv{n}',f'Pm{n}']
        self.inputs = [f'VD{n}',f'VQ{n}','V01', 'dTheta', 'Omega_REF']
        self.refs = []
        self.parameters = ['wn','R','L', 'Pdroop', 'Kp', 'Ki']
        self.output = [f'ID{n}1',f'IQ{n}1', f'Omega{n}', f'P_conv{n}']
        
        self.label = 'GFM_Conv'
        self.type = 'gen'

        self.initialize_model()
    
    def make_dx_y(self):
        
        x = dict(zip(self.states,sp.symbols(['X[{:d}]'.format(i) for i in range(len(self.states))])))
        u = dict(zip(self.inputs,sp.symbols(['U[{:d}]'.format(i) for i in range(len(self.inputs))])))
        r = dict(zip(self.refs,sp.symbols(['R[{:d}]'.format(i) for i in range(len(self.refs))])))
        p = dict(zip(self.parameters+self.calc_params,sp.symbols(['P[{:d}]'.format(i) for i in range(len(self.parameters+self.calc_params))])))
    
        #### Calculations
        
        theta = x[f'theta{self.bus}'] + u['dTheta']
        
        V = sp.sqrt(u[f'VD{self.bus}']**2 + u[f'VQ{self.bus}']**2)
        # V = u['VD1']
        
        Vmd = p['Kp']*(u[f'VD{self.bus}']-V) + p['Ki']*x[f'Xv{self.bus}'] + 1
        Vmq = 0
        
        # Vd, Vq = self.dq_to_DQ_linear(self.delta0, np.array([u['VD1'], u['VQ1']]), self.Vd0, self.Vq0, theta)
        P = self.VD0*x[f'Id{self.bus}'] + self.VQ0*x[f'Iq{self.bus}'] + self.ID0*u[f'VD{self.bus}'] + self.IQ0*u[f'VQ{self.bus}']
        VmD, VmQ = self.dq_to_DQ_linear(self.delta0, np.array([Vmd, Vmq]), self.Vmd0, self.Vmq0, theta)

        
        Wn = -(x[f'Pm{self.bus}'])*p['Pdroop']
        
        dId = 1/p['L']*(VmD - u[f'VD{self.bus}'] - p['R']*x[f'Id{self.bus}'] + p['wn']*p['L']*x[f'Iq{self.bus}'])
        dIq = 1/p['L']*(VmQ - u[f'VQ{self.bus}'] - p['R']*x[f'Iq{self.bus}'] - p['wn']*p['L']*x[f'Id{self.bus}'])
     
        
        #### Differential equations 
        f1=dId # dId
        f2=dIq # dIq
        f3=Wn #dtheta
        f4=(u[f'V01']-V)
        f5 = (P-x[f'Pm{self.bus}'])/self.Tm

        dx = [f1,f2,f3,f4,f5]
        
        ID, IQ = self.dq_to_DQ_linear(self.delta0, np.array([x[f'Id{self.bus}'],x[f'Iq{self.bus}']]), self.Id0, self.Iq0, theta)

        #### Output: current injected on system base
        # y = np.array([ID,IQ, Wn, P])
        y = np.array([x[f'Id{self.bus}'],x[f'Iq{self.bus}'], Wn, P])

        return dx, y
    
    def init_state(self, V, S):
        
        I = (S/V).conjugate()
        P = S.real
        Q = S.imag
       
        VD = V.real
        VQ = V.imag
   
        ID = (P*VD+Q*VQ)/(VD**2+VQ**2)
        IQ = (P*VQ-Q*VD)/(VD**2+VQ**2)
        
        Id, Iq = self.DQ_to_dq(self.angle, np.array([ID, IQ]))        
        
        mVx = VD+self.R*ID-self.L*IQ
        mVy = VQ+self.R*IQ+self.L*ID
        
        
        self.V0 = abs(mVx+1j*mVy)

        x = np.zeros(self.nx)
        x[self.x_idx[f'Id{self.bus}']] = Id
        x[self.x_idx[f'Iq{self.bus}']] = Iq
        x[self.x_idx[f'theta{self.bus}']] = self.delta0
        x[self.x_idx[f'Xv{self.bus}']] = np.sqrt(mVx**2 + mVy**2)-1
        x[self.x_idx[f'Pm{self.bus}']] = P
        
        return x    
    
    def get_initial_input(self, V, S): 
        # 'VD1','VQ1','V01', 'dTheta', 'Omega_REF'
        return self.VD0, self.VQ0, 0, 0, 0  

class GFM_v4(dynamic_model):
    """
    Includes
    - P and Q droops
    - Filters for the power
    - VI
    - Voltage and Current controllers
    """
    def __init__(self, bus=1, R=0.01, L=0.001, Rv=0.04, Lv=0.4, V=1, S=0, Pd = 0.025, Qd = 0.02, Kpvc=0.09, Kivc=1/0.0055, Kpcc = 1.81, Kicc = 1/0.033, Tm = 0.05, Param=0):
        super().__init__()
        
        self.R = R
        self.L = L
        self.Param = Param
        
        self.Rv = Rv
        self.Lv = Lv
        
        self.Tm = Tm*(100*np.pi)
        
        self.wn = 1
        self.bus = bus
        n=bus
        
        self.Pdroop = Pd
        self.Qdroop = Qd
        
        self.Kpvc = Kpvc
        self.Kivc = Kivc/(100*np.pi)
        
        self.Kpcc = Kpcc
        self.Kicc = Kicc/(100*np.pi)
        
        self.angle = np.angle(V)
        self.S = S
        self.V = V
        
        self.VD0 = np.real(self.V)
        self.VQ0 = np.imag(self.V)        
        
        self.ID0 = (np.real(self.S) * self.VD0 + np.imag(self.S) * self.VQ0) / (self.VD0**2 + self.VQ0**2)
        self.IQ0 = -(np.imag(self.S) * self.VD0 - np.real(self.S) * self.VQ0) / (self.VD0**2 + self.VQ0**2)
               
        self.VmD0 = self.VD0 + R*self.ID0 - L*self.IQ0
        self.VmQ0 = self.VQ0 + R*self.IQ0 + L*self.ID0
        # self.Vmd0 = 1
        # self.Vmq0 = 0
        
        [self.Vmd0,self.Vmq0]  = self.DQ_to_dq(self.angle, np.array([self.VmD0, self.VmQ0]))        
        [self.Vd0,self.Vq0]  = self.DQ_to_dq(self.angle, np.array([self.VD0, self.VQ0]))        
        self.Id0, self.Iq0 = self.DQ_to_dq(self.angle, np.array([self.ID0, self.IQ0]))   
        
        self.states = [f'Id{n}',f'Iq{n}', f'theta{n}', f'Xccd{n}', f'Xccq{n}', f'Xvcd{n}', f'Xvcq{n}',f'Pm{n}',f'Qm{n}']
        self.inputs = [f'VD{n}',f'VQ{n}','V01', 'dTheta', 'Omega_REF']
        self.refs = []
        self.parameters = ['wn','R','L', 'Pdroop', 'Qdroop', 'Kpcc', 'Kicc', 'Kpvc', 'Kivc']
        self.output = [f'ID{n}1',f'IQ{n}1', f'Omega{n}', f'P_conv{n}', f'Q_conv{n}', f'Id{n}1',f'Iq{n}1']
        
        self.label = 'GFM_Conv'
        self.type = 'gen'

        self.initialize_model()
    
    def make_dx_y(self):
        
        x = dict(zip(self.states,sp.symbols(['X[{:d}]'.format(i) for i in range(len(self.states))])))
        u = dict(zip(self.inputs,sp.symbols(['U[{:d}]'.format(i) for i in range(len(self.inputs))])))
        r = dict(zip(self.refs,sp.symbols(['R[{:d}]'.format(i) for i in range(len(self.refs))])))
        p = dict(zip(self.parameters+self.calc_params,sp.symbols(['P[{:d}]'.format(i) for i in range(len(self.parameters+self.calc_params))])))
    
        #### Calculation
        
        P = self.VD0*x[f'Id{self.bus}'] + self.VQ0*x[f'Iq{self.bus}'] + self.ID0*u[f'VD{self.bus}'] + self.IQ0*u[f'VQ{self.bus}']
        Q = self.VQ0*x[f'Id{self.bus}'] - self.VD0*x[f'Iq{self.bus}'] + self.ID0*u[f'VQ{self.bus}'] - self.IQ0*u[f'VD{self.bus}']
        
        theta = x[f'theta{self.bus}'] + u['dTheta'] - self.Param*P
        
        Id, Iq = self.DQ_to_dq_linear(self.angle, np.array([x[f'Id{self.bus}'], x[f'Iq{self.bus}']]), self.ID0, self.IQ0, theta)
        Vd, Vq = self.DQ_to_dq_linear(self.angle, np.array([u[f'VD{self.bus}'], u[f'VQ{self.bus}']]), self.VD0, self.VQ0, theta)
       
       
               
        Vd_ref = -(Id*self.Rv - Iq*self.Lv)+(x[f'Qm{self.bus}'])*p['Qdroop']
        Vq_ref = -(Iq*self.Rv + Id*self.Lv)
        
        id_ref = p['Kpvc']*(Vd_ref - Vd) + p['Kivc']*x[f'Xvcd{self.bus}']
        iq_ref = p['Kpvc']*(Vq_ref - Vq) + p['Kivc']*x[f'Xvcq{self.bus}']
        
        
        Vmd = p['Kpcc']*(id_ref - Id) + p['Kicc']*x[f'Xccd{self.bus}'] - Iq*self.L
        Vmq = p['Kpcc']*(iq_ref - Iq) + p['Kicc']*x[f'Xccq{self.bus}'] + Id*self.L
        
        VmD, VmQ = self.dq_to_DQ_linear(self.angle, np.array([Vmd, Vmq]), self.Vmd0, self.Vmq0, theta)

        Wn = -(x[f'Pm{self.bus}'])*p['Pdroop'] 
        
        dId = 1/p['L']*(VmD - u[f'VD{self.bus}'] - p['R']*x[f'Id{self.bus}'] + p['wn']*p['L']*x[f'Iq{self.bus}'])
        dIq = 1/p['L']*(VmQ - u[f'VQ{self.bus}'] - p['R']*x[f'Iq{self.bus}'] - p['wn']*p['L']*x[f'Id{self.bus}'])
     
        
        #### Differential equations 
        f1=dId # dId
        f2=dIq # dIq
        f3=Wn #dtheta
        f4=(id_ref - Id)
        f5=(iq_ref - Iq)
        f6=(Vd_ref - Vd)
        f7=(Vq_ref - Vq)
        f8 = (P-x[f'Pm{self.bus}'])/self.Tm
        f9 = (Q-x[f'Qm{self.bus}'])/self.Tm


        dx = [f1,f2,f3,f4,f5,f6,f7,f8,f9]
        
        #### Output: current injected on system base
        y = np.array([x[f'Id{self.bus}'],x[f'Iq{self.bus}'], Wn, P, Q, Id, Iq])

        return dx, y
    
    def init_state(self):
        
        V = self.V
        S = self.S
        
        I = (S/V).conjugate()
        P = S.real
        Q = S.imag
       
        VD = V.real
        VQ = V.imag
   
        ID = (P*VD+Q*VQ)/(VD**2+VQ**2)
        IQ = (P*VQ-Q*VD)/(VD**2+VQ**2)
        
        Id, Iq = self.DQ_to_dq(self.angle, np.array([ID, IQ]))        
        
        mVx = VD+self.R*ID-self.L*IQ
        mVy = VQ+self.R*IQ+self.L*ID
        
        Vd, Vq = self.DQ_to_dq(self.angle, np.array([mVx, mVy])) 
        
        
        self.V0 = abs(mVx+1j*mVy)

        x = np.zeros(self.nx)
        x[self.x_idx[f'Id{self.bus}']] = Id
        x[self.x_idx[f'Iq{self.bus}']] = Iq
        x[self.x_idx[f'theta{self.bus}']] = self.angle
        x[self.x_idx[f'Xccd{self.bus}']] = Vd
        x[self.x_idx[f'Xccq{self.bus}']] = Vq
        x[self.x_idx[f'Xvcd{self.bus}']] = Id
        x[self.x_idx[f'Xvcq{self.bus}']] = Iq
        x[self.x_idx[f'Pm{self.bus}']] = P
        x[self.x_idx[f'Qm{self.bus}']] = Q

        
        return x    
    
    def get_initial_input(self): 
        # 'VD1','VQ1','V01', 'dTheta', 'Omega_REF'
        return self.VD0, self.VQ0, 0, 0, 0  

class GFM_v5(dynamic_model):
    """
    Includes
    - P and Q droops
    - Filters for the power
    - VI
    - Voltage and Current controllers
    - High frequency damping
    """
    def __init__(self, bus, busDC, Vdc, R, L, V, S, Rv=0.04, Lv=0.4, Pd = 0.025, Qd = 0.02, Kpvc=1, Kivc=1/0.02, Kpcc = 1, Kicc = 1/0.005, Tm = 0.05, T_hpf=0.001, R_f=1, k_p=0.05):
        super().__init__()
        
        self.R = R
        self.L = L
        self.k_p = k_p
        
        self.Rv = Rv
        self.Lv = Lv
        
        self.R_f = R_f

        self.Tm = Tm*(100*np.pi)
        self.T_hpf = T_hpf*(100*np.pi)
        
        self.wn = 1
        self.bus = bus
        self.busDC = busDC
        self.Vdc0 = Vdc
        n=bus
        
        self.K_d = Pd
        self.K_q = Qd
        
        self.Kpvc = Kpvc
        self.Kivc = Kivc/(100*np.pi)
        
        self.Kpcc = Kpcc
        self.Kicc = Kicc/(100*np.pi)
        
        self.angle = np.angle(V)
        self.S = S
        self.V = V
        
        self.VD0 = np.real(self.V)
        self.VQ0 = np.imag(self.V)        
        
        self.ID0 = (np.real(self.S) * self.VD0 + np.imag(self.S) * self.VQ0) / (self.VD0**2 + self.VQ0**2)
        self.IQ0 = -(np.imag(self.S) * self.VD0 - np.real(self.S) * self.VQ0) / (self.VD0**2 + self.VQ0**2)
               
        self.VmD0 = self.VD0 + R*self.ID0 - L*self.IQ0
        self.VmQ0 = self.VQ0 + R*self.IQ0 + L*self.ID0
        self.Pdc0 = self.VmD0*self.ID0 + self.VmQ0*self.IQ0
        
        [self.Vmd0,self.Vmq0]  = self.DQ_to_dq(self.angle, np.array([self.VmD0, self.VmQ0]))        
        [self.Vd0,self.Vq0]  = self.DQ_to_dq(self.angle, np.array([self.VD0, self.VQ0]))        
        self.Id0, self.Iq0 = self.DQ_to_dq(self.angle, np.array([self.ID0, self.IQ0]))   
        
        self.states = [f'Id{n}',f'Iq{n}', f'theta{n}', f'Xccd{n}', f'Xccq{n}', f'Xvcd{n}', f'Xvcq{n}',f'Pm{n}',f'Qm{n}',f'Xdf{n}',f'Xqf{n}']
        self.inputs = [f'VD{n}',f'VQ{n}',f'VDC{busDC}','V01', 'dTheta', 'Omega_REF']
        self.refs = ['ID0', 'IQ0', 'angle', 'VD0', 'VQ0', 'VD0', 'VQ0']
        self.parameters = ['wn','R','L', 'K_d', 'K_q', 'Kpcc', 'Kicc', 'Kpvc', 'Kivc', 'R_f', 'T_hpf', 'Tm', 'k_p', 'Rv', 'Lv']
        self.output = [f'ID{n}',f'IQ{n}',f'IDC{busDC}', f'Omega{n}', f'P_conv{n}', f'Q_conv{n}', f'Id{n}1',f'Iq{n}1', f'Vddamp{n}',f'Vqdamp{n}']
        
        self.label = 'GFM_Conv'
        self.type = 'gen'

        self.initialize_model()
    
    def make_dx_y(self):
        
        x = dict(zip(self.states,sp.symbols(['X[{:d}]'.format(i) for i in range(len(self.states))])))
        u = dict(zip(self.inputs,sp.symbols(['U[{:d}]'.format(i) for i in range(len(self.inputs))])))
        r = dict(zip(self.refs,sp.symbols(['R[{:d}]'.format(i) for i in range(len(self.refs))])))
        p = dict(zip(self.parameters+self.calc_params,sp.symbols(['P[{:d}]'.format(i) for i in range(len(self.parameters+self.calc_params))])))
    
        #### Calculation
        
        P = r['VD0']*x[f'Id{self.bus}'] + r['VQ0']*x[f'Iq{self.bus}'] + r['ID0']*u[f'VD{self.bus}'] + r['IQ0']*u[f'VQ{self.bus}']
        Q = r['VQ0']*x[f'Id{self.bus}'] - r['VD0']*x[f'Iq{self.bus}'] + r['ID0']*u[f'VQ{self.bus}'] - r['IQ0']*u[f'VD{self.bus}']
        
        theta = x[f'theta{self.bus}'] + u['dTheta'] - p['k_p']*x[f'Pm{self.bus}']
        
        Id, Iq = self.DQ_to_dq_linear(r['angle'], np.array([x[f'Id{self.bus}'], x[f'Iq{self.bus}']]), r['ID0'], r['IQ0'], theta)
        Vd, Vq = self.DQ_to_dq_linear(r['angle'], np.array([u[f'VD{self.bus}'], u[f'VQ{self.bus}']]), r['VD0'], r['VQ0'], theta)
       
        Vd_ref = -(Id*p['Rv'] - Iq*p['Lv'])+(x[f'Qm{self.bus}'])*p['K_q']
        Vq_ref = -(Iq*p['Rv'] + Id*p['Lv'])
        
        id_ref = p['Kpvc']*(Vd_ref - Vd) + p['Kivc']*x[f'Xvcd{self.bus}']
        iq_ref = p['Kpvc']*(Vq_ref - Vq) + p['Kivc']*x[f'Xvcq{self.bus}']
        
        id_hpf = -1/p['T_hpf']*x[f'Xdf{self.bus}'] + Id
        iq_hpf = -1/p['T_hpf']*x[f'Xqf{self.bus}'] + Iq
        
        Vd_damp = p['R_f']*id_hpf
        Vq_damp = p['R_f']*iq_hpf
        
        Vmd = p['Kpcc']*(id_ref - Id) + p['Kicc']*x[f'Xccd{self.bus}'] - Iq*p['L'] - Vd_damp
        Vmq = p['Kpcc']*(iq_ref - Iq) + p['Kicc']*x[f'Xccq{self.bus}'] + Id*p['L'] - Vq_damp
        
        VmD, VmQ = self.dq_to_DQ_linear(r['angle'], np.array([Vmd, Vmq]), self.Vmd0, self.Vmd0, theta)

        Pdc = self.VmD0*x[f'Id{self.bus}'] + self.VmQ0*x[f'Iq{self.bus}'] + self.ID0*VmD + self.IQ0*VmQ
        Idc = 1/self.Vdc0*Pdc - self.Pdc0/(self.Vdc0**2)*u[f'VDC{self.busDC}']
        
        Wn = -(x[f'Pm{self.bus}'])*p['K_d'] 
        
        dId = 1/p['L']*(VmD - u[f'VD{self.bus}'] - p['R']*x[f'Id{self.bus}'] + p['wn']*p['L']*x[f'Iq{self.bus}'])
        dIq = 1/p['L']*(VmQ - u[f'VQ{self.bus}'] - p['R']*x[f'Iq{self.bus}'] - p['wn']*p['L']*x[f'Id{self.bus}'])
     
        
        #### Differential equations 
        f1=dId # dId
        f2=dIq # dIq
        f3=Wn #dtheta
        f4=(id_ref - Id)
        f5=(iq_ref - Iq)
        f6=(Vd_ref - Vd)
        f7=(Vq_ref - Vq)
        f8 = (P-x[f'Pm{self.bus}'])/p['Tm']
        f9 = (Q-x[f'Qm{self.bus}'])/p['Tm']
        f10 = -1/p['T_hpf']*x[f'Xdf{self.bus}'] + Id
        f11 = -1/p['T_hpf']*x[f'Xqf{self.bus}'] + Iq

        dx = [f1,f2,f3,f4,f5,f6,f7,f8,f9,f10,f11]
        
        #### Output: current injected on system base
        y = np.array([x[f'Id{self.bus}'],x[f'Iq{self.bus}'], -Idc, Wn, P, Q, Id, Iq, Vd_damp, Vq_damp])

        return dx, y
    
    def init_state(self):
        
        V = self.V
        S = self.S
        
        I = (S/V).conjugate()
        P = S.real
        Q = S.imag
       
        VD = V.real
        VQ = V.imag
   
        ID = (P*VD+Q*VQ)/(VD**2+VQ**2)
        IQ = (P*VQ-Q*VD)/(VD**2+VQ**2)
        
        Id, Iq = self.DQ_to_dq(self.angle, np.array([ID, IQ]))        
        
        mVx = VD+self.R*ID-self.L*IQ
        mVy = VQ+self.R*IQ+self.L*ID
        
        Vd, Vq = self.DQ_to_dq(self.angle, np.array([mVx, mVy])) 
        
        
        self.V0 = abs(mVx+1j*mVy)

        x = np.zeros(self.nx)
        x[self.x_idx[f'Id{self.bus}']] = Id
        x[self.x_idx[f'Iq{self.bus}']] = Iq
        x[self.x_idx[f'theta{self.bus}']] = self.angle
        x[self.x_idx[f'Xccd{self.bus}']] = Vd
        x[self.x_idx[f'Xccq{self.bus}']] = Vq
        x[self.x_idx[f'Xvcd{self.bus}']] = Id
        x[self.x_idx[f'Xvcq{self.bus}']] = Iq
        x[self.x_idx[f'Pm{self.bus}']] = P
        x[self.x_idx[f'Qm{self.bus}']] = Q
        x[self.x_idx[f'Xdf{self.bus}']] = 0
        x[self.x_idx[f'Xqf{self.bus}']] = 0        
        return x    
    
    def get_initial_input(self): 
        # 'VD1','VQ1','V01', 'dTheta', 'Omega_REF'
        return self.VD0, self.VQ0, 0, 0, 0  

class GFM_PSCAD(dynamic_model):
    """
    Includes
    - P and Q droops
    - Filters for the power
    - VI
    - Voltage and Current controllers
    - High frequency damping
    """
    def __init__(self, bus, busDC, Vdc, R, L, V, S, Rv=0.04, Lv=0.4, Pd = 0.025, Qd = 0.0, Kpvc=1, Kivc=1/0.02, Kpcc = 1, Kicc = 1/0.005, Tm = 0.05, T_hpf=0.001, R_f=0, k_p=0.):
        super().__init__()
        
        self.R = R
        self.L = L
        self.k_p = k_p
        
        self.Rv = Rv
        self.Lv = Lv
        
        self.R_f = R_f

        self.Tm = Tm*(100*np.pi)
        self.T_hpf = T_hpf*(100*np.pi)
        
        self.wn = 1
        self.bus = bus
        self.busDC = busDC
        self.Vdc0 = Vdc
        n=bus
        
        self.K_d = Pd
        self.K_q = Qd
        
        self.Kpvc = Kpvc
        self.Kivc = Kivc/(100*np.pi)
        
        self.Kpcc = Kpcc
        self.Kicc = Kicc/(100*np.pi)
        
        self.angle = np.angle(V)
        self.S = S
        self.V = V
        
        self.VD0 = np.real(self.V)
        self.VQ0 = np.imag(self.V)        
        
        self.ID0 = (np.real(self.S) * self.VD0 + np.imag(self.S) * self.VQ0) / (self.VD0**2 + self.VQ0**2)
        self.IQ0 = -(np.imag(self.S) * self.VD0 - np.real(self.S) * self.VQ0) / (self.VD0**2 + self.VQ0**2)
               
        self.VmD0 = self.VD0 + R*self.ID0 - L*self.IQ0
        self.VmQ0 = self.VQ0 + R*self.IQ0 + L*self.ID0
        self.Pdc0 = self.VmD0*self.ID0 + self.VmQ0*self.IQ0
        
        [self.Vmd0,self.Vmq0]  = self.DQ_to_dq(self.angle, np.array([self.VmD0, self.VmQ0]))        
        [self.Vd0,self.Vq0]  = self.DQ_to_dq(self.angle, np.array([self.VD0, self.VQ0]))        
        self.Id0, self.Iq0 = self.DQ_to_dq(self.angle, np.array([self.ID0, self.IQ0]))   
        
        self.states = [f'Id{n}',f'Iq{n}', f'theta{n}', f'Xccd{n}', f'Xccq{n}', f'Xvcd{n}', f'Xvcq{n}',f'Pm{n}',f'Qm{n}']
        self.inputs = [f'VD{n}',f'VQ{n}',f'VDC{busDC}','V01', 'dTheta', 'Omega_REF']
        self.refs = ['ID0', 'IQ0', 'angle', 'VD0', 'VQ0', 'VD0', 'VQ0']
        self.parameters = ['wn','R','L', 'K_d', 'K_q', 'Kpcc', 'Kicc', 'Kpvc', 'Kivc', 'R_f', 'T_hpf', 'Tm', 'k_p', 'Rv', 'Lv']
        self.output = [f'ID{n}',f'IQ{n}',f'IDC{busDC}', f'Omega{n}', f'P_conv{n}', f'Q_conv{n}']
        
        self.label = 'GFM_Conv'
        self.type = 'gen'

        self.initialize_model()
    
    def make_dx_y(self):
        
        x = dict(zip(self.states,sp.symbols(['X[{:d}]'.format(i) for i in range(len(self.states))])))
        u = dict(zip(self.inputs,sp.symbols(['U[{:d}]'.format(i) for i in range(len(self.inputs))])))
        r = dict(zip(self.refs,sp.symbols(['R[{:d}]'.format(i) for i in range(len(self.refs))])))
        p = dict(zip(self.parameters+self.calc_params,sp.symbols(['P[{:d}]'.format(i) for i in range(len(self.parameters+self.calc_params))])))
    
        #### Calculation
        
        P = r['VD0']*x[f'Id{self.bus}'] + r['VQ0']*x[f'Iq{self.bus}'] + r['ID0']*u[f'VD{self.bus}'] + r['IQ0']*u[f'VQ{self.bus}']
        Q = r['VQ0']*x[f'Id{self.bus}'] - r['VD0']*x[f'Iq{self.bus}'] + r['ID0']*u[f'VQ{self.bus}'] - r['IQ0']*u[f'VD{self.bus}']
        
        theta = x[f'theta{self.bus}'] + u['dTheta'] - p['k_p']*x[f'Pm{self.bus}']
        
        Id, Iq = self.DQ_to_dq_linear(r['angle'], np.array([x[f'Id{self.bus}'], x[f'Iq{self.bus}']]), r['ID0'], r['IQ0'], theta)
        Vd, Vq = self.DQ_to_dq_linear(r['angle'], np.array([u[f'VD{self.bus}'], u[f'VQ{self.bus}']]), r['VD0'], r['VQ0'], theta)
       
        Vd_ref = -(Id*p['Rv'] - Iq*p['Lv'])+(x[f'Qm{self.bus}'])*p['K_q']
        Vq_ref = -(Iq*p['Rv'] + Id*p['Lv'])
        
        id_ref = p['Kpvc']*(Vd_ref - Vd) + p['Kivc']*x[f'Xvcd{self.bus}']
        iq_ref = p['Kpvc']*(Vq_ref - Vq) + p['Kivc']*x[f'Xvcq{self.bus}']
                
        Vmd = p['Kpcc']*(id_ref - Id) + p['Kicc']*x[f'Xccd{self.bus}'] - Iq*0.21
        Vmq = p['Kpcc']*(iq_ref - Iq) + p['Kicc']*x[f'Xccq{self.bus}'] + Id*0.21
        
        VmD, VmQ = self.dq_to_DQ_linear(r['angle'], np.array([Vmd, Vmq]), self.Vmd0, self.Vmd0, theta)

        Pdc = self.VmD0*x[f'Id{self.bus}'] + self.VmQ0*x[f'Iq{self.bus}'] + self.ID0*VmD + self.IQ0*VmQ
        Idc = 1/self.Vdc0*Pdc - self.Pdc0/(self.Vdc0**2)*u[f'VDC{self.busDC}']
        
        Wn = -(x[f'Pm{self.bus}'])*p['K_d'] 
        
        dId = 1/p['L']*(VmD - u[f'VD{self.bus}'] - p['R']*x[f'Id{self.bus}'] + p['wn']*p['L']*x[f'Iq{self.bus}'])
        dIq = 1/p['L']*(VmQ - u[f'VQ{self.bus}'] - p['R']*x[f'Iq{self.bus}'] - p['wn']*p['L']*x[f'Id{self.bus}'])
     
        
        #### Differential equations 
        f1=dId # dId
        f2=dIq # dIq
        f3=Wn #dtheta
        f4=(id_ref - Id)
        f5=(iq_ref - Iq)
        f6=(Vd_ref - Vd)
        f7=(Vq_ref - Vq)
        f8 = (P-x[f'Pm{self.bus}'])/p['Tm']
        f9 = (Q-x[f'Qm{self.bus}'])/p['Tm']
        # f10 = -1/p['T_hpf']*x[f'Xdf{self.bus}'] + Id
        # f11 = -1/p['T_hpf']*x[f'Xqf{self.bus}'] + Iq

        dx = [f1,f2,f3,f4,f5,f6,f7,f8,f9]
        
        #### Output: current injected on system base
        y = np.array([x[f'Id{self.bus}'],x[f'Iq{self.bus}'], -Idc, Wn, P, Q])

        return dx, y
    
    def init_state(self):
        
        V = self.V
        S = self.S
        
        I = (S/V).conjugate()
        P = S.real
        Q = S.imag
       
        VD = V.real
        VQ = V.imag
   
        ID = (P*VD+Q*VQ)/(VD**2+VQ**2)
        IQ = (P*VQ-Q*VD)/(VD**2+VQ**2)
        
        Id, Iq = self.DQ_to_dq(self.angle, np.array([ID, IQ]))        
        
        mVx = VD+self.R*ID-self.L*IQ
        mVy = VQ+self.R*IQ+self.L*ID
        
        Vd, Vq = self.DQ_to_dq(self.angle, np.array([mVx, mVy])) 
        
        
        self.V0 = abs(mVx+1j*mVy)

        x = np.zeros(self.nx)
        x[self.x_idx[f'Id{self.bus}']] = Id
        x[self.x_idx[f'Iq{self.bus}']] = Iq
        x[self.x_idx[f'theta{self.bus}']] = self.angle
        x[self.x_idx[f'Xccd{self.bus}']] = Vd
        x[self.x_idx[f'Xccq{self.bus}']] = Vq
        x[self.x_idx[f'Xvcd{self.bus}']] = Id
        x[self.x_idx[f'Xvcq{self.bus}']] = Iq
        x[self.x_idx[f'Pm{self.bus}']] = P
        x[self.x_idx[f'Qm{self.bus}']] = Q   
        return x    
    
    def get_initial_input(self): 
        # 'VD1','VQ1','V01', 'dTheta', 'Omega_REF'
        return self.VD0, self.VQ0, 0, 0, 0  


    
class GFM_v2_print(dynamic_model):
    """
    Includes
    - P and Q droops
    - Filters for the power
    - VI
    - Voltage and Current controllers
    - High frequency damping
    """
    def __init__(self, bus=1, R=0.01, L=0.001, V=1, S=0.5, Pd = 0.025, Qd = 0.02, Tm = 0.05, k_p=0.05):
        super().__init__()
        
        self.R = R
        self.L = L
        self.k_p = k_p        

        self.Tm = Tm*(100*np.pi)
        
        self.wn = 1
        self.bus = bus
        n=bus
        
        self.K_p = Pd
        self.K_q = Qd

        self.angle = np.angle(V)
        self.S = S
        self.V = V
        
        self.V_D0 = np.real(self.V)
        self.V_Q0 = np.imag(self.V)        
        
        self.I_D0 = (np.real(self.S) * self.V_D0 + np.imag(self.S) * self.V_Q0) / (self.V_D0**2 + self.V_Q0**2)
        self.I_Q0 = -(np.imag(self.S) * self.V_D0 - np.real(self.S) * self.V_Q0) / (self.V_D0**2 + self.V_Q0**2)
               
        self.V_mD0 = self.V_D0 + R*self.I_D0 - L*self.I_Q0
        self.V_mQ0 = self.V_Q0 + R*self.I_Q0 + L*self.I_D0
        
        [self.V_md0,self.V_mq0]  = self.DQ_to_dq(self.angle, np.array([self.V_mD0, self.V_mQ0]))        
        [self.V_d0,self.V_q0]  = self.DQ_to_dq(self.angle, np.array([self.V_D0, self.V_Q0]))        
        self.I_d0, self.I_q0 = self.DQ_to_dq(self.angle, np.array([self.I_D0, self.I_Q0]))   
        
        self.states = [f'Id{n}',f'Iq{n}', f'theta{n}',f'Pm{n}',f'Qm{n}']
        self.inputs = [f'VD{n}',f'VQ{n}']
        self.refs = []
        self.parameters = ['wn','R','L', 'K_p', 'K_q', 'Tm', 'k_p', 'I_D0', 'I_Q0', 'angle', 'V_D0', 'V_Q0', 'V_md0', 'V_mq0']
        self.output = [f'ID{n}1',f'IQ{n}1']
        
        self.label = 'GFM_Conv'
        self.type = 'gen'

        self.initialize_model()
    
    def make_dx_y(self):
        
        x = dict(zip(self.states,sp.symbols(['X[{:d}]'.format(i) for i in range(len(self.states))])))
        u = dict(zip(self.inputs,sp.symbols(['U[{:d}]'.format(i) for i in range(len(self.inputs))])))
        r = dict(zip(self.refs,sp.symbols(['R[{:d}]'.format(i) for i in range(len(self.refs))])))
        p = dict(zip(self.parameters+self.calc_params,sp.symbols(['P[{:d}]'.format(i) for i in range(len(self.parameters+self.calc_params))])))
    
        #### Calculation
        
        P = p['V_D0']*x[f'Id{self.bus}'] + p['V_Q0']*x[f'Iq{self.bus}'] + p['I_D0']*u[f'VD{self.bus}'] + p['I_Q0']*u[f'VQ{self.bus}']
        Q = p['V_Q0']*x[f'Id{self.bus}'] - p['V_D0']*x[f'Iq{self.bus}'] + p['I_D0']*u[f'VQ{self.bus}'] - p['I_Q0']*u[f'VD{self.bus}']
        
        theta = x[f'theta{self.bus}'] - p['k_p']*x[f'Pm{self.bus}']
        
        Id, Iq = self.DQ_to_dq_linear(p['angle'], np.array([x[f'Id{self.bus}'], x[f'Iq{self.bus}']]), p['I_D0'], p['I_Q0'], theta)
        Vd, Vq = self.DQ_to_dq_linear(p['angle'], np.array([u[f'VD{self.bus}'], u[f'VQ{self.bus}']]), p['V_D0'], p['V_Q0'], theta)
       
        Vd_ref = (x[f'Qm{self.bus}'])*p['K_q']
        Vq_ref = 0
        
        Vmd = Vd_ref
        Vmq = Vq_ref
        
        VmD, VmQ = self.dq_to_DQ_linear(p['angle'], np.array([Vmd, Vmq]), p['V_md0'], p['V_mq0'], theta)

        Wn = -(x[f'Pm{self.bus}'])*p['K_p'] 
        
        dId = 1/p['L']*(VmD - u[f'VD{self.bus}'] - p['R']*x[f'Id{self.bus}'] + p['wn']*p['L']*x[f'Iq{self.bus}'])
        dIq = 1/p['L']*(VmQ - u[f'VQ{self.bus}'] - p['R']*x[f'Iq{self.bus}'] - p['wn']*p['L']*x[f'Id{self.bus}'])
     
        
        #### Differential equations 
        f1=dId # dId
        f2=dIq # dIq
        f3=Wn #dtheta
        f8 = (P-x[f'Pm{self.bus}'])/p['Tm']
        f9 = (Q-x[f'Qm{self.bus}'])/p['Tm']

        dx = [f1,f2,f3,f8,f9]
        
        #### Output: current injected on system base
        y = np.array([x[f'Id{self.bus}'],x[f'Iq{self.bus}']])

        return dx, y
    
    def init_state(self, V, S):
        
        I = (S/V).conjugate()
        P = S.real
        Q = S.imag
       
        VD = V.real
        VQ = V.imag
   
        ID = (P*VD+Q*VQ)/(VD**2+VQ**2)
        IQ = (P*VQ-Q*VD)/(VD**2+VQ**2)
        
        Id, Iq = self.DQ_to_dq(self.angle, np.array([ID, IQ]))        
        
        mVx = VD+self.R*ID-self.L*IQ
        mVy = VQ+self.R*IQ+self.L*ID
        
        Vd, Vq = self.DQ_to_dq(self.angle, np.array([mVx, mVy])) 
        
        
        self.V0 = abs(mVx+1j*mVy)

        x = np.zeros(self.nx)
        x[self.x_idx[f'Id{self.bus}']] = Id
        x[self.x_idx[f'Iq{self.bus}']] = Iq
        x[self.x_idx[f'theta{self.bus}']] = self.angle
        x[self.x_idx[f'Pm{self.bus}']] = P
        x[self.x_idx[f'Qm{self.bus}']] = Q
        return x    
    
    def get_initial_input(self, V, S): 
        # 'VD1','VQ1','V01', 'dTheta', 'Omega_REF'
        return self.V_D0, self.V_Q0, 0, 0, 0  
    

class GFM_v21_print(dynamic_model):
    """
    Includes
    - P and Q droops
    - Filters for the power
    - VI
    - Voltage and Current controllers
    - High frequency damping
    """
    def __init__(self, bus=1, R=0.01, L=0.001, V=1, S=0.5, Pd = 0.025, Qd = 0.02, Tm = 0.05):
        super().__init__()
        
        self.R = R
        self.L = L

        self.Tm = Tm*(100*np.pi)
        
        self.wn = 1
        self.bus = bus
        n=bus
        
        self.K_p = Pd
        self.K_q = Qd

        self.angle = np.angle(V)
        self.S = S
        self.V = V
        
        self.V_D0 = np.real(self.V)
        self.V_Q0 = np.imag(self.V)        
        
        self.I_D0 = (np.real(self.S) * self.V_D0 + np.imag(self.S) * self.V_Q0) / (self.V_D0**2 + self.V_Q0**2)
        self.I_Q0 = -(np.imag(self.S) * self.V_D0 - np.real(self.S) * self.V_Q0) / (self.V_D0**2 + self.V_Q0**2)
               
        self.V_mD0 = self.V_D0 + R*self.I_D0 - L*self.I_Q0
        self.V_mQ0 = self.V_Q0 + R*self.I_Q0 + L*self.I_D0
        
        [self.V_md0,self.V_mq0]  = self.DQ_to_dq(self.angle, np.array([self.V_mD0, self.V_mQ0]))        
        [self.V_d0,self.V_q0]  = self.DQ_to_dq(self.angle, np.array([self.V_D0, self.V_Q0]))        
        self.I_d0, self.I_q0 = self.DQ_to_dq(self.angle, np.array([self.I_D0, self.I_Q0]))   
        
        self.states = [f'Id{n}',f'Iq{n}', f'theta{n}',f'Pm{n}',f'Qm{n}']
        self.inputs = [f'VD{n}',f'VQ{n}']
        self.refs = []
        self.parameters = ['wn','R','L', 'K_p', 'K_q', 'Tm','I_D0', 'I_Q0', 'angle', 'V_D0', 'V_Q0', 'V_md0', 'V_mq0']
        self.output = [f'ID{n}1',f'IQ{n}1']
        
        self.label = 'GFM_Conv'
        self.type = 'gen'

        self.initialize_model()
    
    def make_dx_y(self):
        
        x = dict(zip(self.states,sp.symbols(['X[{:d}]'.format(i) for i in range(len(self.states))])))
        u = dict(zip(self.inputs,sp.symbols(['U[{:d}]'.format(i) for i in range(len(self.inputs))])))
        r = dict(zip(self.refs,sp.symbols(['R[{:d}]'.format(i) for i in range(len(self.refs))])))
        p = dict(zip(self.parameters+self.calc_params,sp.symbols(['P[{:d}]'.format(i) for i in range(len(self.parameters+self.calc_params))])))
    
        #### Calculation
        
        P = p['V_D0']*x[f'Id{self.bus}'] + p['V_Q0']*x[f'Iq{self.bus}'] + p['I_D0']*u[f'VD{self.bus}'] + p['I_Q0']*u[f'VQ{self.bus}']
        Q = p['V_Q0']*x[f'Id{self.bus}'] - p['V_D0']*x[f'Iq{self.bus}'] + p['I_D0']*u[f'VQ{self.bus}'] - p['I_Q0']*u[f'VD{self.bus}']
        
        theta = x[f'theta{self.bus}']
        
        Id, Iq = self.DQ_to_dq_linear(p['angle'], np.array([x[f'Id{self.bus}'], x[f'Iq{self.bus}']]), p['I_D0'], p['I_Q0'], theta)
        Vd, Vq = self.DQ_to_dq_linear(p['angle'], np.array([u[f'VD{self.bus}'], u[f'VQ{self.bus}']]), p['V_D0'], p['V_Q0'], theta)
       
        Vd_ref = (x[f'Qm{self.bus}'])*p['K_q']
        Vq_ref = 0
        
        Vmd = Vd_ref
        Vmq = Vq_ref
        
        VmD, VmQ = self.dq_to_DQ_linear(p['angle'], np.array([Vmd, Vmq]), p['V_md0'], p['V_mq0'], theta)

        Wn = -(x[f'Pm{self.bus}'])*p['K_p'] 
        
        dId = 1/p['L']*(VmD - u[f'VD{self.bus}'] - p['R']*x[f'Id{self.bus}'] + p['wn']*p['L']*x[f'Iq{self.bus}'])
        dIq = 1/p['L']*(VmQ - u[f'VQ{self.bus}'] - p['R']*x[f'Iq{self.bus}'] - p['wn']*p['L']*x[f'Id{self.bus}'])
     
        
        #### Differential equations 
        f1=dId # dId
        f2=dIq # dIq
        f3=Wn #dtheta
        f8 = (P-x[f'Pm{self.bus}'])/p['Tm']
        f9 = (Q-x[f'Qm{self.bus}'])/p['Tm']

        dx = [f1,f2,f3,f8,f9]
        
        #### Output: current injected on system base
        y = np.array([x[f'Id{self.bus}'],x[f'Iq{self.bus}']])

        return dx, y
    
    def init_state(self, V, S):
        
        I = (S/V).conjugate()
        P = S.real
        Q = S.imag
       
        VD = V.real
        VQ = V.imag
   
        ID = (P*VD+Q*VQ)/(VD**2+VQ**2)
        IQ = (P*VQ-Q*VD)/(VD**2+VQ**2)
        
        Id, Iq = self.DQ_to_dq(self.angle, np.array([ID, IQ]))        
        
        mVx = VD+self.R*ID-self.L*IQ
        mVy = VQ+self.R*IQ+self.L*ID
        
        Vd, Vq = self.DQ_to_dq(self.angle, np.array([mVx, mVy])) 
        
        
        self.V0 = abs(mVx+1j*mVy)

        x = np.zeros(self.nx)
        x[self.x_idx[f'Id{self.bus}']] = Id
        x[self.x_idx[f'Iq{self.bus}']] = Iq
        x[self.x_idx[f'theta{self.bus}']] = self.angle
        x[self.x_idx[f'Pm{self.bus}']] = P
        x[self.x_idx[f'Qm{self.bus}']] = Q
        return x    
    
    def get_initial_input(self, V, S): 
        # 'VD1','VQ1','V01', 'dTheta', 'Omega_REF'
        return self.V_D0, self.V_Q0, 0, 0, 0  




class GFM_v22_print(dynamic_model):
    """
    Includes
    - P and Q droops
    - Filters for the power
    - VI
    - Voltage and Current controllers
    - High frequency damping
    """
    def __init__(self, bus=1, R=0.01, L=0.001, V=1, S=0.5, Pd = 0.025, Qd = 0.02, k_p=0.05):
        super().__init__()
        
        self.R = R
        self.L = L
        self.k_p = k_p
        
        self.wn = 1
        self.bus = bus
        n=bus
        
        self.K_p = Pd
        self.K_q = Qd

        self.angle = np.angle(V)
        self.S = S
        self.V = V
        
        self.V_D0 = np.real(self.V)
        self.V_Q0 = np.imag(self.V)        
        
        self.I_D0 = (np.real(self.S) * self.V_D0 + np.imag(self.S) * self.V_Q0) / (self.V_D0**2 + self.V_Q0**2)
        self.I_Q0 = -(np.imag(self.S) * self.V_D0 - np.real(self.S) * self.V_Q0) / (self.V_D0**2 + self.V_Q0**2)
               
        self.V_mD0 = self.V_D0 + R*self.I_D0 - L*self.I_Q0
        self.V_mQ0 = self.V_Q0 + R*self.I_Q0 + L*self.I_D0
        
        [self.V_md0,self.V_mq0]  = self.DQ_to_dq(self.angle, np.array([self.V_mD0, self.V_mQ0]))        
        [self.V_d0,self.V_q0]  = self.DQ_to_dq(self.angle, np.array([self.V_D0, self.V_Q0]))        
        self.I_d0, self.I_q0 = self.DQ_to_dq(self.angle, np.array([self.I_D0, self.I_Q0]))   
        
        self.states = [f'Id{n}',f'Iq{n}', f'theta{n}']
        self.inputs = [f'VD{n}',f'VQ{n}']
        self.refs = []
        self.parameters = ['wn','R','L', 'K_p', 'K_q', 'k_p','I_D0', 'I_Q0', 'angle', 'V_D0', 'V_Q0', 'V_md0', 'V_mq0']
        self.output = [f'ID{n}1',f'IQ{n}1', f'P_conv{n}', f'Q_conv{n}']
        
        self.label = 'GFM_Conv'
        self.type = 'gen'

        self.initialize_model()
    
    def make_dx_y(self):
        
        x = dict(zip(self.states,sp.symbols(['X[{:d}]'.format(i) for i in range(len(self.states))])))
        u = dict(zip(self.inputs,sp.symbols(['U[{:d}]'.format(i) for i in range(len(self.inputs))])))
        r = dict(zip(self.refs,sp.symbols(['R[{:d}]'.format(i) for i in range(len(self.refs))])))
        p = dict(zip(self.parameters+self.calc_params,sp.symbols(['P[{:d}]'.format(i) for i in range(len(self.parameters+self.calc_params))])))
    
        #### Calculation
        
        P = p['V_D0']*x[f'Id{self.bus}'] + p['V_Q0']*x[f'Iq{self.bus}'] + p['I_D0']*u[f'VD{self.bus}'] + p['I_Q0']*u[f'VQ{self.bus}']
        Q = p['V_Q0']*x[f'Id{self.bus}'] - p['V_D0']*x[f'Iq{self.bus}'] + p['I_D0']*u[f'VQ{self.bus}'] - p['I_Q0']*u[f'VD{self.bus}']
        
        theta = x[f'theta{self.bus}'] - p['k_p']*P
        
        Id, Iq = self.DQ_to_dq_linear(p['angle'], np.array([x[f'Id{self.bus}'], x[f'Iq{self.bus}']]), p['I_D0'], p['I_Q0'], theta)
        Vd, Vq = self.DQ_to_dq_linear(p['angle'], np.array([u[f'VD{self.bus}'], u[f'VQ{self.bus}']]), p['V_D0'], p['V_Q0'], theta)
       
        Vd_ref = Q*p['K_q']
        Vq_ref = 0
        
        Vmd = Vd_ref
        Vmq = Vq_ref
        
        VmD, VmQ = self.dq_to_DQ_linear(p['angle'], np.array([Vmd, Vmq]), p['V_md0'], p['V_mq0'], theta)

        Wn = -P*p['K_p'] 
        
        dId = 1/p['L']*(VmD - u[f'VD{self.bus}'] - p['R']*x[f'Id{self.bus}'] + p['wn']*p['L']*x[f'Iq{self.bus}'])
        dIq = 1/p['L']*(VmQ - u[f'VQ{self.bus}'] - p['R']*x[f'Iq{self.bus}'] - p['wn']*p['L']*x[f'Id{self.bus}'])
     
        
        #### Differential equations 
        f1=dId # dId
        f2=dIq # dIq
        f3=Wn #dtheta

        dx = [f1,f2,f3]
        
        #### Output: current injected on system base
        y = np.array([x[f'Id{self.bus}'],x[f'Iq{self.bus}'], P, Q])

        return dx, y
    
    def init_state(self, V, S):
        
        I = (S/V).conjugate()
        P = S.real
        Q = S.imag
       
        VD = V.real
        VQ = V.imag
   
        ID = (P*VD+Q*VQ)/(VD**2+VQ**2)
        IQ = (P*VQ-Q*VD)/(VD**2+VQ**2)
        
        Id, Iq = self.DQ_to_dq(self.angle, np.array([ID, IQ]))        
        
        mVx = VD+self.R*ID-self.L*IQ
        mVy = VQ+self.R*IQ+self.L*ID
        
        Vd, Vq = self.DQ_to_dq(self.angle, np.array([mVx, mVy])) 
        
        
        self.V0 = abs(mVx+1j*mVy)

        x = np.zeros(self.nx)
        x[self.x_idx[f'Id{self.bus}']] = Id
        x[self.x_idx[f'Iq{self.bus}']] = Iq
        x[self.x_idx[f'theta{self.bus}']] = self.angle
        return x    
    
    def get_initial_input(self, V, S): 
        # 'VD1','VQ1','V01', 'dTheta', 'Omega_REF'
        return self.V_D0, self.V_Q0, 0, 0, 0  


class GFM_VSM(dynamic_model):
    """
    Includes
    - P and Q droops
    - Filters for the power
    - VI
    - Voltage and Current controllers
    - High frequency damping
    """
    def __init__(self, bus=1, R=0.01, L=0.001, Rv=0.04, Lv=0.4, V=1, S=0, Pd = 0.025, Qd = 0.02, Kpvc=0.09, Kivc=1/0.0055, Kpcc = 1.81, Kicc = 1/0.033, Tm = 0.05, T_hpf=0.001, Rf=0, Td=0.05, Kd=50, Inertia=10):
        super().__init__()
        
        self.R = R
        self.L = L
        self.Inertia = Inertia*(100*np.pi)
        
        self.Rv = Rv
        self.Lv = Lv
        
        self.Rf = Rf

        self.Tm = Tm*(100*np.pi)
        self.T_hpf = T_hpf*(100*np.pi)
        self.Td = Td*(100*np.pi)
        self.Kd = Kd
        
        self.wn = 1
        self.bus = bus
        n=bus
        
        self.Pdroop = Pd
        self.Qdroop = Qd
        self.damp = 1/Pd
        
        self.Kpvc = Kpvc
        self.Kivc = Kivc/(100*np.pi)
        
        self.Kpcc = Kpcc
        self.Kicc = Kicc/(100*np.pi)
        
        self.angle = np.angle(V)
        self.S = S
        self.V = V
        
        self.VD0 = np.real(self.V)
        self.VQ0 = np.imag(self.V)        
        
        self.ID0 = (np.real(self.S) * self.VD0 + np.imag(self.S) * self.VQ0) / (self.VD0**2 + self.VQ0**2)
        self.IQ0 = -(np.imag(self.S) * self.VD0 - np.real(self.S) * self.VQ0) / (self.VD0**2 + self.VQ0**2)
               
        self.VmD0 = self.VD0 + R*self.ID0 - L*self.IQ0
        self.VmQ0 = self.VQ0 + R*self.IQ0 + L*self.ID0
        # self.Vmd0 = 1
        # self.Vmq0 = 0
        
        [self.Vmd0,self.Vmq0]  = self.DQ_to_dq(self.angle, np.array([self.VmD0, self.VmQ0]))        
        [self.Vd0,self.Vq0]  = self.DQ_to_dq(self.angle, np.array([self.VD0, self.VQ0]))        
        self.Id0, self.Iq0 = self.DQ_to_dq(self.angle, np.array([self.ID0, self.IQ0]))   
        
        self.states = [f'Id{n}',f'Iq{n}', f'theta{n}', f'Xccd{n}', f'Xccq{n}', f'Xvcd{n}', f'Xvcq{n}',f'Pm{n}',f'Qm{n}',f'Xdf{n}',f'Xqf{n}',f'wf{self.bus}',f'wn{self.bus}']
        self.inputs = [f'VD{n}',f'VQ{n}','V01', 'dTheta', 'Omega_REF']
        self.refs = []
        self.parameters = ['wn','R','L', 'Pdroop', 'Qdroop', 'Kpcc', 'Kicc', 'Kpvc', 'Kivc']
        self.output = [f'ID{n}1',f'IQ{n}1', f'Omega{n}', f'P_conv{n}', f'Q_conv{n}', f'Id{n}1',f'Iq{n}1', f'Vddamp{n}',f'Vqdamp{n}']
        
        self.label = 'GFM_Conv'
        self.type = 'gen'

        self.initialize_model()
    
    def make_dx_y(self):
        
        x = dict(zip(self.states,sp.symbols(['X[{:d}]'.format(i) for i in range(len(self.states))])))
        u = dict(zip(self.inputs,sp.symbols(['U[{:d}]'.format(i) for i in range(len(self.inputs))])))
        r = dict(zip(self.refs,sp.symbols(['R[{:d}]'.format(i) for i in range(len(self.refs))])))
        p = dict(zip(self.parameters+self.calc_params,sp.symbols(['P[{:d}]'.format(i) for i in range(len(self.parameters+self.calc_params))])))
    
        #### Calculation
        
        P = self.VD0*x[f'Id{self.bus}'] + self.VQ0*x[f'Iq{self.bus}'] + self.ID0*u[f'VD{self.bus}'] + self.IQ0*u[f'VQ{self.bus}']
        Q = self.VQ0*x[f'Id{self.bus}'] - self.VD0*x[f'Iq{self.bus}'] + self.ID0*u[f'VQ{self.bus}'] - self.IQ0*u[f'VD{self.bus}']
        
        Wn = x[f'wn{self.bus}']
        
        theta = x[f'theta{self.bus}'] + u['dTheta']
        
        Id, Iq = self.DQ_to_dq_linear(self.angle, np.array([x[f'Id{self.bus}'], x[f'Iq{self.bus}']]), self.ID0, self.IQ0, theta)
        Vd, Vq = self.DQ_to_dq_linear(self.angle, np.array([u[f'VD{self.bus}'], u[f'VQ{self.bus}']]), self.VD0, self.VQ0, theta)
       
       
               
        Vd_ref = -(Id*self.Rv - Iq*self.Lv)+(x[f'Qm{self.bus}'])*p['Qdroop']
        Vq_ref = -(Iq*self.Rv + Id*self.Lv)
        
        id_ref = p['Kpvc']*(Vd_ref - Vd) + p['Kivc']*x[f'Xvcd{self.bus}']
        iq_ref = p['Kpvc']*(Vq_ref - Vq) + p['Kivc']*x[f'Xvcq{self.bus}']
        
        id_hpf = -1/self.T_hpf*x[f'Xdf{self.bus}'] + Id
        iq_hpf = -1/self.T_hpf*x[f'Xqf{self.bus}'] + Iq
        
        yHPF = -1/self.Td*x[f'wf{self.bus}'] + x[f'wn{self.bus}'] 
        
        Vd_damp = self.Rf*id_hpf
        Vq_damp = self.Rf*iq_hpf
        
        Vmd = p['Kpcc']*(id_ref - Id) + p['Kicc']*x[f'Xccd{self.bus}'] - Iq*self.L - Vd_damp
        Vmq = p['Kpcc']*(iq_ref - Iq) + p['Kicc']*x[f'Xccq{self.bus}'] + Id*self.L - Vq_damp
        
        VmD, VmQ = self.dq_to_DQ_linear(self.angle, np.array([Vmd, Vmq]), self.Vmd0, self.Vmq0, theta)

        
        
        dId = 1/p['L']*(VmD - u[f'VD{self.bus}'] - p['R']*x[f'Id{self.bus}'] + p['wn']*p['L']*x[f'Iq{self.bus}'])
        dIq = 1/p['L']*(VmQ - u[f'VQ{self.bus}'] - p['R']*x[f'Iq{self.bus}'] - p['wn']*p['L']*x[f'Id{self.bus}'])
     
        
        #### Differential equations 
        f1=dId # dId
        f2=dIq # dIq
        f3=Wn #dtheta
        f4=(id_ref - Id)
        f5=(iq_ref - Iq)
        f6=(Vd_ref - Vd)
        f7=(Vq_ref - Vq)
        f8 = (P-x[f'Pm{self.bus}'])/self.Tm
        f9 = (Q-x[f'Qm{self.bus}'])/self.Tm
        f10 = -1/self.T_hpf*x[f'Xdf{self.bus}'] + Id
        f11 = -1/self.T_hpf*x[f'Xqf{self.bus}'] + Iq
        f12 = -1/self.Td*x[f'wf{self.bus}'] + x[f'wn{self.bus}']
        f13 =  1/self.Inertia*((-P-self.Kd*yHPF) - self.damp*x[f'wn{self.bus}'])

        dx = [f1,f2,f3,f4,f5,f6,f7,f8,f9,f10,f11,f12,f13]
        
        #### Output: current injected on system base
        y = np.array([x[f'Id{self.bus}'],x[f'Iq{self.bus}'], Wn, P, Q, Id, Iq, Vd_damp, Vq_damp])

        return dx, y
    
    def init_state(self):
        
        V = self.V
        S = self.S
        
        I = (S/V).conjugate()
        P = S.real
        Q = S.imag
       
        VD = V.real
        VQ = V.imag
   
        ID = (P*VD+Q*VQ)/(VD**2+VQ**2)
        IQ = (P*VQ-Q*VD)/(VD**2+VQ**2)
        
        Id, Iq = self.DQ_to_dq(self.angle, np.array([ID, IQ]))        
        
        mVx = VD+self.R*ID-self.L*IQ
        mVy = VQ+self.R*IQ+self.L*ID
        
        Vd, Vq = self.DQ_to_dq(self.angle, np.array([mVx, mVy])) 
        
        
        self.V0 = abs(mVx+1j*mVy)

        x = np.zeros(self.nx)
        x[self.x_idx[f'Id{self.bus}']] = Id
        x[self.x_idx[f'Iq{self.bus}']] = Iq
        x[self.x_idx[f'theta{self.bus}']] = self.angle
        x[self.x_idx[f'Xccd{self.bus}']] = Vd
        x[self.x_idx[f'Xccq{self.bus}']] = Vq
        x[self.x_idx[f'Xvcd{self.bus}']] = Id
        x[self.x_idx[f'Xvcq{self.bus}']] = Iq
        x[self.x_idx[f'Pm{self.bus}']] = P
        x[self.x_idx[f'Qm{self.bus}']] = Q
        x[self.x_idx[f'Xdf{self.bus}']] = 0
        x[self.x_idx[f'Xqf{self.bus}']] = 0        
        x[self.x_idx[f'wf{self.bus}']] = 0        
        x[self.x_idx[f'wn{self.bus}']] = 1        
        return x    
    
    def get_initial_input(self): 
        # 'VD1','VQ1','V01', 'dTheta', 'Omega_REF'
        return self.VD0, self.VQ0, 0, 0, 0  






class GFM_VSMDC(dynamic_model):
    """
    Includes
    - P and Q droops
    - Filters for the power
    - VI
    - Voltage and Current controllers
    - High frequency damping
    """
    def __init__(self, bus=1, busDC=1, Vdc= 1, R=0.01, L=0.001, Rv=0.04, Lv=0.4, V=1, S=0, Pd = 0.025, Qd = 0.02, Kpvc=0.09, Kivc=1/0.0055, Kpcc = 1.81, Kicc = 1/0.033, Tm = 0.05, T_hpf=0.001, Rf=0, Td=0.05, Kd=50, Inertia=10):
        super().__init__()
        
        self.R = R
        self.L = L
        self.Inertia = Inertia*(100*np.pi)
        
        self.Rv = Rv
        self.Lv = Lv
        
        self.Rf = Rf

        self.Tm = Tm*(100*np.pi)
        self.T_hpf = T_hpf*(100*np.pi)
        self.Td = Td*(100*np.pi)
        self.Kd = Kd
        
        self.wn = 1
        self.bus = bus
        self.busDC = busDC
        self.Vdc0 = Vdc
        n=bus
        
        self.Pdroop = Pd
        self.Qdroop = Qd
        self.damp = 1/Pd
        
        self.Kpvc = Kpvc
        self.Kivc = Kivc/(100*np.pi)
        
        self.Kpcc = Kpcc
        self.Kicc = Kicc/(100*np.pi)
        
        self.angle = np.angle(V)
        self.S = S
        self.V = V
        
        self.VD0 = np.real(self.V)
        self.VQ0 = np.imag(self.V)        
        
        self.ID0 = (np.real(self.S) * self.VD0 + np.imag(self.S) * self.VQ0) / (self.VD0**2 + self.VQ0**2)
        self.IQ0 = -(np.imag(self.S) * self.VD0 - np.real(self.S) * self.VQ0) / (self.VD0**2 + self.VQ0**2)
               
        self.VmD0 = self.VD0 + R*self.ID0 - L*self.IQ0
        self.VmQ0 = self.VQ0 + R*self.IQ0 + L*self.ID0
        self.Pdc0 = self.VmD0*self.ID0 + self.VmQ0*self.IQ0
        # self.Vmd0 = 1
        # self.Vmq0 = 0
        
        [self.Vmd0,self.Vmq0]  = self.DQ_to_dq(self.angle, np.array([self.VmD0, self.VmQ0]))        
        [self.Vd0,self.Vq0]  = self.DQ_to_dq(self.angle, np.array([self.VD0, self.VQ0]))        
        self.Id0, self.Iq0 = self.DQ_to_dq(self.angle, np.array([self.ID0, self.IQ0]))   
        
        self.states = [f'Id{n}',f'Iq{n}', f'theta{n}', f'Xccd{n}', f'Xccq{n}', f'Xvcd{n}', f'Xvcq{n}',f'Pm{n}',f'Qm{n}',f'Xdf{n}',f'Xqf{n}',f'wf{self.bus}',f'wn{self.bus}']
        self.inputs = [f'VD{n}',f'VQ{n}',f'VDC{busDC}','V01', 'dTheta', 'Omega_REF']
        self.refs = []
        self.parameters = ['wn','R','L', 'Pdroop', 'Qdroop', 'Kpcc', 'Kicc', 'Kpvc', 'Kivc']
        self.output = [f'ID{n}',f'IQ{n}',f'IDC{busDC}', f'Omega{n}', f'P_conv{n}', f'Q_conv{n}', f'Id{n}1',f'Iq{n}1', f'Pdc{busDC}']
        
        self.label = 'GFM_Conv'
        self.type = 'gen'

        self.initialize_model()
    
    def make_dx_y(self):
        
        x = dict(zip(self.states,sp.symbols(['X[{:d}]'.format(i) for i in range(len(self.states))])))
        u = dict(zip(self.inputs,sp.symbols(['U[{:d}]'.format(i) for i in range(len(self.inputs))])))
        r = dict(zip(self.refs,sp.symbols(['R[{:d}]'.format(i) for i in range(len(self.refs))])))
        p = dict(zip(self.parameters+self.calc_params,sp.symbols(['P[{:d}]'.format(i) for i in range(len(self.parameters+self.calc_params))])))
    
        #### Calculation
        
        P = self.VD0*x[f'Id{self.bus}'] + self.VQ0*x[f'Iq{self.bus}'] + self.ID0*u[f'VD{self.bus}'] + self.IQ0*u[f'VQ{self.bus}']
        Q = self.VQ0*x[f'Id{self.bus}'] - self.VD0*x[f'Iq{self.bus}'] + self.ID0*u[f'VQ{self.bus}'] - self.IQ0*u[f'VD{self.bus}']
        
        Wn = x[f'wn{self.bus}']
        
        theta = x[f'theta{self.bus}'] + u['dTheta']
        
        Id, Iq = self.DQ_to_dq_linear(self.angle, np.array([x[f'Id{self.bus}'], x[f'Iq{self.bus}']]), self.ID0, self.IQ0, theta)
        Vd, Vq = self.DQ_to_dq_linear(self.angle, np.array([u[f'VD{self.bus}'], u[f'VQ{self.bus}']]), self.VD0, self.VQ0, theta)
       
       
               
        Vd_ref = -(Id*self.Rv - Iq*self.Lv)+(x[f'Qm{self.bus}'])*p['Qdroop']
        Vq_ref = -(Iq*self.Rv + Id*self.Lv)
        
        id_ref = p['Kpvc']*(Vd_ref - Vd) + p['Kivc']*x[f'Xvcd{self.bus}']
        iq_ref = p['Kpvc']*(Vq_ref - Vq) + p['Kivc']*x[f'Xvcq{self.bus}']
        
        id_hpf = -1/self.T_hpf*x[f'Xdf{self.bus}'] + Id
        iq_hpf = -1/self.T_hpf*x[f'Xqf{self.bus}'] + Iq
        
        yHPF = -1/self.Td*x[f'wf{self.bus}'] + x[f'wn{self.bus}'] 
        
        Vd_damp = self.Rf*id_hpf
        Vq_damp = self.Rf*iq_hpf
        
        Vmd = p['Kpcc']*(id_ref - Id) + p['Kicc']*x[f'Xccd{self.bus}'] - Iq*self.L - Vd_damp
        Vmq = p['Kpcc']*(iq_ref - Iq) + p['Kicc']*x[f'Xccq{self.bus}'] + Id*self.L - Vq_damp
        
        VmD, VmQ = self.dq_to_DQ_linear(self.angle, np.array([Vmd, Vmq]), self.Vmd0, self.Vmq0, theta)

        Pdc = self.VmD0*x[f'Id{self.bus}'] + self.VmQ0*x[f'Iq{self.bus}'] + self.ID0*VmD + self.IQ0*VmQ
        Idc = 1/self.Vdc0*Pdc - self.Pdc0/(self.Vdc0**2)*u[f'VDC{self.busDC}']
        
        dId = 1/p['L']*(VmD - u[f'VD{self.bus}'] - p['R']*x[f'Id{self.bus}'] + p['wn']*p['L']*x[f'Iq{self.bus}'])
        dIq = 1/p['L']*(VmQ - u[f'VQ{self.bus}'] - p['R']*x[f'Iq{self.bus}'] - p['wn']*p['L']*x[f'Id{self.bus}'])
     
        
        #### Differential equations 
        f1=dId # dId
        f2=dIq # dIq
        f3=Wn #dtheta
        f4=(id_ref - Id)
        f5=(iq_ref - Iq)
        f6=(Vd_ref - Vd)
        f7=(Vq_ref - Vq)
        f8 = (P-x[f'Pm{self.bus}'])/self.Tm
        f9 = (Q-x[f'Qm{self.bus}'])/self.Tm
        f10 = -1/self.T_hpf*x[f'Xdf{self.bus}'] + Id
        f11 = -1/self.T_hpf*x[f'Xqf{self.bus}'] + Iq
        f12 = -1/self.Td*x[f'wf{self.bus}'] + x[f'wn{self.bus}']
        f13 =  1/self.Inertia*((-P-self.Kd*yHPF) - self.damp*x[f'wn{self.bus}'])

        dx = [f1,f2,f3,f4,f5,f6,f7,f8,f9,f10,f11,f12,f13]
        
        #### Output: current injected on system base
        y = np.array([x[f'Id{self.bus}'],x[f'Iq{self.bus}'], -Idc, Wn, P, Q, Id, Iq, Pdc])

        return dx, y
    
    def init_state(self):
        
        V = self.V
        S = self.S
        
        I = (S/V).conjugate()
        P = S.real
        Q = S.imag
       
        VD = V.real
        VQ = V.imag
   
        ID = (P*VD+Q*VQ)/(VD**2+VQ**2)
        IQ = (P*VQ-Q*VD)/(VD**2+VQ**2)
        
        Id, Iq = self.DQ_to_dq(self.angle, np.array([ID, IQ]))        
        
        mVx = VD+self.R*ID-self.L*IQ
        mVy = VQ+self.R*IQ+self.L*ID
        
        Vd, Vq = self.DQ_to_dq(self.angle, np.array([mVx, mVy])) 
        
        
        self.V0 = abs(mVx+1j*mVy)

        x = np.zeros(self.nx)
        x[self.x_idx[f'Id{self.bus}']] = Id
        x[self.x_idx[f'Iq{self.bus}']] = Iq
        x[self.x_idx[f'theta{self.bus}']] = self.angle
        x[self.x_idx[f'Xccd{self.bus}']] = Vd
        x[self.x_idx[f'Xccq{self.bus}']] = Vq
        x[self.x_idx[f'Xvcd{self.bus}']] = Id
        x[self.x_idx[f'Xvcq{self.bus}']] = Iq
        x[self.x_idx[f'Pm{self.bus}']] = P
        x[self.x_idx[f'Qm{self.bus}']] = Q
        x[self.x_idx[f'Xdf{self.bus}']] = 0
        x[self.x_idx[f'Xqf{self.bus}']] = 0        
        x[self.x_idx[f'wf{self.bus}']] = 0        
        x[self.x_idx[f'wn{self.bus}']] = 1        
        return x    
    
    def get_initial_input(self): 
        # 'VD1','VQ1','Vdc','V01', 'dTheta', 'Omega_REF'
        return self.VD0, self.VQ0, self.Vdc0, 0, 0, 0  

class DC_bus(dynamic_model): 
    def __init__(self,lnd,R,bus,V,Cbus=None):
        super().__init__()
        
        self.V = V
        self.bus = bus
        if Cbus == None:
            self.C = (lnd.Yshunt[self.bus-1].imag)
        else:
            self.C=Cbus
        self.R=R

        self.wn=1
        self.Sb=1e6
        
        self.connected_buses = np.where(lnd.Ybus[self.bus-1] != 0)[0]+1
        self.connected_buses = self.connected_buses[self.connected_buses != self.bus]  # Exclude self-loop
        
        self.states = [f'Vdc{self.bus}']
        self.inputs =  [f'IDC{self.bus}'] + [f'IDC{self.bus}{k}' for k in self.connected_buses]
        self.refs = []
        self.parameters = ['wn','Sb','C']

        self.output = [f'VDC{bus}']
        
        self.label = f'DCbus{self.bus}'
        self.type = 'DCbus'
       
        self.initialize_model()

    def make_dx_y(self):
        
        x = dict(zip(self.states,sp.symbols(['X[{:d}]'.format(i) for i in range(len(self.states))])))
        u = dict(zip(self.inputs,sp.symbols(['U[{:d}]'.format(i) for i in range(len(self.inputs))])))
        o = dict(zip(self.output,sp.symbols(['O[{:d}]'.format(i) for i in range(len(self.output))])))
        p = dict(zip(self.parameters+self.calc_params,sp.symbols(['P[{:d}]'.format(i) for i in range(len(self.parameters+self.calc_params))])))
        # r = dict(zip(self.refs,sp.symbols(['R[{:d}]'.format(i) for i in range(len(self.refs))])))
        
        
        I = u[f'IDC{self.bus}'] + sum(u[f'IDC{self.bus}{k}'] for k in self.connected_buses)
             
        f0= 1/p['C']*(I) # dVfd                                
        dx = [f0]
        Vdc = x[f'Vdc{self.bus}'] + self.R*I

        #### Output: voltage at each end
        y = np.array([Vdc])
        return dx, y
    
    
    def init_state(self):    
        x = np.zeros(self.nx)
        x[self.x_idx[f'Vdc{self.bus}']] = self.V
        return x
    
    
    def set_ui(self, *args):
        self.ui = np.array([self.x_If, self.x_It])
        
        
    def get_initial_input(self):
        return [0] * len(self.inputs)



class DC_VS(dynamic_model): 
    def __init__(self,bus,R):
        super().__init__()
               
        self.wn=1
        self.Sb=1e6
        self.bus=bus
        self.R = R
        
        self.states = []
        self.inputs = [f'VDC{self.bus}']
        self.refs = []
        self.parameters = ['wn','Sb','R']

        self.output = [f'IDC{bus}']
        
        self.label = f'DC_VS{self.bus}'
        self.type = 'DCVS'
       
        self.initialize_model()

    def make_dx_y(self):
        
        x = dict(zip(self.states,sp.symbols(['X[{:d}]'.format(i) for i in range(len(self.states))])))
        u = dict(zip(self.inputs,sp.symbols(['U[{:d}]'.format(i) for i in range(len(self.inputs))])))
        o = dict(zip(self.output,sp.symbols(['O[{:d}]'.format(i) for i in range(len(self.output))])))
        p = dict(zip(self.parameters+self.calc_params,sp.symbols(['P[{:d}]'.format(i) for i in range(len(self.parameters+self.calc_params))])))
        # r = dict(zip(self.refs,sp.symbols(['R[{:d}]'.format(i) for i in range(len(self.refs))])))

        I = -1/p['R']*u[f'VDC{self.bus}']
        dx = []
        #### Output: voltage at each end
        y = np.array([I])
        return dx, y
    
    def init_state(self):    
        return []
    
    def set_ui(self, *args):
        self.ui = np.array([self.x_If, self.x_It])
        
    def get_initial_input(self):
        return [0]


class AC_HUB(dynamic_model): 
    def __init__(self, C=0.01, n_WF=1, n_off=1, V=1):
        super().__init__()
        
        self.V = V
        self.Length = 1
        self.wn = 1
        self.Sf = 1e9
        self.St = 1e9
        self.Sb = 1e9
        self.Vb = 66e3
        self.C = C   #in uF
        
        self.bus = 1
        self.n_off=n_off
        self.n_WF=n_WF

        
        self.states = ['Vd', 'Vq']
        
        idc_inputs = [f'ID1{i+2}' for i in range(n_off)]
        iqc_inputs = [f'IQ1{i+2}' for i in range(n_off)]
        
        id1_inputs = [f'ID1{i+2+n_off}' for i in range(n_WF)]
        iq1_inputs = [f'IQ1{i+2+n_off}' for i in range(n_WF)]
        
        self.inputs = idc_inputs + iqc_inputs + id1_inputs + iq1_inputs
        
        
        self.refs = []
        self.parameters = ['wn','Sb','C']

        self.output = ['VD1','VQ1']
        
        self.label = 'Hub'
        self.type = 'hub'
       
        self.initialize_model()

    def make_dx_y(self):
        
        x = dict(zip(self.states,sp.symbols(['X[{:d}]'.format(i) for i in range(len(self.states))])))
        u = dict(zip(self.inputs,sp.symbols(['U[{:d}]'.format(i) for i in range(len(self.inputs))])))
        o = dict(zip(self.output,sp.symbols(['O[{:d}]'.format(i) for i in range(len(self.output))])))
        p = dict(zip(self.parameters+self.calc_params,sp.symbols(['P[{:d}]'.format(i) for i in range(len(self.parameters+self.calc_params))])))
        # r = dict(zip(self.refs,sp.symbols(['R[{:d}]'.format(i) for i in range(len(self.refs))])))
        
        Icd = sum(u[f'ID1{i+2}'] for i in range(self.n_off)) + sum(u[f'ID1{i+2+self.n_off}'] for i in range(self.n_WF))
        Icq = sum(u[f'IQ1{i+2}'] for i in range(self.n_off)) + sum(u[f'IQ1{i+2+self.n_off}'] for i in range(self.n_WF))     
             
        f0= 1/p['C']*(Icd) + p['wn']*x['Vq'] # dVfd        
        f1= 1/p['C']*(Icq) - p['wn']*x['Vd'] # dVfq
                        
        dx = [f0,f1]
        

        #### Output: voltage at each end
        y = np.array([x['Vd'],x['Vq']])
    
        return dx, y
    
    def init_state(self):
        V = self.V

        Vd = np.real(V)
        Vq = np.imag(V)
            
        x = np.zeros(self.nx)
        x[self.x_idx['Vd']] = Vd
        x[self.x_idx['Vq']] = Vq
        
        return x
    
    def set_ui(self, *args):
        self.ui = np.array([self.x_If, self.x_It])
        
        
    def get_initial_input(self):  
        
        
        V = self.V
        
        vD = V.real
        vQ = V.imag
        P = 0
        Q = 0
        
        ID_conv = (P*vD+Q*vQ)/(vD**2+vQ**2)
        IQ_conv = (P*vQ-Q*vD)/(vD**2+vQ**2)
        
        ID_WF = -ID_conv/self.n_off*self.n_WF
        IQ_WF = -IQ_conv/self.n_off*self.n_WF
        
        idc_inputs = [ID_conv for i in range(self.n_off)]
        iqc_inputs = [IQ_conv for i in range(self.n_off)]
        
        id1_inputs = [ID_WF for i in range(self.n_WF)]
        iq1_inputs = [IQ_WF for i in range(self.n_WF)]
                        
        return idc_inputs + iqc_inputs + id1_inputs + iq1_inputs   #TODO: power is zero as the power flow gives back a zero power

    
class AC_HUB2(dynamic_model): 
    def __init__(self, C_line=0.01, C_int = 0.01, n_WF=1, n_off=1, hub=1, V=1):
        super().__init__()
        
        self.Length = 1
        self.wn = 1
        self.Sf = 1e9
        self.St = 1e9
        self.Sb = 1e9
        self.Vb = 66e3
        self.bus = 1
        self.n_off=n_off
        self.n_WF=n_WF
        self.hub = hub
        self.V=V
        
        self.two_hubs = (n_WF > 2 or n_off > 2)
        self.hub_number = (2 if self.two_hubs else 1)
        
        self.states = [f'Vd{self.hub}', f'Vq{self.hub}']
        
        
        if hub==1:
            idc_inputs = [f'ID{self.hub}{i+1+self.hub_number}' for i in range(min(n_off,2))]
            iqc_inputs = [f'IQ{self.hub}{i+1+self.hub_number}' for i in range(min(n_off,2))]
                        
        else:
            idc_inputs = [f'ID{self.hub}{i+5}' for i in range(max(n_off-2,0))]
            iqc_inputs = [f'IQ{self.hub}{i+5}' for i in range(max(n_off-2,0))]
                         
                
        if hub == 1:
            idc_inputs.extend([f'ID{self.hub}{i+1+n_off+self.hub_number}' for i in range(min(n_WF, 2))])
            iqc_inputs.extend([f'IQ{self.hub}{i+1+n_off+self.hub_number}' for i in range(min(n_WF, 2))])
            self.C = min(n_WF, 2) * C_line + (C_int if self.two_hubs else 0)
        else:
            idc_inputs.extend([f'ID{self.hub}{i+5+n_off}' for i in range(max(n_WF - 2, 0))])
            iqc_inputs.extend([f'IQ{self.hub}{i+5+n_off}' for i in range(max(n_WF - 2, 0))])
            self.C = max(n_WF - 2, 0) * C_line + C_int

        
        if self.two_hubs:
            if hub==1:
                idc_inputs.append('ID12')
                iqc_inputs.append('IQ12')
            else:
                idc_inputs.append('ID21')
                iqc_inputs.append('IQ21')
                
                
        self.inputs = idc_inputs + iqc_inputs 

        self.d_in = idc_inputs
        self.q_in = iqc_inputs
        
        
        
        self.refs = []
        self.parameters = ['wn','Sb','C']

        self.output = [f'VD{self.hub}',f'VQ{self.hub}']
        
        self.label = 'Hub'
        self.type = 'hub'
       
        self.initialize_model()

    def make_dx_y(self):
        
        x = dict(zip(self.states,sp.symbols(['X[{:d}]'.format(i) for i in range(len(self.states))])))
        u = dict(zip(self.inputs,sp.symbols(['U[{:d}]'.format(i) for i in range(len(self.inputs))])))
        o = dict(zip(self.output,sp.symbols(['O[{:d}]'.format(i) for i in range(len(self.output))])))
        p = dict(zip(self.parameters+self.calc_params,sp.symbols(['P[{:d}]'.format(i) for i in range(len(self.parameters+self.calc_params))])))
        # r = dict(zip(self.refs,sp.symbols(['R[{:d}]'.format(i) for i in range(len(self.refs))])))
        
        
        Icd = sum(u[i] for i in self.d_in)
        Icq = sum(u[i] for i in self.q_in)

             
        f0= 1/self.C*(Icd) + p['wn']*x[f'Vq{self.hub}'] # dVfd        
        f1= 1/self.C*(Icq) - p['wn']*x[f'Vd{self.hub}'] # dVfq
                        
        dx = [f0,f1]
        

        #### Output: voltage at each end
        y = np.array([x[f'Vd{self.hub}'],x[f'Vq{self.hub}']])
    
        return dx, y
    
    def init_state(self):

        Vd = self.V.real
        Vq = self.V.imag
            
        x = np.zeros(self.nx)
        x[self.x_idx[f'Vd{self.hub}']] = Vd
        x[self.x_idx[f'Vq{self.hub}']] = Vq
        
        return x
    
    def set_ui(self, *args):
        self.ui = np.array([self.x_If, self.x_It])
        
        
    def get_initial_input(self):  
        vD = self.V.real
        vQ = self.V.imag
        P = 0
        Q = 0
        
        ID_conv = (P*vD+Q*vQ)/(vD**2+vQ**2)
        IQ_conv = (P*vQ-Q*vD)/(vD**2+vQ**2)
        
        ID_WF = -ID_conv/self.n_off*self.n_WF
        IQ_WF = -IQ_conv/self.n_off*self.n_WF
        
        idc_inputs = [ID_conv for i in range(self.n_off)]
        iqc_inputs = [IQ_conv for i in range(self.n_off)]
        
        id1_inputs = [ID_WF for i in range(self.n_WF)]
        iq1_inputs = [IQ_WF for i in range(self.n_WF)]
                        
        return idc_inputs + iqc_inputs + id1_inputs + iq1_inputs   #TODO: power is zero as the power flow gives back a zero power





   
class AC_bus(dynamic_model): 
    def __init__(self,lnd,bus,V,Convbus=True):
        super().__init__()
        self.bus=bus
        self.V=V
        self.wn=1
        self.C = (lnd.Yshunt[self.bus-1].imag)
        self.Convbus = Convbus
        self.states = [f'Vd{self.bus}', f'Vq{self.bus}']
        
        self.connected_buses = np.where(lnd.Ybus[self.bus-1] != 0)[0]+1
        self.connected_buses = self.connected_buses[self.connected_buses != self.bus]
        
        self.inputs = (
            [item for k in self.connected_buses for item in [f'ID{self.bus}{k}', f'IQ{self.bus}{k}']] +
            ([f'ID{self.bus}', f'IQ{self.bus}'] if Convbus else [])
        )        
        self.refs = []
        self.parameters = ['C','wn']
        self.output = [f'VD{bus}',f'VQ{bus}']
        
        self.label = f'ACbus{self.bus}'
        self.type = 'ACbus'
       
        self.initialize_model()

    def make_dx_y(self):
        
        x = dict(zip(self.states,sp.symbols(['X[{:d}]'.format(i) for i in range(len(self.states))])))
        u = dict(zip(self.inputs,sp.symbols(['U[{:d}]'.format(i) for i in range(len(self.inputs))])))
        o = dict(zip(self.output,sp.symbols(['O[{:d}]'.format(i) for i in range(len(self.output))])))
        p = dict(zip(self.parameters+self.calc_params,sp.symbols(['P[{:d}]'.format(i) for i in range(len(self.parameters+self.calc_params))])))
        # r = dict(zip(self.refs,sp.symbols(['R[{:d}]'.format(i) for i in range(len(self.refs))])))

        
        ID = ([u[f'ID{self.bus}']] + [u[f'ID{self.bus}{k}'] for k in self.connected_buses]
              if self.Convbus else [u[f'ID{self.bus}{k}'] for k in self.connected_buses])
        
        IQ = ([u[f'IQ{self.bus}']] + [u[f'IQ{self.bus}{k}'] for k in self.connected_buses]
              if self.Convbus else [u[f'IQ{self.bus}{k}'] for k in self.connected_buses])
             
        f0= (1 / p['C']) * sum(ID) + p['wn']*x[f'Vq{self.bus}'] # dVfd        
        f1= (1 / p['C']) * sum(IQ) - p['wn']*x[f'Vd{self.bus}'] # dVfq
                        
        dx = [f0,f1]
        

        #### Output: voltage at each end
        y = np.array([x[f'Vd{self.bus}'],x[f'Vq{self.bus}']])
    
        return dx, y
    
    def init_state(self):

        Vd = self.V.real
        Vq = self.V.imag
            
        x = np.zeros(self.nx)
        x[self.x_idx[f'Vd{self.bus}']] = Vd
        x[self.x_idx[f'Vq{self.bus}']] = Vq
        
        return x
    
    def set_ui(self, *args):
        self.ui = np.array([self.x_If, self.x_It])
        
        
    def get_initial_input(self):
        return [0] * len(self.inputs)



class ac_lineV2(dynamic_model): 
    def __init__(self, fr, to, L, R, Vfr, Vto):
        super().__init__()
        self.fr = fr
        self.to = to
        self.bus = to
        
        self.Vto=Vto
        self.Vfr=Vfr
        
        self.R = R  #in pu
        self.L = L   #in pu
        self.wn=1
        
        
        self.states = ['Ild','Ilq']
        self.inputs = [f'VD{self.to}',f'VQ{self.to}',f'VD{self.fr}',f'VQ{self.fr}']
        self.output = [f'ID{self.to}{self.fr}',f'IQ{self.to}{self.fr}',f'ID{self.fr}{self.to}',f'IQ{self.fr}{self.to}']
        self.refs = []

        self.parameters = ['R', 'L', 'wn']

        self.type = 'acline'
        self.label = f'ac_line{self.fr}{self.to}'
        
        self.initialize_model()

    def make_dx_y(self):
        
        x = dict(zip(self.states,sp.symbols(['X[{:d}]'.format(i) for i in range(len(self.states))])))
        u = dict(zip(self.inputs,sp.symbols(['U[{:d}]'.format(i) for i in range(len(self.inputs))])))
        r = dict(zip(self.refs,sp.symbols(['R[{:d}]'.format(i) for i in range(len(self.refs))])))
        p = dict(zip(self.parameters+self.calc_params,sp.symbols(['P[{:d}]'.format(i) for i in range(len(self.parameters+self.calc_params))])))
    
       
        #### Differential equations        
        f0=1/p['L'] * (u[f'VD{self.fr}'] - u[f'VD{self.to}'] - p['R']*x['Ild'] + p['L']*p['wn']*x['Ilq'] )
        f1=1/p['L'] * (u[f'VQ{self.fr}'] - u[f'VQ{self.to}'] - p['R']*x['Ilq'] - p['L']*p['wn']*x['Ild'] )      
                
        dx = [f0,f1]

        #### Output: voltage at each end
        y = np.array([x['Ild'],x['Ilq'],-x['Ild'],-x['Ilq']])
    
        return dx, y
    
    def init_state(self):
        I = (self.Vfr - self.Vto)/(self.R + 1j*self.L)
        x = np.zeros(self.nx)
        x[self.x_idx['Ild']] = I.real
        x[self.x_idx['Ilq']] = I.imag
        return x
    
    def set_ui(self, *args):
        self.ui = np.array([self.x_If, self.x_It])    
 
    def get_initial_input(self):  
        return [0,0,0,0]   #initialize the inputs






class ac_line(dynamic_model): 
    def __init__(self, fr=1, to=2, L=0.15, R=0.04, C=0.001, Sfr=0, Vto=1):
        super().__init__()
        self.fr = fr
        self.to = to
        self.bus = to
        self.Length = 1
        
        self.Vto=Vto
        self.Sfr=Sfr
        
        self.R = R  #in pu
        self.L = L   #in pu
        self.C = C
        
        self.G = 0.0
        self.wn = 1
        self.Sb = 1e9
        
        self.states = ['Ild','Ilq','Vcd','Vcq']
        self.inputs = [f'ID{self.to}',f'IQ{self.to}',f'VD{self.fr}',f'VQ{self.fr}']
        self.output = [f'VD{self.to}',f'VQ{self.to}',f'ID{self.fr}{self.to}',f'IQ{self.fr}{self.to}']
        self.refs = []

        self.parameters = ['wn','R', 'L', 'C', 'G']

        self.type = 'line'
        self.label = 'ac_line'
        
        self.initialize_model()

    def make_dx_y(self):
        
        x = dict(zip(self.states,sp.symbols(['X[{:d}]'.format(i) for i in range(len(self.states))])))
        u = dict(zip(self.inputs,sp.symbols(['U[{:d}]'.format(i) for i in range(len(self.inputs))])))
        r = dict(zip(self.refs,sp.symbols(['R[{:d}]'.format(i) for i in range(len(self.refs))])))
        p = dict(zip(self.parameters+self.calc_params,sp.symbols(['P[{:d}]'.format(i) for i in range(len(self.parameters+self.calc_params))])))
    
       
        #### Differential equations        
        f0= -p['R']/p['L'] * x['Ild'] + p['wn']*x['Ilq'] + 1/p['L']*(x['Vcd']-u[f'VD{self.fr}']) # dIld
        f1= -p['R']/p['L'] * x['Ilq'] - p['wn']*x['Ild'] + 1/p['L']*(x['Vcq']-u[f'VQ{self.fr}']) # dIlq
        f2= 1/p['C']*(u[f'ID{self.to}'] - x['Ild']) + p['wn']*x['Vcq'] # dVcd
        f3= 1/p['C']*(u[f'IQ{self.to}'] - x['Ilq']) - p['wn']*x['Vcd'] # dVcq
                
        dx = [f0,f1,f2,f3]

        #### Output: voltage at each end
        y = np.array([x['Vcd'],x['Vcq'],x['Ild'],x['Ilq']])
    
        return dx, y
    
    def init_state(self):
        P = self.Sfr.real
        Q = self.Sfr.imag
        vD = self.Vto.real
        vQ = self.Vto.imag
        
        ID = -(P*vD+Q*vQ)/(vD**2+vQ**2) #TODO this is the current before the capacitance. can be improved
        IQ = -(P*vQ-Q*vD)/(vD**2+vQ**2)
            
        x = np.zeros(self.nx)
        x[self.x_idx['Ild']] = ID
        x[self.x_idx['Ilq']] = IQ
        x[self.x_idx['Vcd']] = vD
        x[self.x_idx['Vcq']] = vQ
        return x
    
    def set_ui(self, *args):
        self.ui = np.array([self.x_If, self.x_It])    
 
    def get_initial_input(self):  
        P = self.Sfr.real
        Q = self.Sfr.imag
        vD = self.Vto.real
        vQ = self.Vto.imag
        
        ID = -(P*vD+Q*vQ)/(vD**2+vQ**2)
        IQ = -(P*vQ-Q*vD)/(vD**2+vQ**2)
        
        return [ID,IQ,vD,vQ]   #initialize the inputs



class dc_line(dynamic_model): 
    def __init__(self, fr=1, to=2, R=0.04, Vfr=0, Vto=1):
        super().__init__()
        self.fr = fr
        self.to = to
        self.bus = to
        self.Length = 1
        
        self.Vto=Vto
        self.Vfr=Vfr
        
        self.R = R  #in pu
        self.wn = 1
        self.Sb = 1e9
        
        self.states = []
        self.inputs = [f'VDC{self.fr}',f'VDC{self.to}']
        self.output = [f'IDC{self.fr}{self.to}',f'IDC{self.to}{self.fr}']
        self.refs = []

        self.parameters = ['wn','R']

        self.type = 'dcline'
        self.label = f'dc_line{self.fr}{self.to}'
        
        self.initialize_model()

    def make_dx_y(self):
        
        x = dict(zip(self.states,sp.symbols(['X[{:d}]'.format(i) for i in range(len(self.states))])))
        u = dict(zip(self.inputs,sp.symbols(['U[{:d}]'.format(i) for i in range(len(self.inputs))])))
        r = dict(zip(self.refs,sp.symbols(['R[{:d}]'.format(i) for i in range(len(self.refs))])))
        p = dict(zip(self.parameters+self.calc_params,sp.symbols(['P[{:d}]'.format(i) for i in range(len(self.parameters+self.calc_params))])))
                   
        dx = []
        Ifrto = 1/p['R']*(u[f'VDC{self.to}']-u[f'VDC{self.fr}'])

        #### Output: voltage at each end
        y = np.array([Ifrto, -Ifrto])
    
        return dx, y
    
    def init_state(self):
        return []
    
    def set_ui(self, *args):
        self.ui = np.array([self.x_If, self.x_It])    
 
    def get_initial_input(self):          
        return [0,0]   #initialize the inputs


class Transfo(dynamic_model): 
    def __init__(self, fr=1, to=2, L=0.15, R=0.04):
        super().__init__()
        self.fr = fr
        self.to = to
        self.bus = to
        self.Length = 1

        self.R = R  #in pu
        self.L = L   #in pu
        
        self.G = 0.0
        self.wn = 1
        self.Sb = 1e9
        
        self.states = []
        self.inputs = [f'ID{self.to}',f'IQ{self.to}',f'VD{self.fr}',f'VQ{self.fr}']
        self.output = [f'VD{self.to}',f'VQ{self.to}',f'ID{self.fr}{self.to}',f'IQ{self.fr}{self.to}']
        self.refs = []

        self.parameters = ['wn','R', 'L', 'G']

        self.type = 'line'
        self.label = 'Transformer'
        
        self.initialize_model()

    def make_dx_y(self):
        
        x = dict(zip(self.states,sp.symbols(['X[{:d}]'.format(i) for i in range(len(self.states))])))
        u = dict(zip(self.inputs,sp.symbols(['U[{:d}]'.format(i) for i in range(len(self.inputs))])))
        r = dict(zip(self.refs,sp.symbols(['R[{:d}]'.format(i) for i in range(len(self.refs))])))
        p = dict(zip(self.parameters+self.calc_params,sp.symbols(['P[{:d}]'.format(i) for i in range(len(self.parameters+self.calc_params))])))
    
       
        #### Differential equations        
        
        V1D = u[f'VD{self.fr}'] + self.R*u[f'ID{self.to}'] - self.L*u[f'IQ{self.to}']
        V1Q = u[f'VQ{self.fr}'] + self.R*u[f'IQ{self.to}'] + self.L*u[f'ID{self.to}']
         
        dx = []

        #### Output: voltage at each end
        y = np.array([V1D, V1Q,u[f'ID{self.to}'],u[f'IQ{self.to}']])
    
        return dx, y
    
    def init_state(self):
        x = np.array([])
        return x
    
    def set_ui(self, *args):
        self.ui = np.array([self.x_If, self.x_It])    
 
    def get_initial_input(self):  
        vD = 1
        vQ = 0
        P = 0
        Q = 0
        
        ID = -(P*vD+Q*vQ)/(vD**2+vQ**2)
        IQ = -(P*vQ-Q*vD)/(vD**2+vQ**2)
        
        return [ID,IQ,vD,vQ]   #initialize the inputs



class dc_linev2(dynamic_model): 
    def __init__(self, fr, to, R, L, Vfr=1, Vto=1):
        super().__init__()
        self.fr = fr
        self.to = to
        self.bus = to
        self.Length = 1
        
        self.Vto=Vto
        self.Vfr=Vfr
        
        self.R = R  #in pu
        self.L = L  #in pu
        self.wn = 1
        self.Sb = 1e9
        
        self.states = [f'Idc{self.fr}{self.to}']
        self.inputs = [f'VDC{self.fr}',f'VDC{self.to}']
        self.output = [f'IDC{self.fr}{self.to}',f'IDC{self.to}{self.fr}']
        self.refs = []

        self.parameters = ['wn','R']

        self.type = 'dcline'
        self.label = f'dc_line{self.fr}{self.to}'
        
        self.initialize_model()

    def make_dx_y(self):
        
        x = dict(zip(self.states,sp.symbols(['X[{:d}]'.format(i) for i in range(len(self.states))])))
        u = dict(zip(self.inputs,sp.symbols(['U[{:d}]'.format(i) for i in range(len(self.inputs))])))
        r = dict(zip(self.refs,sp.symbols(['R[{:d}]'.format(i) for i in range(len(self.refs))])))
        p = dict(zip(self.parameters+self.calc_params,sp.symbols(['P[{:d}]'.format(i) for i in range(len(self.parameters+self.calc_params))])))
        
        dI = 1/self.L*(u[f'VDC{self.to}'] - u[f'VDC{self.fr}'] - p['R']*x[f'Idc{self.fr}{self.to}'])

        dx = [dI]

        #### Output: voltage at each end
        y = np.array([x[f'Idc{self.fr}{self.to}'], -x[f'Idc{self.fr}{self.to}']])
    
        return dx, y
    
    def init_state(self):
        I = (self.Vto - self.Vfr)/self.R
        x = np.zeros(self.nx)
        x[self.x_idx[f'Idc{self.fr}{self.to}']] = I
        return [x]
    
    def set_ui(self, *args):
        self.ui = np.array([self.x_If, self.x_It])    
 
    def get_initial_input(self):          
        return [0,0]   #initialize the inputs





class InterC_state(dynamic_model): 
    def __init__(self, fr=1, to=2, L=0.15, R=0.04, V1=1, V2=2):
        super().__init__()
        self.fr = fr
        self.to = to
        self.bus = to
        self.V1=V1
        self.V2=V2

        self.R = R  #in pu
        self.L = L   #in pu
        
        self.G = 0.0
        self.wn = 1
        self.Sb = 1e9
        
        self.states = ['ID12','IQ12']
        self.inputs = ['VD1','VQ1','VD2','VQ2']
        self.output = ['ID12','IQ12','ID21','IQ21']
        self.refs = []

        self.parameters = ['wn','R', 'L', 'G']

        self.type = 'line'
        self.label = 'Interc'
        
        self.initialize_model()

    def make_dx_y(self):
        
        x = dict(zip(self.states,sp.symbols(['X[{:d}]'.format(i) for i in range(len(self.states))])))
        u = dict(zip(self.inputs,sp.symbols(['U[{:d}]'.format(i) for i in range(len(self.inputs))])))
        r = dict(zip(self.refs,sp.symbols(['R[{:d}]'.format(i) for i in range(len(self.refs))])))
        p = dict(zip(self.parameters+self.calc_params,sp.symbols(['P[{:d}]'.format(i) for i in range(len(self.parameters+self.calc_params))])))
    
       
        #### Differential equations            
        dID = 1/self.L*(u['VD1'] - u['VD2'] - p['R']*x['ID12'] + p['wn']*p['L']*x['IQ12'])
        dIQ = 1/self.L*(u['VQ1'] - u['VQ2'] - p['R']*x['IQ12'] - p['wn']*p['L']*x['ID12'])
    
         
        dx = [dID,dIQ]

        #### Output: voltage at each end
        y = np.array([-x['ID12'], -x['IQ12'], x['ID12'], x['IQ12']])
    
        return dx, y
    
    def init_state(self):
        I = (self.V1-self.V2)/(1j*self.L+self.R)
        ID=I.real
        IQ=I.imag
        x = np.zeros(self.nx)
        x[self.x_idx['ID12']] = ID
        x[self.x_idx['IQ12']] = IQ
        return x
    
    def set_ui(self, *args):
        self.ui = np.array([self.x_If, self.x_It])    
 
    def get_initial_input(self):  
        vD = 1
        vQ = 0
        P = 0
        Q = 0
        
        ID = -(P*vD+Q*vQ)/(vD**2+vQ**2)
        IQ = -(P*vQ-Q*vD)/(vD**2+vQ**2)
        
        return [1,0,1,0]   #initialize the inputs


   
class InterC(dynamic_model): 
    def __init__(self, fr=1, to=2, L=0.15, R=0.04, V1=1, V2=1):
        super().__init__()
        self.fr = fr
        self.to = to
        self.bus = to
        self.Length = 1

        self.R = R  #in pu
        self.L = L   #in pu
        
        self.V1 = V1  #in pu
        self.V2 = V2  #in pu
        
        self.wn = 1
        self.Sb = 1e9
        
        self.states = []
        self.inputs = ['VD1','VQ1','VD2','VQ2']
        self.output = ['ID12','IQ12','ID21','IQ21']
        self.refs = []

        self.parameters = ['wn','R', 'L']

        self.type = 'line'
        self.label = 'Transformer'
        
        self.initialize_model()

    def make_dx_y(self):
        
        x = dict(zip(self.states,sp.symbols(['X[{:d}]'.format(i) for i in range(len(self.states))])))
        u = dict(zip(self.inputs,sp.symbols(['U[{:d}]'.format(i) for i in range(len(self.inputs))])))
        r = dict(zip(self.refs,sp.symbols(['R[{:d}]'.format(i) for i in range(len(self.refs))])))
        p = dict(zip(self.parameters+self.calc_params,sp.symbols(['P[{:d}]'.format(i) for i in range(len(self.parameters+self.calc_params))])))
    
       
        #### Differential equations   
        ID = (self.R*(u['VD2']-u['VD1']) + self.L*(u['VQ2']-u['VQ1']))/(self.R+self.L)**2
        IQ = (self.R*(u['VQ2']-u['VQ1']) - self.L*(u['VD2']-u['VD1']))/(self.R+self.L)**2
        
        dx = []

        #### Output: voltage at each end
        y = np.array([ID, IQ, -ID, -IQ])
    
        return dx, y
    
    def init_state(self):
        x = np.array([])
        return x
    
    def set_ui(self, *args):
        self.ui = np.array([self.x_If, self.x_It])    
 
    def get_initial_input(self):  
        vD = 1
        vQ = 0
        P = 0
        Q = 0
        
        ID = -(P*vD+Q*vQ)/(vD**2+vQ**2)
        IQ = -(P*vQ-Q*vD)/(vD**2+vQ**2)
        
        return [ID,IQ,vD,vQ]   #initialize the inputs


class GFM(dynamic_model):
    def __init__(self, bus=1, R=0.01, L=0.001, n=1, ref=True):
        super().__init__()
        
        self.ref=True
        
        self.R = R
        self.L = L
        self.wn = 1
        self.bus = n
        
        self.Pdroop = 0.025
        self.Qdroop = 0.01
        
        self.Pref = 0.5
        self.Qref = 0
        
        self.Kp_CC = 2
        self.Ki_CC = 50
        
        self.Kp_VC = 10
        self.Ki_VC = 20
        
        self.Kp_OL = 0.005
        self.Ti_OL = 0.1           
        self.Lv = 0.15
        self.Rv = 0.05
        
        self.states = [f'Id{n}',f'Iq{n}', f'xd_CC{n}', f'xq_CC{n}', f'xd_VC{n}', f'xq_VC{n}', f'xd_OL{n}']
        self.inputs = ['VD1','VQ1','V01']
        self.refs = []
        self.parameters = ['wn','R','L']
        self.output = [f'IDc{n}',f'IQc{n}']
        
        self.label = 'GFM_Conv'
        self.type = 'gen'

        self.initialize_model()
    
    def make_dx_y(self):
        
        x = dict(zip(self.states,sp.symbols(['X[{:d}]'.format(i) for i in range(len(self.states))])))
        u = dict(zip(self.inputs,sp.symbols(['U[{:d}]'.format(i) for i in range(len(self.inputs))])))
        r = dict(zip(self.refs,sp.symbols(['R[{:d}]'.format(i) for i in range(len(self.refs))])))
        p = dict(zip(self.parameters+self.calc_params,sp.symbols(['P[{:d}]'.format(i) for i in range(len(self.parameters+self.calc_params))])))
    
        #### Calculations
        
        U_AC_ref = u['V01']
        
        Q = u['VQ1'] * x[f'Id{self.bus}'] - u['VD1'] * x[f'Iq{self.bus}'] 
        
        yi3 = U_AC_ref - u['V01'] - self.Qdroop*(self.Qref-Q)
        
        o9 = self.Kp_OL*yi3 + x[f'xd_OL{self.bus}']
        
        Ur_d_ref = 1+o9
        Ur_q_ref = 0
        
        Ur_d = Ur_d_ref - (self.Rv * x[f'Id{self.bus}'] - self.Lv * x[f'Iq{self.bus}'])
        Ur_q = Ur_q_ref - (self.Rv * x[f'Iq{self.bus}'] + self.Lv * x[f'Id{self.bus}'])
        
        yid = Ur_d - u['VD1'] # Measurement on the hub!! To be corrected
        yiq = Ur_q - u['VQ1'] # Measurement on the hub!! To be corrected
        
        id_ref = self.Kp_VC*yid + x[f'xd_VC{self.bus}']
        iq_ref = self.Kp_VC*yiq + x[f'xd_VC{self.bus}']
        
        yi1d = id_ref - x[f'Id{self.bus}']
        yi1q = iq_ref - x[f'Iq{self.bus}']
        
        o3 = self.Kp_CC*yi1d + x[f'xd_CC{self.bus}'] 
        o4 = self.Kp_CC*yi1q + x[f'xq_CC{self.bus}'] 
        
        Ud = o3 - self.L*x[f'Iq{self.bus}']
        Uq = o4 + self.L*x[f'Id{self.bus}']
        
        dIx = 1/p['L']*(Ud - u['VD1'] - p['R']*x[f'Id{self.bus}'] + p['wn']*p['L']*x[f'Iq{self.bus}'])
        dIy = 1/p['L']*(Uq - u['VQ1'] - p['R']*x[f'Iq{self.bus}'] - p['wn']*p['L']*x[f'Id{self.bus}'])
    
        #### Differential equations 
        f1=dIx # dIx
        f2=dIy # dIy
        f3 = self.Ki_CC*yi1d
        f4 = self.Ki_CC*yi1q
        f5 = self.Ki_VC*yid
        f6 = self.Ki_VC*yiq
        f7 = 1/self.Ti_OL*yi3        
        
        dx = [f1,f2,f3,f4,f5,f6,f7]
        
        #### Output: current injected on system base
        y = np.array([x[f'Id{self.bus}'],x[f'Iq{self.bus}']])
    
        return dx, y
    
    def init_state(self, V, S):
        I = (S/V).conjugate()
        Vx = V.real
        Vy = V.imag
        Ix = I.real
        Iy = I.imag
        
        mVx = Vx+self.R*Ix-self.L*Iy
        mVy = Vy+self.R*Iy+self.L*Ix
        self.V0 = abs(mVx+1j*mVy)

        x = np.zeros(self.nx)
        # x[self.x_idx['phi']] = np.angle(mVx+1j*mVy)
        x[self.x_idx[f'Id{self.bus}']] = Ix
        x[self.x_idx[f'Iq{self.bus}']] = Iy
        x[self.x_idx[f'xd_CC{self.bus}']] = mVx
        x[self.x_idx[f'xq_CC{self.bus}']] = mVy
        x[self.x_idx[f'xd_VC{self.bus}']] = 0
        x[self.x_idx[f'xq_VC{self.bus}']] = 0
        x[self.x_idx[f'xd_OL{self.bus}']] = 0
        
        return x    
    
    def get_bus_number(self):
        return 1
    
    def get_initial_input(self, V, S):
        vD = V.real
        vQ = V.imag
        v0 = 1
        
        return vD, vQ, v0   
    
    
    
gfm = GFM_v22_print()
A, B, C, D = compute_state_space_matrices(gfm)

# Use the same parameter and reference lists as in your model
parameters = gfm.parameters
refs = gfm.refs

# Create the symbols for substitution (must match how you defined them in make_dx_y)
P_syms = sp.symbols(['P[{:d}]'.format(i) for i in range(len(parameters))])
R_syms = sp.symbols(['R[{:d}]'.format(i) for i in range(len(refs))])

# Create the mapping dictionaries
P_map = {sym: sp.Symbol(name) for sym, name in zip(P_syms, parameters)}
R_map = {sym: sp.Symbol(name) for sym, name in zip(R_syms, refs)}

# === 2. Substitute in matrices ===
A_named = A.subs(P_map).subs(R_map)
B_named = B.subs(P_map).subs(R_map)
C_named = C.subs(P_map).subs(R_map)
D_named = D.subs(P_map).subs(R_map)

# === 3. (Optional) Display or export ===
# sp.pretty_print(A_named)
# Combine all matrices into a dictionary for easy export
matrices_latex = {
    'A': latex(A_named),
    'B': latex(B_named),
    'C': latex(C_named),
    'D': latex(D_named)
}

# Write LaTeX representations to a text file
with open("state_space_matrices.tex", "w") as f:
    for name, matrix_latex in matrices_latex.items():
        f.write(f"Matrix {name}:\n")
        f.write(f"\\[\n{matrix_latex}\n\\]\n\n")