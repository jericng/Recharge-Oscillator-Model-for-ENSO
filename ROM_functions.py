import numpy as np
import matplotlib.pyplot as plt
from ROM_schemes import *

def non_dim(T, h, dt, period, tau, tau_cor):
    """
    Non-dimensionalisation of the variables in the reduced coupled model.
    
    Parameters
    ----------
    T : float. SST anomaly
    h : float. Thermocline depth
    dt : float. Time-step
    period : float. Time taken to complete one revolution
    tau : float. Annual cycle period 
    tau_cor : float. Wind forcing correlation.
    Returns
    -------
    Non-dimensionalise parameters.

    """
    T = T / 7.5 # # Kelvin to non-dim
    h = h / 150 # metres to non-dim
    dt = dt / 2  # months to non-dim
    period = period / 2
    tau = tau / 2 # months to non-dim
    tau_cor = tau_cor / 2  # months to non-dim
    return T, h, dt, period, tau, tau_cor

def F(T,h,t,dt,mu_0,mu_ann,en,f_ann,f_ran,tau,tau_cor):
    """
    Defines the two ordinary diffential equations for ROM.    
    
    Parameters
    ----------
    T : float. SST anomaly
    h : float. Thermocline depth
    t : float. Total time for the simulation
    dt : float. Time-step
    mu_0 : float. Initial coupling coefficient
    mu_ann : float. Annual couplin coefficient
    en : float. Vary the degree of nonlineary 
    f_ann : float. Amplitude of the random forcing annually
    f_ran : float. Amplitude of the random forcing
    tau : float. Annual cycle period
    tau_cor : float. Wind forcing correlation

    Returns
    -------
    dTdt : differential equation for the SST anomaly 
    dhdt : differential equation for the thermocline depth
    """
    b_0 = 2.5; gamma = 0.75; c = 1;  r = 0.25; alpha = 0.125; xi_2 = 0
    xi_1 = wind_force(t,dt,tau,tau_cor,f_ann,f_ran)
    mu = coupling_coeff(t,tau,mu_0,mu_ann)
    b = b_0 * mu
    R = gamma * b - c
    
    dTdt = (R * T) + (gamma * h) - (en * (h + b * T)**3) + (gamma * xi_1) + xi_2
    dhdt = -(r * h) - (alpha * b * T) - (alpha * xi_1)
    
    return dTdt, dhdt

def Runge_Kutta_4th_order(T_init,h_init,nt,dt,mu_0,mu_ann,en,f_ann,f_ran,tau,tau_cor):
    """
    Implementation of the Runge-Kutta 4th order time scheme (RK4), which is a
    stable one.
    
    Parameters
    ----------
    T_init : float. Initial SST anomaly
    h_init : float. Initial thermocline 
    nt : float. Number of time-steps
    dt : float. Time-step
    mu_0 : float. Initial coupling coefficient
    mu_ann : float. Annual couplin coefficient
    en : float. Vary the degree of nonlineary 
    f_ann : float. Amplitude of the random forcing annually
    f_ran : float. Amplitude of the random forcing
    tau : float. Annual cycle period
    tau_cor : float. Wind forcing correlation

    Returns
    -------
    T : 1darray. SST anomaly after the ROM simulation.
    h : 1darray. Thermocline depth after the ROM simulation.

    """
    T = np.zeros(nt+1)  
    h = np.zeros(nt+1)
    T[0] = T_init
    h[0] = h_init
    for i in range(nt):
        t = i * dt
        k1,l1 = F(T[i], h[i], t, dt, mu_0, mu_ann, en, f_ann, f_ran, tau, \
                  tau_cor)
        k2,l2 = F(T[i]+(k1*dt)/2, h[i]+(l1*dt)/2, t+0.5*dt, dt, mu_0,mu_ann, \
                  en, f_ann,f_ran,tau,tau_cor)
        k3,l3 = F(T[i]+(k2*dt)/2, h[i]+(l2*dt)/2, t+0.5*dt, dt, mu_0,mu_ann,\
                  en, f_ann,f_ran,tau,tau_cor)
        k4,l4 = F(T[i]+k3*dt, h[i]+l3*dt, t+dt, dt, mu_0,mu_ann, en, f_ann, \
                  f_ran,tau,tau_cor)
       
        T[i+1] = T[i] + dt * (k1 + 2 * k2 + 2 * k3 + k4) / 6
        h[i+1] = h[i] + dt * (l1 + 2 * l2 + 2 * l3 + l4) / 6
    return T, h

def coupling_coeff(t, tau,mu_0, mu_ann):
    """
    Defines the coupling coefficient, representing the ocean-atmosphere 
    interactions. 
    Parameters
    ----------
    t : float. Total time for the simulation
    tau : float. Annual cycle period
    mu_0 : float. Initial coupling coefficient
    mu_ann : float. Annual couplin coefficient
    Returns
    -------
    mu : float. Coupling coefficient

    """
    mu = mu_0 * (1 + mu_ann * np.cos((2 * np.pi * t / tau) - (5 * np.pi / 6)))
    return mu

def wind_force(t,dt,tau, tau_cor,f_ann, f_ran):
    """
    Defines the external stochatistic wind forcing of the system.
    
    Parameters
    ----------
    t : float. Total time for the simulation
    dt : float. Time-step
    tau : float. Annual cycle period
    tau_cor : float. Wind forcing correlation
    f_ann : float. Amplitude of the random forcing annually
    f_ran : float. Amplitude of the random forcing

    Returns
    -------
    xi_1 : float. Random wind stress forcing added

    """
    W = np.random.uniform(-1, 1)
    xi_1 = f_ann * np.cos(2 * np.pi * t / tau) + f_ran * W * tau_cor / dt
    return xi_1


def ROM_neutral(dt, nop, period, mu_0, mu_ann, en, tau, tau_cor, f_ann, f_ran):  
    """
    Simulation of the ROM without external forcing (xi_1) and nonlinearity 
    (en=0) to represent the the neutral linear case.

    Parameters
    ----------
    dt : float. Time-step
    nop : int. Number of period
    period : float. Time taken to complete one revolution
    mu_0 : float. Initial coupling coefficient
    mu_ann : float. Annual couplin coefficient
    en : float. Vary the degree of nonlineary 
    tau : float. Annual cycle period
    tau_cor : float. Wind forcing correlation
    f_ann : float. Amplitude of the random forcing annually
    f_ran : float. Amplitude of the random forcing
    
    Returns: None
    """
    # Initial conditions
    T_init = 1.125
    h_init = 0     
    
    # Non-dimensionalize
    T, h, dt, period, tau, tau_cor = non_dim(T_init, h_init, dt, period, \
                                             tau, tau_cor) 
    nt = int(nop * period / dt)

    # Arrays
    t_values = np.arange(nt+1)*dt
    T_values, h_values = Runge_Kutta_4th_order(T,h,nt,dt, mu_0, mu_ann, en, \
                                               f_ann, f_ran, tau, tau_cor)
    
    # Time series and phase (Dimensionalize)
    fig, (axs1, axs2) = plt.subplots(1, 2, figsize=(11, 3), \
                                     gridspec_kw={'width_ratios': [2, 1]})
    axs1.plot(t_values * 2, T_values * 7.5, 'm-', label='$T_E$', linewidth=2)
    axs1.plot(t_values * 2, h_values * 15 , 'g-', label='$h_W$', linewidth=2)
    axs1.set_xlabel("$Time \; [months]$", fontsize=7)
    axs1.set_ylabel("$T_E \; [K]$, $h_W \; [dm]$", fontsize=7)
    axs1.set_title(f"(a) Time series (mu={mu_0:.2f})", fontsize=7, \
                   loc='center', y=-0.40)
    axs1.legend(loc='best')

    axs2.plot(T_values * 7.5, h_values * 15, 'c-', label='$T_{E}$, $h_{W}$', \
              linewidth=2)
    axs2.plot(T_values[-1] * 7.5, h_values[-1] * 15, 'ro', markersize=8)
    axs2.set_xlabel("$T_E \; [K]$", fontsize=7)
    axs2.set_ylabel("$h_W \; [dm]$", fontsize=7)
    axs2.set_title(f"(b) Phase plot (mu={mu_0:.2f})", fontsize=8, \
                   loc='center', y=-0.40)
    axs2.legend(loc='best')
    
    plt.suptitle("Task A: Neutral Linear", y=0.92, fontsize=10)
    
    plt.tight_layout()
    plt.show()

    
def ROM_stability(dt, period, mu_0, mu_ann, en, tau, tau_cor, f_ann, f_ran):
    """
    Analyse the stability of the RK4 numerically by running the simulation for
    multiple periods.
 
    Parameters
    ----------
    dt : float. Time-step
    period : float. Time taken to complete one revolution
    mu_0 : float. Initial coupling coefficient
    mu_ann : float. Annual couplin coefficient
    en : float. Vary the degree of nonlineary 
    tau : float. Annual cycle period
    tau_cor : float. Wind forcing correlation
    f_ann : float. Amplitude of the random forcing annually
    f_ran : float. Amplitude of the random forcing
    
    Returns: None
    """
    nop_values = [10, 50, 100]
    letters = ['a', 'b', 'c']
    # Initial conditions
    T_init = 1.125
    h_init = 0  
    
    # Non-dimensionalized
    T, h, dt, period, tau, tau_cor = non_dim(T_init, h_init, dt, period,  
                                             tau, tau_cor)
    
    fig, axs = plt.subplots(1, len(nop_values), figsize=(11, 3))
    for i, nop in enumerate(nop_values):
        nt = int(nop * period / dt)
  
        # Arrays
        T_values, h_values = Runge_Kutta_4th_order(T, h, nt, dt, mu_0, mu_ann,\
                                                   en, f_ann, f_ran, \
                                                       tau, tau_cor)
        
        # Phase plot (Dimensionalize)
        axs[i].plot(T_values * 7.5, h_values * 15, 'c-', \
                    label='$T_{E}$, $h_{W}$', linewidth=2)
        axs[i].plot(T_values[-1] * 7.5, h_values[-1] * 15, 'ro', markersize=8)
        axs[i].set_xlabel("$T_E \; [K]$", fontsize=7)
        axs[i].set_ylabel("$h_W \; [dm]$", fontsize=7)
        axs[i].set_title(f"({letters[i]}) Phase plot (mu={mu_0:.2f}, \
                         period={nop})", fontsize=8, loc='center', y=-0.40)
        axs[i].legend(loc='best')
    
    plt.suptitle("Task A: RK4 stability", y=0.92, fontsize=10)
    
    plt.tight_layout()
    plt.show
    
def ROM_crit(dt, nop, period, mu_ann, en, tau, tau_cor, f_ann, f_ran):  
    """
    Simulation of the ROM for 5 periods around sub-critical (mu<2/3)
    super-critical regions (mu>2/3).

    Parameters
    ----------
    dt : float. Time-step
    nop : int. Number of period
    period : float. Time taken to complete one revolution
    mu_0 : float. Initial coupling coefficient
    mu_ann : float. Annual couplin coefficient
    en : float. Vary the degree of nonlineary 
    tau : float. Annual cycle period
    tau_cor : float. Wind forcing correlation
    f_ann : float. Amplitude of the random forcing annually
    f_ran : float. Amplitude of the random forcing
    
    Returns: None
    """
    # Constants
    mu_values = [0.64, 0.75]
    letters = ['a', 'c', 'b', 'd']
               
    # Initial conditions
    T_init = 1.125
    h_init = 0     
    
    # Non-dimensionalize  
    T, h, dt, period, tau, tau_cor = non_dim(T_init, h_init, dt, period, \
                                             tau, tau_cor)
    nt = int(nop * period / dt)
  
    fig, axs = plt.subplots(len(mu_values), 2, figsize=(11, 5))  
    for i, mu in enumerate(mu_values):
        # Arrays
        t_values = np.arange(nt + 1) * dt
        T_values, h_values = Runge_Kutta_4th_order(T, h, nt, dt, mu, mu_ann, \
                                                   en, f_ann, f_ran, \
                                                       tau, tau_cor)
        
        # Time series plot
        axs[i, 0].plot(t_values * 2, T_values * 7.5, 'm-', \
                       label='$T_E$', linewidth=2)
        axs[i, 0].plot(t_values * 2, h_values * 15, 'g-', \
                       label='$h_W$', linewidth=2)
        axs[i, 0].set_xlabel("$Time \; [months]$", fontsize=7)
        axs[i, 0].set_ylabel("$T_E \; [K]$, $h_W \; [dm]$", fontsize=7)
        axs[i, 0].set_title(f"({letters[i]}) Time series (mu = {mu})", \
                            fontsize=8, loc='center', y=-0.40)
        axs[i, 0].legend(loc='best')
        
        # Phase plot
        axs[i, 1].plot(T_values * 7.5, h_values * 15, 'c-', \
                       label='$T_{E}$, $h_{W}$', linewidth=2)
        axs[i, 1].plot(T_values[-1] * 7.5, h_values[-1] * 15, 'ro', \
                       markersize=8)  # Add red circle at last value
        axs[i, 1].set_xlabel("$T_E \; [K]$", fontsize=7)
        axs[i, 1].set_ylabel("$h_W \; [dm]$", fontsize=7)
        axs[i, 1].set_title(f"({letters[i+2]}) Phase plot (mu = {mu})", \
                            fontsize=8, loc='center', y=-0.40)
        axs[i, 1].legend(loc='best')
        
    plt.suptitle("Task B: Coupling Critical", y=0.95, fontsize=10)

    plt.tight_layout()
    plt.show()
    
def ROM_nonLinear(dt,nop, period, mu_ann, tau, tau_cor, f_ann, f_ran):
    """
    Simulation of the ROM by adding non-lineary (en).
    
    Parameters
    ----------
    dt : float. Time-step
    nop : int. Number of period
    period : float. Time taken to complete one revolution
    mu_ann : float. Annual couplin coefficient 
    tau : float. Annual cycle period
    tau_cor : float. Wind forcing correlation
    f_ann : float. Amplitude of the random forcing annually
    f_ran : float. Amplitude of the random forcing
    
    Returns: None
    """
    # Constants
    mu_values = [2/3, 0.75]
    en_values = [0, 0.1]
    letters = ['a', 'c', 'b', 'd']  # Define letters as strings

    # Initial conditions
    T_init = 1.125
    h_init = 0   

    # Non-dimensionalize  
    T, h, dt, period, tau, tau_cor = non_dim(T_init, h_init, dt, period,\
                                             tau, tau_cor)
    nt = int(nop * period / dt)

    fig, axs = plt.subplots(2, 2, figsize=(11, 5))
    for i, mu in enumerate(mu_values):
        for j, en in enumerate(en_values):
            # Arrays
            T_values, h_values = Runge_Kutta_4th_order(T, h, nt, dt, mu, \
                                                       mu_ann, en, f_ann, \
                                                           f_ran, tau, tau_cor)
            
            # Time series plot
            axs[i, j].plot(T_values * 7.5, h_values * 15, 'c-', \
                           label='$T_{E}$, $h_{W}$', linewidth=2)
            axs[i, j].plot(T_values[-1] * 7.5, h_values[-1] * 15, \
                           'ro', markersize=8)
            axs[i, j].set_xlabel("$T_E \; [K]$", fontsize=7)
            axs[i, j].set_ylabel("$h_W \; [dm]$", fontsize=7)
            axs[i, j].set_title(f"({letters[i + 2*j]}) Phase plot \
                                (mu={mu:.2f}, en={en})", fontsize=8, \
                                    loc='center', y=-0.40)
            axs[i, j].legend(loc='best')

    plt.suptitle("Task C: Non-linear", y=0.95, fontsize=10)

    plt.tight_layout()
    plt.show()

def ROM_excite(dt, nop, period, mu_0, mu_ann, en, tau, tau_cor, f_ann, f_ran):
    """
    Simulation of the ROM by varying the couping parameter (mu) anually in
    order to self-excite.

    Parameters
    ----------
    dt : float. Time-step
    nop : int. Number of period
    period : float. Time taken to complete one revolution
    mu_0 : float. Initial coupling coefficient
    mu_ann : float. Annual couplin coefficient
    en : float. Vary the degree of nonlineary 
    tau : float. Annual cycle period
    tau_cor : float. Wind forcing correlation
    f_ann : float. Amplitude of the random forcing annually
    f_ran : float. Amplitude of the random forcing
    
    Returns: None
    """
    # Initial conditions
    T_init = 1.125
    h_init = 0     
    
    # Non-dimensionalize
    T, h, dt, period,tau, tau_cor = non_dim(T_init, h_init, dt, period, \
                                            tau, tau_cor) 
    nt = int(nop * period / dt)

    # Arrays
    t_values = np.arange(nt+1)*dt
    T_values, h_values = Runge_Kutta_4th_order(T,h,nt,dt, mu_0, mu_ann, en, \
                                               f_ann, f_ran, tau, tau_cor)
    
    # Time series and phase plot (dimensionalize)
    fig, (axs1, axs2) = plt.subplots(1, 2, figsize=(7,3), \
                                     gridspec_kw={'width_ratios': [2, 1]})
    axs1.plot(t_values * 2, T_values * 7.5, 'm-', label='$T_E$', linewidth=2)
    axs1.plot(t_values * 2, h_values * 15 , 'g-', label='$h_W$', linewidth=2)
    axs1.set_xlabel("$Time \; [months]$", fontsize=7)
    axs1.set_ylabel("$T_E \; [K]$, $h_W \; [dm]$", fontsize=7)
    axs1.set_title(f"(a) Time series (mu={mu_0:.2f})", fontsize=8, \
                   loc='center', y=-0.35)
    axs1.legend(loc='best')
    
    axs2.plot(T_values * 7.5, h_values * 15, 'c-', \
              label='$T_{E}$, $h_{W}$', linewidth=2)
    axs2.plot(T_values[-1] * 7.5, h_values[-1] * 15, 'ro', markersize=8)
    axs2.set_xlabel("$T_E \; [K]$", fontsize=7)
    axs2.set_ylabel("$h_W \; [dm]$", fontsize=7)
    axs2.set_title(f"(b) Phase plot (mu={mu_0:.2f})", fontsize=8, \
                   loc='center', y=-0.35) 
    axs2.legend(loc='best')
    
    plt.suptitle("Task D: Self-excitation", y=0.95, fontsize=10)
    
    plt.tight_layout()
    plt.show()

def ROM_noise(dt, nop, period, mu_ann, en, tau, tau_cor, f_ann, f_ran):  
    """
    Simulation of the ROM by adding random wind forcing (xi_1).
    
    Parameters
    ----------
    dt : float. Time-step
    nop : int. Number of period
    period : float. Time taken to complete one revolution
    mu_0 : float. Initial coupling coefficient
    mu_ann : float. Annual couplin coefficient
    en : float. Vary the degree of nonlineary 
    tau : float. Annual cycle period
    tau_cor : float. Wind forcing correlation
    f_ann : float. Amplitude of the random forcing annually
    f_ran : float. Amplitude of the random forcing
    
    Returns: None
    """
    # Constants
    letters = ['a', 'c', 'b', 'd']
    mu_values = [2/3, 0.75]
           
    # Initial conditions
    T_init = 1.125
    h_init = 0     
    
    # Non-dimensionalize  
    T, h, dt, period, tau, tau_cor = non_dim(T_init, h_init, dt, period, \
                                             tau, tau_cor)
    nt = int(nop * period / dt)
    
    fig, axs = plt.subplots(len(mu_values), 2, figsize=(11, 5), \
                            gridspec_kw={'width_ratios': [2, 1]})  
    for i, mu in enumerate(mu_values):
        
        # Arrays
        t_values = np.arange(nt + 1) * dt
        T_values, h_values = Runge_Kutta_4th_order(T, h, nt, dt, mu, mu_ann, \
                                                   en, f_ann, f_ran, \
                                                       tau, tau_cor)
        
        # Time series plot (dimensionalize)
        axs[i, 0].plot(t_values * 2, T_values * 7.5, 'm-', \
                       label='$T_E$', linewidth=2)
        axs[i, 0].plot(t_values * 2, h_values * 15, 'g-', \
                       label='$h_W$', linewidth=2)
        axs[i, 0].set_xlabel("$Time \; [months]$", fontsize=7)
        axs[i, 0].set_ylabel("$T_E \; [K]$, $h_W \; [dm]$", fontsize=7)
        axs[i, 0].set_title(f"({letters[i]}) Time series (mu = {mu:.2f})", \
                            fontsize=8, loc='center', y=-0.38)
        axs[i, 0].legend(loc='best')
        
        # Phase plot (dimensionalize)
        axs[i, 1].plot(T_values * 7.5, h_values * 15, 'c-', \
                       label='$T_{E}$, $h_{W}$', linewidth=2)
        axs[i, 1].plot(T_values[-1] * 7.5, h_values[-1] * 15, \
                       'ro', markersize=8)
        axs[i, 1].set_xlabel("$T_E \; [K]$", fontsize=7)
        axs[i, 1].set_ylabel("$h_W \; [dm]$", fontsize=7)
        axs[i, 1].set_title(f"({letters[i+2]}) Phase plot (mu = {mu:.2f})", \
                            fontsize=8, loc='center', y=-0.38)
        axs[i, 1].legend(loc='best')
        
    plt.suptitle("Task E: Noisy wind forcing", y=0.97, fontsize=10)

    plt.tight_layout()
    plt.show()

def ROM_nonLinFor(dt, nop, period, mu_0, mu_ann, en, tau, tau_cor, \
                  f_ann, f_ran):  
    """
    Simulation of the ROM by adding non-lineary (en) and stochastic forcing 
    together (xi_1).

    Parameters
    ----------
    dt : float. Time-step
    nop : int. Number of period
    period : float. Time taken to complete one revolution
    mu_0 : float. Initial coupling coefficient
    mu_ann : float. Annual couplin coefficient
    en : float. Vary the degree of nonlineary 
    tau : float. Annual cycle period
    tau_cor : float. Wind forcing correlation
    f_ann : float. Amplitude of the random forcing annually
    f_ran : float. Amplitude of the random forcing
    
    Returns: None
    """
    # Initial conditions
    T_init = 1.125
    h_init = 0     
    
    # Non-dimensionalize
    T, h, dt, period, tau, tau_cor = non_dim(T_init, h_init, dt, period, \
                                             tau, tau_cor) 
    nt = int(nop * period / dt)

    # Arrays
    t_values = np.arange(nt+1)*dt
    T_values, h_values = Runge_Kutta_4th_order(T, h, nt, dt, mu_0, mu_ann, \
                                               en, f_ann, f_ran, tau, tau_cor)
    
    # Time series and phase (Dimensionalize)
    fig, (axs1, axs2) = plt.subplots(1, 2, figsize=(8,3), \
                                     gridspec_kw={'width_ratios': [2, 1]})
    axs1.plot(t_values * 2, T_values * 7.5, 'm-', label='$T_E$', linewidth=2)
    axs1.plot(t_values * 2, h_values * 15 , 'g-', label='$h_W$', linewidth=2)
    axs1.set_xlabel("$Time \; [months]$", fontsize=7)
    axs1.set_ylabel("$T_E \; [K]$, $h_W \; [dm]$", fontsize=7)
    axs1.set_title(f"(a) Time series (mu={mu_0:.2f})", fontsize=8, \
                   loc='center', y=-0.40)
    axs1.legend(loc='best')
    
    axs2.plot(T_values * 7.5, h_values * 15, 'c-', \
              label='$T_{E}$, $h_{W}$', linewidth=2)
    axs2.plot(T_values[-1] * 7.5, h_values[-1] * 15, 'ro', markersize=8)
    axs2.set_xlabel("$T_E \; [K]$", fontsize=7)
    axs2.set_ylabel("$h_W \; [dm]$", fontsize=7)
    axs2.set_title(f"(b) Phase plot (mu={mu_0:.2f})", \
                   fontsize=8, loc='center', y=-0.40)
    axs2.legend(loc='best')
    
    plt.suptitle("Task F: Non Linear with forcing", y=0.95, fontsize=10)
    
    plt.tight_layout()
    plt.show()