import numpy as np
import matplotlib.pyplot as plt
from ROM_schemes import *

def ROM_ensemble(ensemble,dt, nop, period, mu_0, mu_ann, en, \
                 tau, tau_cor, f_ann, f_ran):
    """
    Simulation of the ROM by varying the initial condition in order to 
    trigger the chaotic behaviour, which exist by nature.

    Parameters
    ----------
    ensemble : TYPE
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
    dT = 0.02
    dh = 0.02
    
    # Initial conditions
    T_init = 1.125
    h_init = 0

    # Non-dimensionalize    
    T, h, dt, period, tau, tau_cor = non_dim(T_init, h_init, dt, period, \
                                             tau, tau_cor)
    nt = int(nop * period / dt)
    t_values = np.arange(nt+1) * dt /2
    
    fig, (axs1, axs2) = plt.subplots(1, 2, figsize=(8, 2))
    # Loops over the ensemble
    for i in range(ensemble):
        T_ensemble = T + np.random.uniform(-dT, dT)
        h_ensemble = h + np.random.uniform(-dh, dh)
        
        # Plume diagrams ((dimensionalize))
        T_values, h_values = Runge_Kutta_4th_order(T_ensemble, h_ensemble, \
                                                   nt, dt, mu_0, mu_ann, en, \
                                                       f_ann, f_ran, \
                                                           tau, tau_cor)
        axs1.plot(t_values * 2, T_values * 7.5, '-m', linewidth=2)
        axs2.plot(t_values * 2, h_values * 15, '-g', linewidth=2)
        
    axs1.set_xlabel("$Time \; [months]$", fontsize=7)
    axs1.set_ylabel("$T_E \; [K]$", fontsize=7)
    axs2.set_xlabel("$Time \; [months]$", fontsize=7)
    axs2.set_ylabel("$h_W \; [dm]$", fontsize=7)
    
    plt.suptitle("Task G: Forecast ensemble", y=0.9, fontsize=10)
    
    plt.tight_layout()  
    plt.show()