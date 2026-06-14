import numpy as np
import matplotlib.pyplot as plt

def Runge_Kutta_4th_order(T_init,h_init,nt,dt,mu_0,mu_ann,en,f_ann,f_ran,tau,tau_cor):
    T = np.zeros(nt+1)  
    h = np.zeros(nt+1)
    T[0] = T_init
    h[0] = h_init
    for i in range(nt):
        t = i * dt
        k1,l1 = F(T[i], h[i], t, dt, mu_0, mu_ann, en, f_ann, f_ran, tau, tau_cor)
        k2,l2 = F(T[i]+(k1*dt)/2, h[i]+(l1*dt)/2, t+0.5*dt, dt, mu_0,mu_ann, en, f_ann,f_ran,tau,tau_cor)
        k3,l3 = F(T[i]+(k2*dt)/2, h[i]+(l2*dt)/2, t+0.5*dt, dt, mu_0,mu_ann, en, f_ann,f_ran,tau,tau_cor)
        k4,l4 = F(T[i]+k3*dt, h[i]+l3*dt, t+dt, dt, mu_0,mu_ann, en, f_ann,f_ran,tau,tau_cor)
       
        T[i+1] = T[i] + dt * (k1 + 2 * k2 + 2 * k3 + k4) / 6
        h[i+1] = h[i] + dt * (l1 + 2 * l2 + 2 * l3 + l4) / 6
    return T, h

def non_dim(T, h, dt, period, tau, tau_cor):
    T = T / 7.5 # # Kelvin to non-dim
    h = h / 150 # metres to non-dim
    dt = dt / 2  # months to non-dim
    period = period / 2
    tau = tau / 2 # months to non-dim
    tau_cor = tau_cor / 2  # months to non-dim
    return T, h, dt, period, tau, tau_cor

def F(T,h,t,dt,mu_0,mu_ann,en,f_ann,f_ran,tau,tau_cor):
    b_0 = 2.5; gamma = 0.75; c = 1;  r = 0.25; alpha = 0.125; xi_2 = 0
    xi_1 = wind_force(t,dt,tau,tau_cor,f_ann,f_ran)
    mu = coupling_coeff(t,tau,mu_0,mu_ann)
    b = b_0 * mu
    R = gamma * b - c
    
    dTdt = (R * T) + (gamma * h) - (en * (h + b * T)**3) + (gamma * xi_1) + xi_2
    dhdt = -(r * h) - (alpha * b * T) - (alpha * xi_1)    
    return dTdt, dhdt

def coupling_coeff(t, tau,mu_0, mu_ann):
    mu = mu_0 * (1 + mu_ann * np.cos((2 * np.pi * t / tau) - (5 * np.pi / 6)))
    return mu

def wind_force(t,dt,tau, tau_cor,f_ann, f_ran):
    W = np.random.uniform(-1, 1)
    xi_1 = f_ann * np.cos(2 * np.pi * t / tau) + f_ran * W * tau_cor / dt
    return xi_1
