# -*- coding: utf-8 -*-
"""
Created on Fri Jan  9 17:48:02 2026

@author: siddharth
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.signal import butter, filtfilt
import os

num = 8

# -----------------------------
# Load heating and cooling data
# -----------------------------
heatinguptoTc = pd.read_csv("uptoTcheating_time_temp.csv")
coolinguptoTc = pd.read_csv("uptoTccooling_time_temp.csv")

Temp1 = heatinguptoTc['temp'].values
cap1 = heatinguptoTc['cap'].values
Temp2 = coolinguptoTc['temp'].values
cap2 = coolinguptoTc['cap'].values

# -----------------------------
# Polynomial fits
# -----------------------------
coeffs1 = np.polyfit(Temp1, cap1, 1)
coeffs2 = np.polyfit(Temp2, cap2, 6)

cap_fit_funcepsfero = np.poly1d(coeffs1)
cap_fit_funcepspara = np.poly1d(coeffs2)

Temp_fit1 = np.linspace(min(Temp1), max(Temp1), 500)
cap_fit_values1 = cap_fit_funcepsfero(Temp_fit1)

Temp_fit2 = np.linspace(min(Temp2), max(Temp2), 500)
cap_fit_values2 = cap_fit_funcepspara(Temp_fit2)

# -----------------------------
# Plot raw data and fits
# -----------------------------
plt.figure(figsize=(8,5))
plt.scatter(Temp1, cap1, color='blue', label='Heating data')
plt.scatter(Temp2, cap2, color='green', label='Cooling data')
plt.plot(Temp_fit1, cap_fit_values1, color='red', label='Linear fit (heating)')
plt.plot(Temp_fit2, cap_fit_values2, color='orange', label='6th degree fit (cooling)')
plt.xlabel('Temperature')
plt.ylabel('Capacitance')
plt.legend()
plt.grid(True)

# -----------------------------
# Load full dynamic dataset
# -----------------------------
fulldata = pd.read_csv(f"{num}kpermin.csv")

Temp = fulldata['Temp'].values
cap_eff = fulldata['C'].values

# -----------------------------
# Bruggeman effective medium
# -----------------------------
L = 1/3

cap1 = cap_fit_funcepsfero(Temp)
cap2 = cap_fit_funcepspara(Temp)

A = (cap1 - cap_eff) / (cap_eff + L * (cap1 - cap_eff))
B = (cap2 - cap_eff) / (cap_eff + L * (cap2 - cap_eff))

den = (A - B)

safe_den = np.where(np.abs(den) < 1e-12, np.sign(den) * 1e-12, den)

f_raw = -B / safe_den

invalid = (np.isnan(A) | np.isnan(B) | np.isnan(cap_eff) |
           np.isinf(A) | np.isinf(B) | np.isinf(cap_eff))

f = np.where(invalid, np.nan, f_raw)
f = np.clip(f, 0.0, 1.0)

phase_df = pd.DataFrame({
    "Temp": Temp,
    "f_ferro": f,
    "f_para": 1 - f
})

phase_df.to_csv(f"phase_fraction_bruggeman{num}.csv", index=False)

# -----------------------------
# Plot phase fraction
# -----------------------------
plt.figure(figsize=(8,5))
plt.plot(Temp, f, label='Ferro fraction')
plt.xlabel('Temperature')
plt.ylabel('Phase fraction')
plt.title('Bruggeman phase fraction')
plt.grid(True)
plt.legend()

# -----------------------------
# Compare measured and fits
# -----------------------------
Temp_plot = np.linspace(np.nanmin(Temp), np.nanmax(Temp), 600)

plt.figure(figsize=(8,5))
plt.scatter(Temp, cap_eff, s=12, label='Measured')
plt.plot(Temp_plot, cap_fit_funcepsfero(Temp_plot), label='Ferro fit')
plt.plot(Temp_plot, cap_fit_funcepspara(Temp_plot), label='Para fit')
plt.xlabel('Temperature')
plt.ylabel('Capacitance')
plt.title('Measured vs phase fits')
plt.grid(True)
plt.legend()

# -----------------------------
# Load phase fraction and select range
# -----------------------------
df = pd.read_csv(f'phase_fraction_bruggeman{num}.csv')

df = df[(df['Temp'] >= 380) & (df['Temp'] <= 425)]

# -----------------------------
# Butterworth smoothing
# -----------------------------
def lowpass_filter(data, cutoff_freq, sample_rate, order=4):
    
    nyquist = 0.5 * sample_rate
    normal_cutoff = cutoff_freq / nyquist
    
    b, a = butter(order, normal_cutoff, btype='low', analog=False)
    
    y = filtfilt(b, a, data)
    
    return y

cutoff_frequency = 0.06
sample_rate = 45

df['Value'] = lowpass_filter(df['f_ferro'].values, cutoff_frequency, sample_rate)

# -----------------------------
# Save filtered data
# -----------------------------
df[['Temp','Value']].to_csv(f'smoothed{num}.csv', index=False)

os.remove(f"phase_fraction_bruggeman{num}.csv")

# -----------------------------
# Plot filtered data
# -----------------------------
plt.figure(figsize=(8,5))
plt.plot(df['Temp'], df['Value'], linewidth=2, label='Smoothed phase fraction')
plt.xlabel('Temperature')
plt.ylabel('Value')
plt.title('Phase fraction (380–425 K)')
plt.grid(True)
plt.legend()

plt.show()