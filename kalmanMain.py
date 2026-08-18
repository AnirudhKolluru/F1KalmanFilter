import fastf1
import matplotlib.pyplot as plt
import numpy as np
import os
import matplotlib.animation as animation

def gaussianNoise(dataInput, stdev):

    dataOutput = dataInput.copy()
    noiseX = np.random.normal(loc = 0, scale = stdev, size = len(dataInput))
    noiseY = np.random.normal(loc = 0, scale = stdev, size = len(dataInput))

    dataOutput['X_noisy'] = dataInput['X'] + noiseX
    dataOutput['Y_noisy'] = dataInput['Y'] + noiseY

    return(dataOutput)

def kalmanFilter(currState, currUncertainty, newMeasurementX, newMeasurementY, dt, stdev):

    var = stdev**2
    predictive = np.array([[1, 0, dt, 0],
                          [0, 1, 0, dt],
                          [0, 0, 1, 0],
                          [0, 0, 0, 1]])

    measured = np.array([[1, 0, 0, 0],
                        [0, 1, 0, 0]])
    
    sensorCovariance = np.array([[var, 0],
                                [0, var]])

    noiseCovariance = np.array([[50, 0, 0, 0],
                               [0, 50, 0, 0],
                               [0, 0, 30, 0],
                               [0, 0, 0, 30]])

     
 
    measurement = np.array([newMeasurementX, newMeasurementY])
    
    predictedState = predictive @ currState
    predictedUncertainty = predictive @ currUncertainty @ predictive.transpose() + noiseCovariance
    measuredUncertainty = measured @ predictedUncertainty @ measured.transpose() + sensorCovariance

    K = predictedUncertainty @ measured.transpose() @ np.linalg.inv(measuredUncertainty)
    innovation = measurement - measured @ predictedState
    updatedUncertainty = predictedUncertainty - K @ measured @ predictedUncertainty
    updatedState = predictedState + K @ innovation 

    return updatedState, updatedUncertainty

def init():
    truthLine.set_data([], [])
    noisyScatter.set_offsets(np.empty((0, 2)))
    filteredLine.set_data([], [])
    return truthLine, noisyScatter, filteredLine

def update(frame):
    truthLine.set_data(truthX_anim[:frame], truthY_anim[:frame])
    noisyScatter.set_offsets(np.column_stack((noisyX_anim[:frame], noisyY_anim[:frame])))
    filteredLine.set_data(filteredX_anim[:frame], filteredY_anim[:frame])
    return truthLine, noisyScatter, filteredLine

os.makedirs('f1_cache', exist_ok=True)
fastf1.Cache.enable_cache('f1_cache')

session = fastf1.get_session(2025, 'Suzuka', 'R')
session.load()
fastestLap = session.laps.pick_fastest()
telemetry = fastestLap.get_telemetry()

standardDev = 30

noisyTelemetry = gaussianNoise(telemetry, stdev=30)

predictive = np.array([[],[],[],[]])
measured = np.array([[],[]])
sensorCovariance = np.array([[],[]])
noiseCovariance = np.array([[],[],[],[]])


initialState = np.array([noisyTelemetry['X_noisy'].iloc[0], noisyTelemetry['Y_noisy'].iloc[0], 0, 0])

initialUncertainty = np.array([[900, 0, 0, 0],
                              [0, 900, 0, 0],
                              [0, 0, 50, 0],
                              [0, 0, 0, 50]])
                            

# Setup
currentState = initialState
currentUncertainty = initialUncertainty
filteredStates = []

# Loop
for i in range(1, len(telemetry)):
    dt = telemetry['Time'].iloc[i].total_seconds() - telemetry['Time'].iloc[i-1].total_seconds()
    newX = noisyTelemetry['X_noisy'].iloc[i]
    newY = noisyTelemetry['Y_noisy'].iloc[i]
    newState, newUncertainty = kalmanFilter(currentState, currentUncertainty, newX, newY, dt, standardDev)
    filteredStates.append(newState)
    currentState = newState
    currentUncertainty = newUncertainty

# After Loop
filteredX = [state[0] for state in filteredStates]
filteredY = [state[1] for state in filteredStates]

groundTruthX = telemetry['X'].iloc[1:]
groundTruthY = telemetry['Y'].iloc[1:]

noisyX = noisyTelemetry['X_noisy'].iloc[1:]
noisyY = noisyTelemetry['Y_noisy'].iloc[1:]

fig, ax = plt.subplots(figsize=(10, 8))
ax.set_xlim(telemetry['X'].min() - 500, telemetry['X'].max() + 500)
ax.set_ylim(telemetry['Y'].min() - 500, telemetry['Y'].max() + 500)
ax.set_xlabel("X position")
ax.set_ylabel("Y position")
ax.set_title(f"Suzuka 2025 - {fastestLap['Driver']} Fastest Lap - Live Kalman Filter")
ax.set_aspect('equal')

truthLine, = ax.plot([], [], color='black', linewidth=2, label='Ground truth')
noisyScatter = ax.scatter([], [], color='red', s=8, alpha=0.4, label='Noisy measurement')
filteredLine, = ax.plot([], [], color='blue', linewidth=2, label='Kalman filtered')

ax.legend(loc='upper right')

truthX_anim = telemetry['X'].iloc[1:].values
truthY_anim = telemetry['Y'].iloc[1:].values
noisyX_anim = noisyTelemetry['X_noisy'].iloc[1:].values
noisyY_anim = noisyTelemetry['Y_noisy'].iloc[1:].values
filteredX_anim = np.array(filteredX)
filteredY_anim = np.array(filteredY)

ani = animation.FuncAnimation(
    fig, update, frames=len(truthX_anim),
    init_func=init, interval=15, blit=True, repeat=False
)

plt.show()