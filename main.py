
import csv
import numpy as np
import matplotlib.pyplot as plt

# read data from csv

CSV_FILE = "shooter_data.csv"

DISTANCE_COLUMN = "Direct distance from hive (inches)"
TPS_COLUMN = "Required TPS"

distances = []
speeds = []

try:
    with open(CSV_FILE, "r", newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)

        if not reader.fieldnames:
            raise ValueError("The CSV file has no header row.")

        # match column names
        headers = {name.strip().lower(): name for name in reader.fieldnames}

        if DISTANCE_COLUMN.lower() not in headers:
            raise ValueError(f"Missing column: {DISTANCE_COLUMN}")

        if TPS_COLUMN.lower() not in headers:
            raise ValueError(f"Missing column: {TPS_COLUMN}")

        for row_number, row in enumerate(reader, start=2):
            d = row[headers[DISTANCE_COLUMN.lower()]]
            t = row[headers[TPS_COLUMN.lower()]]

            # skip blank rows
            if not d or not t or not d.strip() or not t.strip():
                continue

            distances.append(float(d))
            speeds.append(float(t))

except FileNotFoundError:
    raise FileNotFoundError(
        f"Could not find {CSV_FILE}. "
        "Put the CSV file in the same folder as this script."
    )

D = np.array(distances, dtype=float)
T = np.array(speeds, dtype=float)

if len(D) < 2:
    raise ValueError("At least two training observations are required.")

if not np.all(np.isfinite(D)) or not np.all(np.isfinite(T)):
    raise ValueError("The spreadsheet contains invalid numerical values.")

if D.max() == D.min() or T.max() == T.min():
    raise ValueError("Distance and TPS must each have a nonzero range.")

print(f"Loaded {len(D)} training observations.")

# normalize data (0-1)

D_min, D_max = D.min(), D.max()
T_min, T_max = T.min(), T.max()

X = (D - D_min) / (D_max - D_min)
Y = (T - T_min) / (T_max - T_min)

# initialize parameters

m = 0.0
c = 0.0

alpha = 0.001
iterations = 10000

cost_history = []

# GRADIENT DESCENT!

for i in range(iterations):

    # predictions
    predictions = m * X + c

    # prediction errors
    errors = predictions - Y

    # calculate gradients
    dm = 2 * np.mean(errors * X)
    dc = 2 * np.mean(errors)

    # update both parameters
    m -= alpha * dm
    c -= alpha * dc

    # calculate cost after updating
    cost = np.mean((m * X + c - Y) ** 2)
    cost_history.append(cost)

# convert back into orginial units

a = m * (T_max - T_min) / (D_max - D_min)

b = T_min + c * (T_max - T_min) - a * D_min

# eval model

predicted_TPS = a * D + b

mse = np.mean((predicted_TPS - T) ** 2)
rmse = np.sqrt(mse)

print("\n========== OPTIMIZED MODEL ==========")
print(f"Training observations: {len(D)}")
print(f"Slope (a):             {a:.8f}")
print(f"Intercept (b):         {b:.8f}")
print(f"Final model:           TPS = {a:.8f}D + {b:.8f}")
print(f"MSE:                   {mse:.4f}")
print(f"RMSE:                  {rmse:.4f} TPS")
print(f"Iterations:            {iterations}")

# plot data and regression line

D_line = np.linspace(D.min(), D.max(), 200)
T_line = a * D_line + b

plt.figure(figsize=(9, 5))
plt.scatter(D, T, label="Training observations")
plt.plot(D_line, T_line, label="Gradient descent model")

plt.xlabel("Distance (inches)")
plt.ylabel("Shooter speed (TPS)")
plt.title("VIRGO Shooter: Linear Regression")
plt.legend()
plt.grid(True)
plt.show()

# plot cost

plt.figure(figsize=(9, 5))
plt.plot(range(1, iterations + 1), cost_history)

plt.xlabel("Iteration")
plt.ylabel("Normalized MSE")
plt.title("Gradient Descent Convergence")
plt.grid(True)
plt.show()
