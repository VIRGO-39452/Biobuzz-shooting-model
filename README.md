
# VIRGO Shooter — Linear Regression

A Python-based linear regression model that predicts the required shooter speed (TPS) based on the robot's direct distance from the target hive.

The model uses gradient descent to optimize a linear equation using experimentally collected shooter data.

## Project Structure

```text
VIRGO-Shooter-Regression/
├── shooter_regression.py
├── shooter_data.csv
└── README.md
```

## Requirements

- Python 3
- NumPy
- Matplotlib

Install dependencies:

```bash
pip install numpy matplotlib
```

## Dataset

The model reads training observations from `shooter_data.csv`.

The CSV file must contain these exact column headers:

| Column | Description |
|---|---|
| Direct distance from hive (inches) | Direct distance from the robot to the hive, measured in inches |
| Required TPS | Experimentally determined shooter speed in ticks per second |

Example dataset:

```csv
Direct distance from hive (inches),Required TPS
24,850
36,970
48,1100
60,1225
72,1350
```

*Example values only. Replace these with actual experimental observations.*

## Methodology

### 1. Data Loading

The program reads the CSV file and extracts distance and required TPS values.

It also:
- Checks that the required columns exist.
- Skips blank rows.
- Validates numerical observations.
- Requires at least two training observations.

### 2. Data Normalization

Both distance and TPS are normalized between 0 and 1 using min-max normalization.

This helps prevent differences in numerical scale from negatively affecting gradient descent optimization.

### 3. Model Initialization

The initial regression parameters are:

- Slope: `m = 0`
- Intercept: `c = 0`
- Learning rate: `0.001`
- Iterations: `10,000`

The normalized prediction model is:

```text
Y_predicted = m * X + c
```

### 4. Gradient Descent

The program repeatedly:

1. Calculates predicted TPS values.
2. Calculates prediction errors.
3. Computes the gradients for the slope and intercept.
4. Updates both parameters.
5. Calculates the new mean squared error.

The objective is to minimize the mean squared error between predicted and actual normalized TPS values.

### 5. Model Conversion

After optimization, the normalized parameters are converted back into the original distance and TPS scales.

The final model takes the form:

```text
TPS = a * D + b
```

Where:

- `TPS` = Predicted shooter speed in ticks per second.
- `D` = Direct distance from the hive in inches.
- `a` = Optimized slope.
- `b` = Optimized intercept.

### 6. Model Evaluation

Two evaluation metrics are calculated:

**Mean Squared Error (MSE)**

Measures the average squared difference between actual and predicted TPS.

**Root Mean Squared Error (RMSE)**

Expresses prediction error in the original TPS unit.

A lower RMSE indicates a closer fit to the training observations.

## Visualizations

The program generates two graphs.

### Regression Model

Displays:
- Original experimental observations.
- Optimized regression line.
- Relationship between distance and required shooter speed.

### Gradient Descent Convergence

Displays:
- Training iterations.
- Normalized mean squared error.
- Progress of gradient descent optimization.

## Running the Program

Ensure both `shooter_regression.py` and `shooter_data.csv` are in the same directory.

Run:

```bash
python shooter_regression.py
```

The terminal outputs:

- Number of training observations.
- Optimized slope.
- Optimized intercept.
- Final regression equation.
- MSE.
- RMSE.
- Number of iterations.

Two visualization windows will also open.

**Important considerations:**
- Predictions should be tested on the actual robot.
- Avoid extrapolating beyond the measured training-distance range.
- Additional experimental observations can improve model reliability.
- The regression model is an approximation, not a guarantee of successful shots.

## Technologies Used

- Python
- NumPy
- Matplotlib
- Linear Regression
- Gradient Descent
- Min-Max Normalization

## Project Objective

Develop a data-driven shooter calibration system that allows VIRGO to dynamically estimate the required shooter speed based on its distance from the target hive.
