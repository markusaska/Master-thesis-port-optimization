# Repository for TIØ4900 - Financial Engineering, Master's Thesis, Norwegian University of Science and Technology

## Overview

This project explores how ports can plan investments in infrastructure for low- and zero-carbon marine fuels while meeting growing demand at the lowest possible cost. The model combines long-term investment decisions with short-term operational planning, accounting for capacity constraints, economies of scale, and cooperation between ports.

Implemented in Python using Gurobi, the project includes data preprocessing, mixed-integer linear optimization, scenario analysis, and automated reporting and visualization of results.

## Repository structure

⚙️ **src** – Python model code
- `model.py` – Optimization model
- `data_loader.py` – Data import and preprocessing
- `test.py` – Driver script (loads data, runs the model, and orchestrates execution)
- `results.py` – Writes optimization results to Excel output files
- `plots.py` – Utilities for producing figures from results

🛠️ **dataGeneration**
- **elPrices** – Script and CSV files for electricity price data
- **demandSheets** – Script and an example Excel file for fuel demand data (rationale in script header)

💿 **testData** – Excel files containing selected test instances used in the thesis

📑 **output** – Excel outputs from selected model runs

---

📝 **Notes**
- The repository contains **code, test instances, and sample outputs**.
- The full mathematical model and methodology are documented in the thesis.
