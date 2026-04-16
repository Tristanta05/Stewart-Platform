# 2D Planar Stewart Platform -- ME 360 Final Project

Numerical analysis of the planar Stewart platform kinematics.
Based on Sauer, *Numerical Analysis*, 3rd Edition, Chapter 1 / Reality Check 1.

## Authors
Andrey Young, Yi-wen Lasure, Joon Kim, Tristan Ta, Andrew Lee
University of Hawai'i at Manoa -- ME 360, Spring 2026

## What this code does
- Solves the **inverse kinematics**: given pose (x, y, theta) -> strut lengths (p1, p2, p3)
- Solves the **forward kinematics**: given strut lengths -> all feasible platform poses
- Runs **4 parameter sweeps**: strut length p2, geometry (L1/L2/L3), anchor positions (x1/x2/y2), and platform angle gamma
- Generates 6 publication-ready figures saved to `outputs/`

## Requirements
- Python 3.8+
- numpy
- scipy
- matplotlib

Install with:
pip install numpy scipy matplotlib

## Usage
Run the full analysis (all 6 figures):
python stewart_platform.py

Figures are saved to the `outputs/` folder automatically.

## File structure
stewart-platform/
├── stewart_platform.py   # Main code (solver + all figures)
├── outputs/              # Generated figures (created automatically)
└── README.md

## References
[1] Sauer, T.D., Numerical Analysis, 3rd ed., Pearson, 2018.
[2] Merlet, J.-P., Parallel Robots, 2nd ed., Springer, 2006.
[3] Stewart, D., "A platform with six degrees of freedom," Proc. Inst. Mech. Eng., 1965.
