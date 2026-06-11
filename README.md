# Overview

This repository contains all of the code and datasets to recreate the analyses from the paper "Viability Space Decomposition: A geometric partition of survival outcomes in single- and multi-agent systems." 

https://arxiv.org/abs/2605.16753

# Organization

Within the analyses folder, there is a separate folder for each system: the single cell physiology model, the behaving cell model, and the two cell model. For each system, there is a Python script which samples a high resolution uniform distribution of initial condiitons and records their eventual survival outcomes. Since this process is computationally intensive, we have also provided files for the already-generated data from these steps.

The actual viability space decomposition for each example model largely takes place in the Mathematica notebooks, although there are certain steps which involve exporting data into a Jupyter notebook or Python script to more efficiently approximate a global manifold. When possible, the mesh file for these manifolds is already provided so the user does not need to rerun this portion of the code. The one exception to this is the ordering manifold for the three dimensional behaving cell system, which was too large to save and upload, but the code which generated this visual is included. Note that the file paths need to be appropriately changed.  
