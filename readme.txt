README - Final Year Project
Student: NI YUWEI
Student ID: CST2109192
Project Title: Apply Edge Computing and Deep Learning Technologies to Process Industrial IoT Data
Supervisor: Mohammed N. M. Ali

Project Overview:
This project implements a two-stage intrusion detection system for Industrial IoT (IIoT) devices using deep learning models (CNN + LSTM). The first stage classifies whether a sample is an attack, and the second stage further classifies the attack type.

Folder Structure:
- training/
  - zuihouyici.py           : Main training script for both Stage 1 and Stage 2 models
  - saved_models/           : Folder to store trained model weights

- testing/
  - client/
    - client_simulator.py   : Simulates device-side behavior and sends test data
    - *.csv                 : Dataset files for multiple IIoT devices
  - server/
    - server.py             : Flask backend for prediction and logging
    - models/, logs/, templates/
  - run_client.bat          : One-click script to launch the client
  - run_server.bat          : One-click script to launch the server

How to Run (Training):
1. Open a terminal and navigate to the training folder.
2. Run:
   python zuihouyici.py
3. This will load datasets, train the models, and save them in the saved_models directory.

How to Run (Testing Simulation):
1. Double-click run_server.bat to start the server.
2. Double-click run_client.bat to start the client.
3. The client will simulate sending IIoT data to the server for prediction.

