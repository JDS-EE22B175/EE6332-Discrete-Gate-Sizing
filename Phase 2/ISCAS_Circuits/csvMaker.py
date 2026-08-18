import os
import csv

# Specify the folder path
folder_path = "C:/Users/nitro/OneDrive/Desktop/IIT Madras/Study Resources/Semester 6/EE 6332 - Modelling and Optimization in VLSI/Project/ISCAS_Circuits"
output_csv = "file_list.csv"

# Get list of file names in the folder
file_names = os.listdir(folder_path)

# Write file names to a CSV
with open(output_csv, mode="w", newline="") as file:
    writer = csv.writer(file)
    writer.writerow(["File Name"])  # Header
    for name in file_names:
        writer.writerow([name])

print(f"CSV file '{output_csv}' created successfully!")