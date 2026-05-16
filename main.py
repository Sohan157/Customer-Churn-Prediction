import os

print("Generating dataset...")
os.system("python src/generate_data.py")

print("Training model...")
os.system("python src/train_model.py")

print("Generating visualizations...")
os.system("python src/visualize.py")

print("Running prediction...")
os.system("python src/predict.py")

print("Project completed successfully")
