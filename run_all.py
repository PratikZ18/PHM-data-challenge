import os
import subprocess

def run_script(script_name, base_dir):
    """
    Run a Python script and display its output.
    
    Args:
    - script_name (str): Name of the script to run.
    - base_dir (str): Directory where the script is located.
    
    Returns:
    - None
    """
    script_path = os.path.join(base_dir, script_name)
    print(f"\nRunning {script_path}...")
    if not os.path.exists(script_path):
        raise FileNotFoundError(f"Script {script_path} not found.")
    
    result = subprocess.run(
        ["python", script_path],
        capture_output=True,
        text=True
    )
    print(result.stdout)
    if result.returncode != 0:
        print(f"Error while running {script_name}:\n{result.stderr}")
        raise Exception(f"Script {script_name} failed.")

if __name__ == "__main__":
    # Define the order of scripts to run
    scripts_to_run = [
        "data_preprocessing.py",         # Preprocess data
        "classification_model.py",       # Train and save classification model
        "regression_model.py",           # Train and save regression model
        "ensemble_model.py",             # Generate ensemble predictions
        "classification_analysis.py",    # Analyze classification predictions
        "regression_analysis.py",        # Analyze regression predictions
        "ensemble_analysis.py"           # Analyze ensemble predictions
    ]

    # Base directory where the scripts are located
    base_dir = os.getcwd()  # Use the current working directory

    # Run all scripts in order
    for script in scripts_to_run:
        try:
            run_script(script, base_dir)
        except Exception as e:
            print(f"Execution stopped due to an error in {script}: {e}")
            break
