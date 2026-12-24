import os
import zipfile
import shutil
import yaml
from ultralytics import YOLO

# Workspace directories, relative to this script.
WORKSPACE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASETS_DIR = os.path.join(WORKSPACE_DIR, "datasets")
WS_DIR = os.path.join(WORKSPACE_DIR, "ws")


def _dataset_zip(env_name, filename):
    """Environment path wins. Otherwise look under datasets/incoming."""
    override = (os.environ.get(env_name) or "").strip()
    if override:
        return override
    return os.path.join(DATASETS_DIR, "incoming", filename)


# Zip file sources. Set AIE_LHS_ZIP, AIE_RHS_ZIP, or AIE_TOP_ZIP to point elsewhere.
ZIP_SOURCES = {
    'lhs': _dataset_zip("AIE_LHS_ZIP", "mainline_lhs-1.v1i.yolov8.zip"),
    'rhs': _dataset_zip("AIE_RHS_ZIP", "mainline_rhs_2.v2i.yolov8.zip"),
    'top': _dataset_zip("AIE_TOP_ZIP", "mainline_top_1.v1i.yolov8.zip"),
}

def extract_datasets():
    """Unzip datasets and fix data.yaml paths for YOLOv8 compatibility"""
    os.makedirs(DATASETS_DIR, exist_ok=True)
    
    for view, zip_path in ZIP_SOURCES.items():
        dest_dir = os.path.join(DATASETS_DIR, view)
        print(f"\n--- Processing dataset for {view.upper()} ---")
        
        # Check if zip exists
        if not os.path.exists(zip_path):
            print(f"Error: ZIP file not found at {zip_path}")
            continue
            
        # Clean existing directory if it exists
        if os.path.exists(dest_dir):
            print(f"Cleaning existing directory: {dest_dir}")
            shutil.rmtree(dest_dir)
            
        # Extract Zip
        print(f"Extracting {zip_path} to {dest_dir}...")
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            zip_ref.extractall(dest_dir)
            
        # Rewrite data.yaml to use clear, standard paths
        yaml_path = os.path.join(dest_dir, 'data.yaml')
        if os.path.exists(yaml_path):
            print(f"Updating data.yaml at {yaml_path}...")
            
            # Load existing YAML
            with open(yaml_path, 'r') as f:
                try:
                    data_config = yaml.safe_load(f)
                except Exception as e:
                    print(f"Error loading yaml: {e}")
                    data_config = {}
            
            # Standardize keys
            data_config['path'] = dest_dir
            data_config['train'] = 'train/images'
            data_config['val'] = 'valid/images'
            data_config['test'] = 'test/images'
            
            # Save corrected config
            with open(yaml_path, 'w') as f:
                yaml.safe_dump(data_config, f, default_flow_style=False)
                
            print(f"Successfully configured data.yaml:\n{yaml.dump(data_config)}")
        else:
            print(f"Warning: data.yaml not found at {yaml_path}!")

def train_models(epochs=30):
    """Train YOLOv8 models for each camera view"""
    os.makedirs(WS_DIR, exist_ok=True)
    
    for view in ZIP_SOURCES.keys():
        print(f"\n==================================================")
        print(f"🏁 Starting YOLOv8 Nano training for {view.upper()} view")
        print(f"==================================================")
        
        yaml_path = os.path.join(DATASETS_DIR, view, 'data.yaml')
        if not os.path.exists(yaml_path):
            print(f"Skipping {view} because data.yaml is missing.")
            continue
            
        # Initialize YOLOv8 Nano model
        print("Initializing YOLOv8n pretrained weights...")
        model = YOLO('yolov8n.pt')
        
        # Train model
        project_name = os.path.join(WORKSPACE_DIR, "runs/detect")
        run_name = f"train_{view}"
        
        # Clean run directory if it exists to avoid train_lhs2, train_lhs3, etc.
        run_dir = os.path.join(project_name, run_name)
        if os.path.exists(run_dir):
            print(f"Cleaning previous training run directory: {run_dir}")
            shutil.rmtree(run_dir)
            
        print(f"Training: {epochs} epochs | batch=8 | imgsz=640 | device=auto")
        try:
            import torch
            device = "0" if torch.cuda.is_available() else "cpu"
        except Exception:
            device = "cpu"
        results = model.train(
            data=yaml_path,
            epochs=epochs,
            imgsz=640,
            batch=8,
            device=device,
            project=project_name,
            name=run_name,
            workers=2,
            verbose=True
        )
        
        # Copy best weights to ws/ directory
        best_weights_source = os.path.join(run_dir, "weights", "best.pt")
        dest_weights = os.path.join(WS_DIR, f"{view}_best.pt")
        
        if os.path.exists(best_weights_source):
            print(f"Success! Copying best weights to {dest_weights}...")
            shutil.copy2(best_weights_source, dest_weights)
        else:
            print(f"Error: Trained weights not found at {best_weights_source}!")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Train custom YOLOv8 models for LHS, RHS, TOP views")
    parser.add_argument("--epochs", type=int, default=30, help="Number of training epochs")
    parser.add_argument("--extract-only", action="store_true", help="Only extract datasets without training")
    args = parser.parse_args()
    
    extract_datasets()
    if not args.extract_only:
        train_models(epochs=args.epochs)
