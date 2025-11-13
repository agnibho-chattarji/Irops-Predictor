# run_training.py
import warnings
from irops_predictor.model import train

if __name__ == "__main__":
    warnings.filterwarnings('ignore', category=UserWarning) # Suppress XGBoost warnings
    
    print("====================================")
    print("=== RUNNING IROPS PREDICTOR TRAINING ===")
    print("====================================")
    
    train.train_model()
    
    print("\n====================================")
    print("=== TRAINING COMPLETE ===")
    print("====================================")