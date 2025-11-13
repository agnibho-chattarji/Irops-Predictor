# irops_predictor/config.py
import yaml

def load_config(config_path='config/predictor_config.yaml'):
    """Loads the main predictor config."""
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)

def load_risk_weights(weights_path='config/risk_weights.yaml'):
    """Loads the risk weighting config."""
    with open(weights_path, 'r') as f:
        return yaml.safe_load(f)