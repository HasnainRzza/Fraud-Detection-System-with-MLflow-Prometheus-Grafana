import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

def send_drift_alert(dataset_drifted, drift_report):
    """
    Logs an alert based on drift detection.
    """
    if dataset_drifted:
        drifted_features = [k for k, v in drift_report.items() if v['drifted']]
        logging.warning("🚨 DATA DRIFT DETECTED 🚨")
        logging.warning(f"Drift detected in {len(drifted_features)} features.")
        logging.warning(f"Drifted features preview: {drifted_features[:10]}...") 
        return True
    else:
        logging.info("✅ No substantial data drift detected.")
        return False
