from flask import Flask, request, jsonify, render_template, send_from_directory
import os
import time
from app_UAD import process_app

app = Flask(__name__)

@app.route("/")
def index():
    return render_template("index.html")

@app.route("//upload", methods=["POST"])
def upload_file():
    if "file" not in request.files:
        return "No file part in the request."
    file = request.files["file"]

    if file.filename == "":
        print("No file uploaded, exiting")
        return "No selected file."

    if file:
        os.makedirs(".", exist_ok=True)

        file.save(os.path.join(".", file.filename))
        file_path = os.path.join(".", file.filename)

        # Process file using AD backend
        ad_response = process_app(file_path)
        
         # Convert absolute paths to relative paths for Flask routes
        if ad_response:
            # Convert interactive_anomaly_and_contribution_plots paths
            if 'interactive_anomaly_and_contribution_plots' in ad_response and ad_response['interactive_anomaly_and_contribution_plots']:
                converted_plots = []
                for plot_path in ad_response['interactive_anomaly_and_contribution_plots']:
                    # Extract filename from absolute path
                    filename = os.path.basename(plot_path)
                    # Create Flask route path
                    converted_plots.append(f'/ad/static/{filename}')
                ad_response['interactive_anomaly_and_contribution_plots'] = converted_plots
            
            # Convert anomaly_dist_plot path
            if 'anomaly_dist_plot' in ad_response and ad_response['anomaly_dist_plot']:
                filename = os.path.basename(ad_response['anomaly_dist_plot'])
                ad_response['anomaly_dist_plot'] = f'/ad/static/{filename}'


        time.sleep(30)
    return jsonify(ad_response)

# Serve files from model_training_and_validation folder structure
@app.route('/model_training_and_validation/<path:filepath>')
def serve_model_training_files(filepath):
    """Serve files from model_training_and_validation folder"""
    model_training_dir = os.path.join(os.getcwd(), 'model_training_and_validation')
    if os.path.exists(model_training_dir):
        # Split filepath into directory and filename
        filepath_parts = filepath.split('/')
        if len(filepath_parts) > 1:
            subdir = '/'.join(filepath_parts[:-1])
            filename = filepath_parts[-1]
            target_dir = os.path.join(model_training_dir, subdir)
            if os.path.exists(target_dir) and os.path.exists(os.path.join(target_dir, filename)):
                return send_from_directory(target_dir, filename)
        else:
            # File is directly in model_training_and_validation
            if os.path.exists(os.path.join(model_training_dir, filepath)):
                return send_from_directory(model_training_dir, filepath)
    return "File not found", 404

# Serve HTML plot files and static assets
# Handle paths like /static/... or just /filename for HTML plots
@app.route('/static/<path:filename>')
def serve_static_file(filename):
    """Serve files from static directory"""
    static_dir = os.path.join(os.getcwd(), 'static')
    if os.path.exists(static_dir):
        return send_from_directory(static_dir, filename)
    return "File not found", 404

# Serve plot files (HTML, images) from root or static directories
# Only match files that look like plot files to avoid conflicts
@app.route('/<path:filename>')
def serve_plot_file(filename):
    """Serve HTML plot files and images from root directory or static"""
    # Skip app files and known routes
    if filename.startswith('app') or filename in ['index.html', 'requirements.txt', 'Dockerfile']:
        return "File not found", 404
    
    # Only serve files with plot-like extensions
    plot_extensions = ['.html', '.png', '.jpg', '.jpeg', '.svg', '.gif', '.pdf']
    if not any(filename.lower().endswith(ext) for ext in plot_extensions):
        return "File not found", 404
    
    # Try static directory first
    static_dir = os.path.join(os.getcwd(), 'static')
    if os.path.exists(static_dir):
        file_path = os.path.join(static_dir, filename)
        if os.path.exists(file_path) and os.path.isfile(file_path):
            return send_from_directory(static_dir, filename)
    
    # Try root directory for HTML plots
    file_path = os.path.join(os.getcwd(), filename)
    if os.path.exists(file_path) and os.path.isfile(file_path):
        return send_from_directory(os.getcwd(), filename)
    
    return "File not found", 404

if __name__ == "__main__":
    app.run(host='0.0.0.0', port=5001, debug=True)


