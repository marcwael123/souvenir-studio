import os
import uuid
import sys
import numpy as np
import trimesh
from flask import Flask, render_template, request, send_file, jsonify
from werkzeug.utils import secure_filename
from PIL import Image

sys.path.append(os.path.join(os.path.dirname(__file__), 'TripoSR'))
import torch
from tsr.system import TSR
from tsr.utils import remove_background, resize_foreground

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16 MB max

os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

print("Loading TripoSR Generative 3D model...")
device = "cuda:0" if torch.cuda.is_available() else "cpu"
print(f"Using compute device: {device}")

model = TSR.from_pretrained(
    "stabilityai/TripoSR",
    config_name="config.yaml",
    weight_name="model.ckpt",
)
model.renderer.set_chunk_size(131072)
model.to(device)
print(f"Model loaded successfully on {device}.")

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/convert', methods=['POST'])
def convert_image():
    if 'image' not in request.files:
        return jsonify({'error': 'No image uploaded'}), 400
        
    file = request.files['image']
    if file.filename == '':
        return jsonify({'error': 'No selected file'}), 400
        
    try:
        filename = secure_filename(file.filename)
        file_id = str(uuid.uuid4())
        input_path = os.path.join(app.config['UPLOAD_FOLDER'], f"{file_id}_{filename}")
        stl_filename = f"{file_id}_output.stl"
        output_stl_path = os.path.join(app.config['UPLOAD_FOLDER'], stl_filename)
        
        file.save(input_path)
        
        print("Processing image...")
        image = Image.open(input_path).convert("RGBA")
        
        image = remove_background(image, rembg_session=None)
        image = resize_foreground(image, 0.85)

        image_np = np.array(image).astype(np.float32) / 255.0
        if image_np.shape[2] == 4:
            image_np = image_np[:, :, :3] * image_np[:, :, 3:4] + (1 - image_np[:, :, 3:4]) * 0.5
        image = Image.fromarray((image_np * 255.0).astype(np.uint8)).convert("RGB")

        print("Running TripoSR Generative 3D Model...")
        with torch.no_grad():
            scene_codes = model([image], device=device)
            trimesh_mesh = model.extract_mesh(scene_codes, has_vertex_color=False, resolution=512)[0]

        print("Polishing Mesh and Exporting STL...")
        try:
            import trimesh.smoothing
            trimesh.smoothing.filter_laplacian(trimesh_mesh, iterations=3)
        except Exception as e:
            print(f"Smoothing skipped: {e}")

        trimesh_mesh.export(output_stl_path)
        
        file_size_bytes = os.path.getsize(output_stl_path)
        file_size_mb = round(file_size_bytes / (1024 * 1024), 2)
        
        return jsonify({
            'success': True,
            'download_url': f'/download/{stl_filename}',
            'file_size': f"{file_size_mb} MB"
        })
        
    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({'error': f"Conversion failed: {str(e)}"}), 500

@app.route('/download/<filename>')
def download_file(filename):
    path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
    return send_file(path, as_attachment=True)

if __name__ == '__main__':
    app.run(debug=True, port=5000)
