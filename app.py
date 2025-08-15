# Import necessary Flask modules
from flask import Flask, render_template, request, redirect, url_for, send_from_directory, Response

# Import secure_filename for safe file uploads
from werkzeug.utils import secure_filename

# Import YOLOv8 model from Ultralytics
from ultralytics import YOLO

# Import standard libraries
import os, cv2, json

# Initialize the Flask application
app = Flask(__name__)

# Load the trained YOLOv8 model
model = YOLO(r"best (2).pt")

# Define folder paths for uploads and detections
UPLOAD_FOLDER = 'static/uploads'
DETECTION_FOLDER = 'static/detections'

# Create the folders if they don't exist
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(DETECTION_FOLDER, exist_ok=True)

# Set the upload folder in Flask config
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

# Define class IDs as per your model's data.yaml
PHONE_CLASS_ID = 1
HEAD_CLASS_ID = 0

# Route for the home/landing page
@app.route('/')
def index():
    # Render the landing page HTML
    return render_template('landin.html')

# Route to upload and process an image
@app.route('/upload', methods=['GET', 'POST'])
def upload_image():
    # If the request is a POST (form submitted)
    if request.method == 'POST':
        # Get the uploaded image file
        file = request.files.get('image')
        # Check if the file is valid
        if file and file.filename:
            # Sanitize the filename
            filename = secure_filename(file.filename)
            # Full path where the image will be saved
            filepath = os.path.join(UPLOAD_FOLDER, filename)
            # Save the uploaded file to the upload folder
            file.save(filepath)

            # Run the YOLO model on the image with 0.55 confidence
            results = model.predict(source=filepath, conf=0.55)
            # Get the first result (since we passed one image)
            result = results[0]

            # Draw bounding boxes on the image
            annotated = result.plot()
            # Create a name for the output image
            result_img_name = 'result_' + filename
            # Full path to save the annotated image
            result_img_path = os.path.join(UPLOAD_FOLDER, result_img_name)
            # Save the annotated image
            cv2.imwrite(result_img_path, annotated)

            # List to store detection results in JSON
            json_data = []
            # Create a path for the .txt file to store detections
            txt_path = os.path.join(DETECTION_FOLDER, filename.rsplit('.', 1)[0] + '.txt')
            # Open and write to the .txt file
            with open(txt_path, 'w') as f:
                # Loop through each detected box
                for box in result.boxes:
                    # Get the class ID
                    cls = int(box.cls[0])
                    # Get the confidence score
                    conf = float(box.conf[0])
                    # Get bounding box coordinates
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    # Get class name using model's label map
                    label = result.names[cls]
                    # Append detection info to JSON data
                    json_data.append({
                        'label': label,
                        'confidence': round(conf, 2),
                        'bbox': [x1, y1, x2, y2]
                    })
                    # Write detection info to the .txt file
                    f.write(f"{label} {conf:.2f} {x1} {y1} {x2} {y2}\n")

            # Create path to store JSON results
            json_path = os.path.join(DETECTION_FOLDER, filename.rsplit('.', 1)[0] + '.json')
            # Write the JSON data to a file
            with open(json_path, 'w') as jf:
                json.dump(json_data, jf, indent=2)

            # Render the result page with links to output files
            return render_template('result.html',
                                   result_image='uploads/' + result_img_name,
                                   txt_file=os.path.basename(txt_path),
                                   json_file=os.path.basename(json_path))
    # If GET request, show the upload page
    return render_template('upload.html')

# Route to download .txt or .json detection files
@app.route('/download/<filename>')
def download_file(filename):
    # Send the requested file for download
    return send_from_directory(DETECTION_FOLDER, filename, as_attachment=True)

# Flag to pause webcam stream
paused = False

# Route to toggle the webcam pause state
@app.route('/toggle_pause')
def toggle_pause():
    # Use global paused flag
    global paused
    # Flip the paused state
    paused = not paused
    # Return no content
    return ('', 204)

# Function to generate webcam frames for streaming
def generate_frames():
    # Open the default webcam (device 0)
    cap = cv2.VideoCapture(0)
    # Use the global paused flag
    global paused
    # Start capturing frames
    while True:
        # Read a frame from webcam
        success, frame = cap.read()
        # If failed to grab frame, break loop
        if not success:
            break

        # If not paused, run detection
        if not paused:
            # Run inference on the frame
            results = model.predict(source=frame, conf=0.55)[0]

            # Loop through each detected box
            for box in results.boxes:
                # Get the class ID
                cls_id = int(box.cls)
                # Get the confidence score
                conf = float(box.conf)
                # Get bounding box coordinates
                x1, y1, x2, y2 = map(int, box.xyxy[0])

                # Set label and color based on class
                if cls_id == PHONE_CLASS_ID:
                    label = f"Phone {conf:.2f}"
                    color = (0, 255, 0)  # Green
                elif cls_id == HEAD_CLASS_ID:
                    label = f"Head {conf:.2f}"
                    color = (255, 0, 0)  # Blue
                else:
                    label = f"Class {cls_id} {conf:.2f}"
                    color = (128, 128, 128)  # Gray

                # Draw bounding box and label on frame
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                cv2.putText(frame, label, (x1, max(y1 - 8, 20)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

        # Encode the frame as JPEG
        ret, buffer = cv2.imencode('.jpg', frame)
        frame_bytes = buffer.tobytes()
        # Yield frame as byte stream to browser
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')

# Route to render the live webcam page
@app.route('/live')
def live():
    return render_template('live.html')

# Fallback route to serve index.html if requested
@app.route('/index.html')
def index_page():
    return render_template('index.html')

# Route to stream webcam feed as video
@app.route('/video_feed')
def video_feed():
    return Response(generate_frames(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')

# Run the Flask server when this file is executed
if __name__ == '__main__':
    # Print message and start the server
    print("[INFO] Flask app is starting on http://127.0.0.1:5000")
    app.run(debug=True)
