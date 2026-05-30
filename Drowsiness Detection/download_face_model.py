import os
import urllib.request

# Official Google MediaPipe URL for the face landmarker asset
model_url = "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task"
output_filename = "face_landmarker.task"

print("Starting face landmark model download... Please wait.")

try:
    # Fetch and download the file into the working directory
    urllib.request.urlretrieve(model_url, output_filename)
    print(f"Download complete! Saved to: {os.path.abspath(output_filename)}")
except Exception as e:
    print(f"An error occurred while downloading the model asset: {e}")