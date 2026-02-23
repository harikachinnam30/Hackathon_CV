import urllib.request

url = "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/latest/face_landmarker.task"
out = "face_landmarker.task"
urllib.request.urlretrieve(url, out)
print("Downloaded:", out)