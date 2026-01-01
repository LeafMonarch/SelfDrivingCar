import socketio 
import eventlet
from flask import Flask
from tensorflow.keras.models import load_model
import base64
from io import BytesIO
from PIL import Image
import numpy as np
import cv2


sio = socketio.Server()
app = Flask(__name__)
speed_limit = 10

def crop_image(img_rgb):
    h, w, _ = img_rgb.shape
    top = 24
    bottom = 7
    left = 0
    right = 0

    # Basic safety checks
    top = max(0, min(top, h - 1))
    bottom = max(0, min(bottom, h - top - 1))
    left = max(0, min(left, w - 1))
    right = max(0, min(right, w - left - 1))

    return img_rgb[top:h - bottom, left:w - right]

def img_preprocess(img):
    img = crop_image(img)              
    img = img[60:135, :, :]            
    img = cv2.cvtColor(img, cv2.COLOR_RGB2YUV)
    img = cv2.GaussianBlur(img, (3, 3), 0)
    img = cv2.resize(img, (200, 66))
    img = img.astype(np.float32) / 255.0
    return img

@sio.on('telemetry')
def telemetry(sid, data):
    image = Image.open(BytesIO(base64.b64decode(data['image'])))
    image = np.asarray(image)
    image = img_preprocess(image)
    image = np.array([image])
    speed = float(data['speed'])
    throttle = 1.0 - speed/speed_limit
    steering_angle = model.predict(image, verbose=0).item()
    send_control(steering_angle, throttle)
    
@sio.on('connect')
def connect(sid, environ):
    print('Connected')
    send_control(0, 0)
    
def send_control(steering_angle, throttle):
    sio.emit('steer', data = {
        'steering_angle' : steering_angle.__str__(),
        'throttle' : throttle.__str__()
    })



if __name__ == "__main__":
    model = load_model("NNv.1.keras")
    app = socketio.Middleware(sio, app)
    eventlet.wsgi.server(eventlet.listen(('', 4567)), app)