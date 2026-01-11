# Yees drive.py

# import socketio 
# import eventlet
# from flask import Flask
# from tensorflow.keras.models import load_model
# import base64
# from io import BytesIO
# from PIL import Image
# import numpy as np
# import cv2


# sio = socketio.Server()
# app = Flask(__name__)
# speed_limit = 8
# min_throttle = 0.05
# max_throttle = 0.2
# prev_steering = 0.0

# def crop_image(img_rgb):
#     h, w, _ = img_rgb.shape
#     top = 24
#     bottom = 7
#     left = 0
#     right = 0

#     # Basic safety checks
#     top = max(0, min(top, h - 1))
#     bottom = max(0, min(bottom, h - top - 1))
#     left = max(0, min(left, w - 1))
#     right = max(0, min(right, w - left - 1))

#     return img_rgb[top:h - bottom, left:w - right]

# def img_preprocess(img):
#     img = crop_image(img)              
#     img = img[60:135, :, :]            
#     img = cv2.cvtColor(img, cv2.COLOR_RGB2YUV)
#     img = cv2.GaussianBlur(img, (3, 3), 0)
#     img = cv2.resize(img, (200, 66))
#     img = img.astype(np.float32) / 255.0
#     return img

# @sio.on('telemetry')
# def telemetry(sid, data):
#     image = Image.open(BytesIO(base64.b64decode(data['image'])))
#     image = np.asarray(image)
#     image = img_preprocess(image)
#     image = np.array([image])
#     speed = float(data['speed'])

#     # steering_angle = model.predict(image, verbose=0).item()
#     # steering_angle = np.clip(steering_angle, -1.0, 1.0)

#     # # throttle = 1.0 - speed/speed_limit
#     # # slow down when turning more
#     # turn = abs(steering_angle)
#     # target_speed = speed_limit - (turn * 4.0)   # reduce speed in turns
#     # target_speed = max(6.0, target_speed)

#     # dynamic_max_throttle = 0.45 if speed < 2.0 else 0.25

#     # throttle = 0.2 + (target_speed - speed) * 0.05
#     # throttle = np.clip(throttle, min_throttle, dynamic_max_throttle)
#     # print("speed:", speed, "steer:", steering_angle, "throttle:", throttle)
#     # send_control(steering_angle, throttle)
    

#     raw = model.predict(image, verbose=0).item()
#     steering_angle = float(np.clip(raw, -1.0, 1.0))

#     global prev_steering
#     alpha = 0.8
#     steering_angle = alpha * prev_steering + (1 - alpha) * steering_angle
#     prev_steering = steering_angle


#     turn = abs(steering_angle)

#     # target speed: fast on straights, slow in turns
#     target_speed = 6.0 - turn * 8.0
#     target_speed = float(np.clip(target_speed, 1.0, 6.0))

#     # dynamic max throttle: more power when slow (hill), less when fast
#     dynamic_max_throttle = 0.45 if speed < 3.0 else 0.25

#     # simple controller
#     base_throttle = 0.12
#     kp = 0.04
#     throttle = base_throttle + kp * (target_speed - speed)
#     throttle = float(np.clip(throttle, 0.05, dynamic_max_throttle))

#     print(f"speed={speed:.2f} target={target_speed:.2f} steer={steering_angle:.3f} thr={throttle:.3f}")
#     send_control(steering_angle, throttle)

    
# @sio.on('connect')
# def connect(sid, environ):
#     print('Connected')
#     send_control(0, 0)
    
# def send_control(steering_angle, throttle):
#     sio.emit('steer', data = { 
#         'steering_angle' : steering_angle.__str__(),
#         'throttle' : throttle.__str__()
#     })



# if __name__ == "__main__":
#     model = load_model("NNv.1.keras")
#     app = socketio.Middleware(sio, app)
#     eventlet.wsgi.server(eventlet.listen(('', 4567)), app)























# James' drive.py , I have different socket connection settings as i was experiencing issues with connecting to the Udacity simulator
# as my ports wwere being blocked for some reason. So i used Chat gpt to help me reconfigure the socketio connection settings 
# to allow connection to the simulator.
import socketio
import eventlet
eventlet.monkey_patch()  # Patch standard library for async compatibility

from flask import Flask
from tensorflow.keras.models import load_model
import tensorflow as tf  # Needed for custom loss function
import base64
from io import BytesIO
from PIL import Image
import numpy as np
import cv2

# Force Socket.IO compatibility with Udacity simulator by allowing all origins and enabling logging
sio = socketio.Server(
    async_mode='eventlet',  # Use eventlet for async operations
    cors_allowed_origins='*',  # Allow connections from any origin
    logger=True,  # Enable logging
    engineio_logger=True  # Enable engine.io logging
)

app = Flask(__name__)  # Create Flask app instance

# Speed and control configuration constants
SPEED_LIMIT = 28.0  
MIN_SPEED = 18.0  
TARGET_SPEED = 22.0  

### chat gpt ###
KP = 0.42  # Proportional gain , this will help to reduce the rise time which is the time taken to reach the target speed
KI = 0.0012  # Integral gain , this will help to eliminate steady-state error which is the difference between target and actual speed
KD = 0.05  # Derivative gain , this will help to reduce the oscillations which is the fluctuations around the target speed
MAX_BRAKE = 0.33  # Maximum braking force applied when exceeding speed limit


integral = 0.0  # Accumulated error over time which helps eliminate steady-state error which is the difference between target and actual speed
previous_error = 0.0  # Error from previous iteration whicich will help to calculate the derivative term which reduces oscillations



CROP_TOP = 24  
CROP_BOTTOM = 7 
CROP_LEFT = 0  
CROP_RIGHT = 0 


def crop_image(img_rgb):
    h, w, _ = img_rgb.shape
    top = max(0, min(CROP_TOP, h - 1))
    bottom = max(0, min(CROP_BOTTOM, h - top - 1))
    left = max(0, min(CROP_LEFT, w - 1))
    right = max(0, min(CROP_RIGHT, w - left - 1))
    return img_rgb[top:h - bottom, left:w - right]


def img_preprocess(img):
    img = crop_image(img)  
    img = cv2.cvtColor(img, cv2.COLOR_RGB2YUV) 
    img = cv2.GaussianBlur(img, (3, 3), 0)  
    img = cv2.resize(img, (200, 66))  
    img = img.astype(np.float32) / 255.0  
    return img


@sio.on('telemetry')
def telemetry(sid, data):
    global integral, previous_error  

    if data is None:
        return  

    # Decode the base64 image from simulator and convert to numpy array
    image = Image.open(BytesIO(base64.b64decode(data['image'])))
    image = np.asarray(image)
    image = img_preprocess(image)  
    image = np.expand_dims(image, axis=0)  

    speed = float(data['speed'])  # Current speed from simulator

    # Predict steering angle using the trained neural network model
    steering_angle = float(model.predict(image, verbose=0)[0])

    
    ### chat gpt ###
    error = TARGET_SPEED - speed  # Speed error
    integral += error  # Accumulate integral
    derivative = error - previous_error  # Calculate derivative
    previous_error = error  # Update previous error

    pid_output = KP * error + KI * integral + KD * derivative  # PID output

    # Throttle/brake logic based on speed
    if speed < MIN_SPEED:
        # Accelerate if too slow
        throttle = max(pid_output, 0.2)
    elif speed > SPEED_LIMIT:
        # Brake if too fast
        throttle = -MAX_BRAKE
    else:
        # Normal throttle control
        throttle = max(0.0, min(1.0, pid_output))

    send_control(steering_angle, throttle)  # Send control commands to simulator





@sio.on('connect')
def connect(sid, environ):
    print('Simulator connected')
    send_control(0.0, 0.0) 


def send_control(steering_angle, throttle):
    sio.emit(
        'steer', 
        data={
            'steering_angle': str(steering_angle),  #
            'throttle': str(throttle)  
        },
        skip_sid=True 
    )


### Chat gpt ###
# Custom loss function used during model loading
def weighted_mse(y_true, y_pred):
    # Give less weight to small steering angles, more to larger ones
    weights = tf.where(tf.abs(y_true) < 0.05, 0.5, 1.0)
    return tf.reduce_mean(weights * tf.square(y_true - y_pred))


if __name__ == "__main__":
    print("Loading model...")
    model = load_model("NNv6_weighted.keras", custom_objects={"weighted_mse": weighted_mse})  # Load trained model

    print("Starting server on port 4567...")
    app = socketio.Middleware(sio, app) 

    eventlet.wsgi.server(
        eventlet.listen(('', 4567)),  
        app,
        log_output=True  # Enable logging
    )
