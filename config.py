HOST = "10.52.16.49"
PORT = 8000
CONNECT_TIMEOUT = 5
WAIT_TIMEOUT = 45
CAMERA_TIMEOUT = 4
UNCERTAINTY_LIMIT = 2
VLM_MODEL = "qwen2.5vl:3b"
VLM_URL = "http://127.0.0.1:11434/api/chat"
VLM_TIMEOUT = 30

# Live joint readings confirm Controller Left = SDK right on this robot.
ANTENNA_CHANNEL_BY_SIGN = {"green-check": "right", "red-cross": "left"}
