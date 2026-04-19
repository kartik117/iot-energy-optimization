from AWSIoTPythonSDK.MQTTLib import AWSIoTMQTTClient
import time
import json


ENDPOINT = "ahqp6cc71h1ei-ats.iot.us-east-2.amazonaws.com"
CLIENT_ID = "iot-energy-home-1"
TOPIC = "home/energy/test"

ROOT_CA = "certs/AmazonRootCA1.pem"
CERT = "certs/device.pem.crt"
KEY = "certs/private.pem.key"


client = AWSIoTMQTTClient(CLIENT_ID)
client.configureEndpoint(ENDPOINT, 8883)

client.configureCredentials(ROOT_CA, KEY, CERT)

client.configureOfflinePublishQueueing(-1)
client.configureDrainingFrequency(2)
client.configureConnectDisconnectTimeout(10)
client.configureMQTTOperationTimeout(5)

print("Connecting to AWS IoT...")
client.connect()
print("Connected!")

while True:
    data = {
        "device": "Heater",
        "power_kw": 3.5,
        "inside_temp": 21,
        "outside_temp": -6,
        "timestamp": time.time()
    }

    client.publish(TOPIC, json.dumps(data), 1)
    print("Sent:", data)

    time.sleep(5)
