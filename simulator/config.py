# config.py

# AWS IoT
ENDPOINT = "ahqp6cc71h1ei-ats.iot.us-east-2.amazonaws.com"
CLIENT_ID = "iot-energy-home-1"
TOPIC_TELEMETRY = "home/energy/telemetry"

ROOT_CA = "certs/AmazonRootCA1.pem"
CERT = "certs/device.pem.crt"
KEY = "certs/private.pem.key"

# Simulator
PUBLISH_INTERVAL_SECONDS = 10

# Rooms
ROOMS = ["LivingRoom", "Kitchen", "Bedroom1", "Bedroom2", "Bedroom3", "Bathroom", "Balcony"]
MAX_OCCUPANTS = 4

# Syracuse live weather (Open-Meteo) caching
SYR_LAT = 43.0481
SYR_LON = -76.1474
WEATHER_REFRESH_SECONDS = 15 * 60  # 15 minutes

# Winter thermostat
SETPOINT_NORMAL_C = 21.0
SETPOINT_VERY_COLD_C = 23.0
VERY_COLD_OUTSIDE_C = -10.0  # if outside <= -10 => setpoint 23
HYST_ON_DELTA = 0.5          # heater ON if inside < setpoint - 0.5
HYST_OFF_DELTA = 0.3         # heater OFF if inside > setpoint + 0.3
COMFORT_MIN_C = 20.0
COMFORT_MAX_C = 23.0

# TOU pricing
PEAK_START_HOUR = 17
PEAK_END_HOUR = 22
RATE_PEAK = 0.25
RATE_OFFPEAK = 0.12

# Peak control threshold (kW)
PEAK_THRESHOLD_KW = 6.5

# Noise
TEMP_SENSOR_NOISE_C = 0.3          # +/- 0.3C
POWER_NOISE_FRACTION = (0.03, 0.07) # 3%..7%

# Device power ranges (kW)
HEATER_KW_RANGE = (2.5, 5.0)
FRIDGE_KW_RANGE = (0.08, 0.25)
LIGHTS_KW_RANGE = (0.05, 0.40)
WATER_HEATER_KW_RANGE = (3.0, 4.5)

TV_KW_RANGE = (0.08, 0.20)
LAPTOP_EACH_KW_RANGE = (0.04, 0.10)
PC_KW_RANGE = (0.30, 0.70)
PS5_KW_RANGE = (0.18, 0.25)

AIR_FRYER_KW_RANGE = (1.2, 1.8)
MICROWAVE_KW_RANGE = (1.0, 1.5)

CHARGERS_TOTAL_KW_RANGE = (0.01, 0.05)
TABLE_LAMPS_KW_RANGE = (0.02, 0.06)

WASHER_KW_RANGE = (0.4, 0.8)
DRYER_KW_RANGE = (2.0, 3.5)



KITCHEN_EVENT_PROB_PER_HOUR = 0.35     # cooking events around meal times
LAUNDRY_EVENT_PROB_PER_WEEK = 3        # ~3 laundry days/week (washer+dryer)
