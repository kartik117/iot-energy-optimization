from AWSIoTPythonSDK.MQTTLib import AWSIoTMQTTClient
import time, json, random, math
from datetime import datetime, timedelta
import requests

import config


# -------------------- Helpers --------------------

def is_weekend(dt: datetime) -> bool:
    return dt.weekday() >= 5

def tou_rate(dt: datetime) -> float:
    h = dt.hour
    return config.RATE_PEAK if (config.PEAK_START_HOUR <= h < config.PEAK_END_HOUR) else config.RATE_OFFPEAK

def clamp(x, lo, hi):
    return max(lo, min(hi, x))

def add_power_noise(kw: float) -> float:
    if kw <= 0:
        return 0.0
    frac = random.uniform(*config.POWER_NOISE_FRACTION)
    sign = -1 if random.random() < 0.5 else 1
    noisy = kw * (1 + sign * frac)
    return round(max(noisy, 0.0), 3)

def add_temp_noise(c: float) -> float:
    return round(c + random.uniform(-config.TEMP_SENSOR_NOISE_C, config.TEMP_SENSOR_NOISE_C), 2)

# -------------------- Live Weather (Open-Meteo) --------------------

class LiveWeatherCache:
    def __init__(self):
        self.last_fetch_ts = 0.0
        self.last_temp_c = None

    def get_outside_temp_c(self) -> float:
        now = time.time()
        if self.last_temp_c is not None and (now - self.last_fetch_ts) < config.WEATHER_REFRESH_SECONDS:
            return self.last_temp_c

        url = (
            "https://api.open-meteo.com/v1/forecast"
            f"?latitude={config.SYR_LAT}&longitude={config.SYR_LON}"
            "&current=temperature_2m"
        )
        try:
            r = requests.get(url, timeout=8)
            r.raise_for_status()
            data = r.json()
            temp = float(data["current"]["temperature_2m"])
            self.last_temp_c = round(temp, 2)
            self.last_fetch_ts = now
            return self.last_temp_c
        except Exception:
            # Fallback: if we have a cached value, reuse it
            if self.last_temp_c is not None:
                return self.last_temp_c
            # Absolute fallback: winter synthetic (only if first call fails)
            return synthetic_winter_outside(datetime.now())

def synthetic_winter_outside(dt: datetime) -> float:
    # -15..+5 daily cycle (fallback only)
    hour = dt.hour + dt.minute / 60.0
    radians = 2 * math.pi * ((hour - 4.0) / 24.0)
    base_min, base_max = -15.0, 5.0
    mid = (base_min + base_max) / 2.0
    amp = (base_max - base_min) / 2.0
    temp = mid + amp * math.sin(radians) + random.uniform(-1.0, 1.0)
    return round(temp, 2)

# -------------------- Occupancy + Lighting --------------------

def occupancy_model(dt: datetime) -> int:
    """
    4 occupants max.
    Winter-ish:
    - Weekday daytime lower (class/work)
    - Evenings higher
    - Weekends higher throughout
    """
    wknd = is_weekend(dt)
    h = dt.hour

    if wknd:
        if 0 <= h < 7:
            base = random.choice([0, 1, 1, 2])
        elif 7 <= h < 23:
            base = random.choice([2, 3, 4, 4])
        else:
            base = random.choice([0, 1, 1, 2])
    else:
        if 0 <= h < 7:
            base = random.choice([0, 1, 1, 2])
        elif 7 <= h < 9:
            base = random.choice([1, 2, 3])
        elif 9 <= h < 16:
            base = random.choice([0, 0, 1, 1, 2])
        elif 16 <= h < 23:
            base = random.choice([2, 3, 4, 4])
        else:
            base = random.choice([0, 1, 1, 2])

    return int(clamp(base, 0, config.MAX_OCCUPANTS))

def lights_kw(dt: datetime, occ: int) -> float:
    """
    Winter lighting: more usage before 8am and after ~4:30pm.
    """
    h = dt.hour + dt.minute / 60.0
    likely_on = (h < 8.0) or (h >= 16.5)
    if occ == 0 and not likely_on:
        return 0.0

    p = 0.2
    if likely_on:
        p = 0.75
    if occ >= 3:
        p += 0.1

    if random.random() < min(p, 0.95):
        return round(random.uniform(*config.LIGHTS_KW_RANGE), 3)
    return 0.0

def table_lamps_kw(dt: datetime, occ: int) -> float:
    # lamps typically evening/night, and if someone is home
    h = dt.hour
    if occ == 0:
        return 0.0
    p = 0.05
    if 18 <= h < 24:
        p = 0.25
    if random.random() < p:
        return round(random.uniform(*config.TABLE_LAMPS_KW_RANGE), 3)
    return 0.0

# -------------------- Device models --------------------

def fridge_kw() -> float:
    """
    Fridge runs 24/7:
    - Base load always present
    - Compressor cycles on/off
    """

    # Always-on base load (electronics + fan)
    base_kw = random.uniform(0.04, 0.06)

    # Compressor ON about 35% of the time
    if random.random() < 0.35:
        comp_kw = random.uniform(0.08, 0.20)
    else:
        comp_kw = 0.0

    return round(base_kw + comp_kw, 3)


def water_heater_kw(dt: datetime, occ: int) -> float:
    # short cycles, more in morning/evening
    h = dt.hour
    peak = (6 <= h < 9) or (18 <= h < 22)
    p = 0.05 + (0.12 if peak else 0.0) + (0.05 if occ >= 3 else 0.0)
    if random.random() < min(p, 0.30):
        return round(random.uniform(*config.WATER_HEATER_KW_RANGE), 3)
    return 0.0

def tv_kw(dt: datetime, occ: int) -> float:
    if occ == 0:
        return 0.0
    h = dt.hour
    p = 0.05 + (0.25 if 18 <= h < 23 else 0.0) + (0.10 if is_weekend(dt) else 0.0)
    if random.random() < min(p, 0.60):
        return round(random.uniform(*config.TV_KW_RANGE), 3)
    return 0.0

def laptops_kw(dt: datetime, occ: int) -> float:
    if occ == 0:
        return 0.0
    # up to 3 laptops in use; scale with occupancy
    max_laptops = min(3, occ)
    active = 0
    h = dt.hour
    # more likely evening + daytime on weekends
    base_p = 0.20 + (0.20 if 18 <= h < 23 else 0.0) + (0.10 if is_weekend(dt) and 10 <= h < 18 else 0.0)
    for _ in range(max_laptops):
        if random.random() < min(base_p, 0.80):
            active += 1
    if active == 0:
        return 0.0
    each = random.uniform(*config.LAPTOP_EACH_KW_RANGE)
    return round(active * each, 3)

def chargers_kw(dt: datetime, occ: int) -> float:
    # small baseline if anyone is home, plus extra at night
    if occ == 0:
        return 0.0
    h = dt.hour
    lo, hi = config.CHARGERS_TOTAL_KW_RANGE
    kw = random.uniform(lo, hi)
    if 22 <= h or h < 7:
        kw *= 1.2
    return round(min(kw, hi * 1.3), 3)

def pc_kw(dt: datetime, occ: int) -> float:
    if occ == 0:
        return 0.0
    h = dt.hour
    p = 0.05 + (0.18 if 19 <= h < 24 else 0.0) + (0.08 if is_weekend(dt) and 12 <= h < 18 else 0.0)
    if random.random() < min(p, 0.50):
        return round(random.uniform(*config.PC_KW_RANGE), 3)
    return 0.0

def ps5_kw(dt: datetime, occ: int) -> float:
    if occ == 0:
        return 0.0
    h = dt.hour
    p = 0.03 + (0.18 if 19 <= h < 23 else 0.0) + (0.08 if is_weekend(dt) and 14 <= h < 20 else 0.0)
    if random.random() < min(p, 0.40):
        return round(random.uniform(*config.PS5_KW_RANGE), 3)
    return 0.0

# Kitchen: microwave/air fryer are short spikes
class KitchenEvents:
    def __init__(self):
        self.microwave_until = None
        self.airfryer_until = None

    def tick(self, dt: datetime, occ: int):
        # end events
        if self.microwave_until and dt >= self.microwave_until:
            self.microwave_until = None
        if self.airfryer_until and dt >= self.airfryer_until:
            self.airfryer_until = None

        if occ == 0:
            return

        # Meal windows
        h = dt.hour
        meal_window = (7 <= h < 9) or (12 <= h < 14) or (18 <= h < 21)
        p_hour = config.KITCHEN_EVENT_PROB_PER_HOUR * (1.6 if meal_window else 0.35)
        p_tick = p_hour * (config.PUBLISH_INTERVAL_SECONDS / 3600.0)

        # Start microwave event (~1-4 min)
        if self.microwave_until is None and random.random() < min(p_tick, 0.03):
            mins = random.randint(1, 4)
            self.microwave_until = dt + timedelta(minutes=mins)

        # Start air fryer event (~8-20 min) less frequent than microwave
        if self.airfryer_until is None and random.random() < min(p_tick * 0.35, 0.015):
            mins = random.randint(8, 20)
            self.airfryer_until = dt + timedelta(minutes=mins)

    def microwave_kw(self) -> float:
        if self.microwave_until is None:
            return 0.0
        return round(random.uniform(*config.MICROWAVE_KW_RANGE), 3)

    def airfryer_kw(self) -> float:
        if self.airfryer_until is None:
            return 0.0
        return round(random.uniform(*config.AIR_FRYER_KW_RANGE), 3)

# Laundry: washer then dryer sequential cycles
class LaundryCycle:
    def __init__(self):
        self.state = "IDLE"  # IDLE, WASHING, DRYING
        self.wash_until = None
        self.dry_until = None
        self.next_laundry_day = self._schedule_next_laundry_day(datetime.now())

    def _schedule_next_laundry_day(self, now: datetime) -> datetime:
        # roughly 3 laundry days per week -> every 2-3 days
        days = random.choice([2, 2, 3])
        target = (now + timedelta(days=days)).replace(hour=random.choice([18, 19, 20, 21, 22]), minute=0, second=0, microsecond=0)
        return target

    def tick(self, dt: datetime, occ: int):
        # Finish washing/drying
        if self.state == "WASHING" and dt >= self.wash_until:
            self.state = "DRYING"
            mins = random.randint(45, 70)
            self.dry_until = dt + timedelta(minutes=mins)
        elif self.state == "DRYING" and dt >= self.dry_until:
            self.state = "IDLE"
            self.wash_until = None
            self.dry_until = None
            self.next_laundry_day = self._schedule_next_laundry_day(dt)

        # Start new laundry
        if self.state == "IDLE" and dt >= self.next_laundry_day and occ > 0:
            # start washer 30-50 min
            self.state = "WASHING"
            mins = random.randint(30, 50)
            self.wash_until = dt + timedelta(minutes=mins)

    def washer_kw(self) -> float:
        if self.state != "WASHING":
            return 0.0
        return round(random.uniform(*config.WASHER_KW_RANGE), 3)

    def dryer_kw(self) -> float:
        if self.state != "DRYING":
            return 0.0
        return round(random.uniform(*config.DRYER_KW_RANGE), 3)

# -------------------- Thermostat / indoor temp --------------------

def setpoint_for_outside(outside_c: float) -> float:
    return config.SETPOINT_VERY_COLD_C if outside_c <= config.VERY_COLD_OUTSIDE_C else config.SETPOINT_NORMAL_C

def heater_control(inside_c: float, setpoint: float, heater_on: bool) -> bool:
    if heater_on and inside_c > (setpoint + config.HYST_OFF_DELTA):
        return False
    if (not heater_on) and inside_c < (setpoint - config.HYST_ON_DELTA):
        return True
    return heater_on

def heater_kw(heater_on: bool, outside_c: float) -> float:
    if not heater_on:
        return 0.0
    lo, hi = config.HEATER_KW_RANGE
    # colder -> closer to high end
    if outside_c <= -12:
        return round(random.uniform((lo + hi) / 2.0, hi), 3)
    if outside_c <= -5:
        return round(random.uniform(lo + 0.4, hi), 3)
    return round(random.uniform(lo, hi - 0.6), 3)

def update_indoor_temp(inside_c: float, outside_c: float, heater_on: bool) -> float:
    # heat loss proportional to delta; more loss when colder
    delta = inside_c - outside_c
    loss_coeff = 0.0028 if outside_c > -8 else 0.0038
    inside_c = inside_c - (loss_coeff * delta)

    if heater_on:
        inside_c += random.uniform(0.05, 0.13)  # per 10s tick

    # Keep within physical plausible bounds
    return round(clamp(inside_c, 16.0, 25.0), 2)

# -------------------- AWS IoT --------------------

def connect_client() -> AWSIoTMQTTClient:
    client = AWSIoTMQTTClient(config.CLIENT_ID)
    client.configureEndpoint(config.ENDPOINT, 8883)
    client.configureCredentials(config.ROOT_CA, config.KEY, config.CERT)

    client.configureOfflinePublishQueueing(-1)
    client.configureDrainingFrequency(2)
    client.configureConnectDisconnectTimeout(10)
    client.configureMQTTOperationTimeout(5)

    print("Connecting to AWS IoT...")
    client.connect()
    print("Connected!")
    return client

# -------------------- Main --------------------

def main():
    client = connect_client()
    weather = LiveWeatherCache()
    kitchen = KitchenEvents()
    laundry = LaundryCycle()

    inside_c = 20.7
    heater_on = False

    while True:
        dt = datetime.now()

        occ = occupancy_model(dt)
        outside_c = weather.get_outside_temp_c()
        setpoint_c = setpoint_for_outside(outside_c)

        # thermostat
        heater_on = heater_control(inside_c, setpoint_c, heater_on)
        inside_c = update_indoor_temp(inside_c, outside_c, heater_on)

        # device events
        kitchen.tick(dt, occ)
        laundry.tick(dt, occ)

        # device powers
        kw_heater = heater_kw(heater_on, outside_c)
        kw_fridge = fridge_kw()
        kw_lights = lights_kw(dt, occ)
        kw_lamps = table_lamps_kw(dt, occ)
        kw_wh = water_heater_kw(dt, occ)

        kw_tv = tv_kw(dt, occ)
        kw_laptops = laptops_kw(dt, occ)
        kw_pc = pc_kw(dt, occ)
        kw_ps5 = ps5_kw(dt, occ)
        kw_chargers = chargers_kw(dt, occ)

        kw_micro = kitchen.microwave_kw()
        kw_air = kitchen.airfryer_kw()

        kw_washer = laundry.washer_kw()
        kw_dryer = laundry.dryer_kw()

        # sum + noise
        device_map = {
            "heater_kw": kw_heater,
            "fridge_kw": kw_fridge,
            "lights_kw": kw_lights,
            "table_lamps_kw": kw_lamps,
            "water_heater_kw": kw_wh,

            "tv_kw": kw_tv,
            "laptops_kw": kw_laptops,
            "pc_kw": kw_pc,
            "ps5_kw": kw_ps5,
            "chargers_kw": kw_chargers,

            "microwave_kw": kw_micro,
            "air_fryer_kw": kw_air,

            "washer_kw": kw_washer,
            "dryer_kw": kw_dryer,
        }

        # apply mild noise to each non-zero device
        for k in list(device_map.keys()):
            device_map[k] = add_power_noise(device_map[k])

        total_kw = round(sum(device_map.values()), 3)

        # pricing + cost estimate
        rate = tou_rate(dt)
        est_cost_per_hour = round(total_kw * rate, 4)

        # peak indicator
        peak_violation = int(total_kw > config.PEAK_THRESHOLD_KW)

        payload = {
            "timestamp_iso": dt.isoformat(timespec="seconds"),
            "home_id": "H1",
            "season": "winter",
            "rooms": config.ROOMS,
            "occupancy": occ,

            "outside_temp_c": add_temp_noise(outside_c),
            "inside_temp_c": add_temp_noise(inside_c),
            "setpoint_temp_c": setpoint_c,
            "heater_state": int(heater_on),

            "hour_of_day": dt.hour,
            "is_weekend": int(is_weekend(dt)),

            "tariff_usd_per_kwh": rate,
            "est_cost_usd_per_hour": est_cost_per_hour,

            "total_power_kw": total_kw,
            "peak_threshold_kw": config.PEAK_THRESHOLD_KW,
            "peak_violation": peak_violation,

            "devices": device_map,
            "laundry_state": laundry.state
        }

        client.publish(config.TOPIC_TELEMETRY, json.dumps(payload), 1)
        print("Published:", payload)

        time.sleep(config.PUBLISH_INTERVAL_SECONDS)


if __name__ == "__main__":
    main()
