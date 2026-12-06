#
# Filename......: main.py
# Project.......: DHT22, SQLite, FastAPI,
#                 FreeRTOS, and MicroPython
# Language......: MicroPython
# Tools.........: Thonny IDE
# Board Select..: ESP32S3 Dev Module
# Actual Board..: ESP32-S3 N16R8 Development Board
# Class.........: ITAI 2376 Deep Learning AI
# Semester......: Fall 2026
# Class Type....: Face-To-Face
# Instructor....: Viswanatha Rao
# Student.......: Olis Bahari
# Version.......: V1.3
# Date Written..: 11/23/2026
# Date Modified.: 11/30/2026
# Documentation.: See Design Document
#

import asyncio
import json
import time
import os
import binascii
import dht
import network
import gc

from machine import Pin

# ==========================================
# Software Configuration
# ==========================================

VERSION = "V1.3"

# Rao: Outside of Lab or house
# Lab: Lab or house

#WIFI_NAME = "Lab"
WIFI_NAME = "Rao"

WIFI_NETWORKS = {
    "Rao": "DeepLearning",
    "Lab": "rashtgilan"
}

if WIFI_NAME not in WIFI_NETWORKS:
    raise ValueError("Unknown Wi-Fi network")

WIFI_PASSWORD = WIFI_NETWORKS[WIFI_NAME]


# ==========================================
# Hardware Configuration
# ==========================================
DHT22_PIN = 1
LED_HEARTBEAT_PIN        = 40
LED_FAULT_PIN            = 39
LED_MODELING_LOGGING_PIN = 38

# ==========================================
# Timing Configuration
# ==========================================
SAMPLE_SECONDS = 5

WIFI_TIMEOUT = 20
WIFI_RETRY_SECONDS = 5
WIFI_MONITOR_SECONDS = 2

HEARTBEAT_ON_MS = 500
HEARTBEAT_OFF_MS = 500

HTTP_PORT = 80


# ==========================================
# Hardware Initialization
# ==========================================

led_heartbeat = Pin(LED_HEARTBEAT_PIN,Pin.OUT)
led_fault = Pin(LED_FAULT_PIN,Pin.OUT)

led_heartbeat.off()

sensor = dht.DHT22(Pin(DHT22_PIN))


# ==========================================
# Global Variables
# ==========================================

wifi = None

wifi_ready = asyncio.Event()

latest = {
    "sample_id": None,
    "sensors": {}
}


# ==========================================
# Get Wi-Fi Signal Strength
# ==========================================
def get_wifi_rssi():
    try:
        if wifi is not None and wifi.isconnected():
            return wifi.status("rssi")
    except (OSError, ValueError):
        pass
    return None



# ==========================================
# Display Wi-Fi Network Information
# ==========================================
def WiFi_Connection():
    try:
        if wifi is None or not wifi.isconnected():
            print("Wi-Fi is not connected")
            return None
        ip, subnet, gateway, dns = wifi.ifconfig()

        print("=" * 50)
        print("Wi-Fi Network Information")
        print("=" * 50)

        print("Wi-Fi Name :", WIFI_NAME)
        print("IP Address :", ip)
        print("Subnet Mask:", subnet)
        print("Gateway    :", gateway)
        print("DNS Server :", dns)
        print("RSSI       :", get_wifi_rssi(), "dBm")

        print(
            "Sensor API : http://{}:{}/api/readings"
            .format(ip, HTTP_PORT)
        )
        print(
            "Status API : http://{}:{}/api/status"
            .format(ip, HTTP_PORT)
        )
        print("=" * 50)
        return ip
    except OSError as error:
        print("Wi-Fi information error:", error)
        led_fault.on()
        return None



# ==========================================
# Reset Wi-Fi Interface
# ==========================================
async def reset_wifi():
    global wifi
    wifi_ready.clear()
    print("Resetting Wi-Fi interface...")
    try:
        if wifi is None:
            wifi = network.WLAN(network.STA_IF)
        if wifi.active():
            try:
                wifi.disconnect()
            except OSError:
                pass
            await asyncio.sleep(1)
            wifi.active(False)
        await asyncio.sleep(2)
        wifi.active(True)
        await asyncio.sleep(2)
        print("Wi-Fi interface initialized")
        return True
    except OSError as error:
        print("Wi-Fi reset error:", error)
        led_fault.on()
        return False



# ==========================================
# Wi-Fi Management Task
# ==========================================
async def keep_wifi_connected():
    last_ip = None
    initialized = False
    print("Wi-Fi management task started")
    while True:
        try:
            if not initialized:
                initialized = await reset_wifi()
                if not initialized:
                    await asyncio.sleep(
                        WIFI_RETRY_SECONDS
                    )
                    continue
            if not wifi.active():
                wifi_ready.clear()
                initialized = False
                last_ip = None
                continue
            # Monitor existing connection.
            if wifi.isconnected():
                ip = wifi.ifconfig()[0]
                if ip != last_ip:
                    WiFi_Connection()
                    last_ip = ip
                wifi_ready.set()

                await asyncio.sleep(WIFI_MONITOR_SECONDS)
                continue
            # Wi-Fi disconnected.
            wifi_ready.clear()
            last_ip = None
            print("Connecting to Wi-Fi:", WIFI_NAME)
            try:
                wifi.disconnect()
            except OSError:
                pass
            await asyncio.sleep(1)
            wifi.connect(WIFI_NAME,WIFI_PASSWORD)
            # Wait for Wi-Fi connection.
            for attempt in range(WIFI_TIMEOUT):
                if wifi.isconnected():
                    break
                print("Wi-Fi connecting:",attempt + 1,"/",WIFI_TIMEOUT)
                await asyncio.sleep(1)
            if not wifi.isconnected():
                print("Wi-Fi connection timeout")
                print("Wi-Fi status:", wifi.status())
                initialized = False
                await asyncio.sleep(WIFI_RETRY_SECONDS)
        except OSError as error:
            wifi_ready.clear()
            print("Wi-Fi internal error:", error)
            initialized = False
            last_ip = None
            await asyncio.sleep(WIFI_RETRY_SECONDS)



# ==========================================
# DHT22 Sensor Sampling Task
# ==========================================
async def sample_sensors():
    global latest
    boot_id = binascii.hexlify(os.urandom(8)).decode()
    sequence = 0
    print("DHT22 sampling task started")
    await asyncio.sleep(2)
    while True:
        try:
            sensor.measure()
            celsius = sensor.temperature()
            fahrenheit = round(celsius * 9 / 5 + 32,1)
            humidity = sensor.humidity()
            readings = {
                "temperature_c": celsius,
                "temperature_f": fahrenheit,
                "humidity_pct": humidity,
                "error": None
            }
            print(
                "DHT22 Temperature:",
                fahrenheit,
                "F",
                "Humidity:",
                humidity,
                "%"
            )
        except OSError as error:
            print("DHT22 Sensor error:", error)
            readings = {
                "temperature_c": None,
                "temperature_f": None,
                "humidity_pct": None,
                "error": str(error)
            }
        sequence += 1
        latest = {
            "sample_id": "{}-{}".format(boot_id,sequence),
            "sensors": {"DHT22": readings}
        }
        await asyncio.sleep(SAMPLE_SECONDS)



# ==========================================
# HTTP Client Handler
# ==========================================
async def handle_client(reader, writer):
    try:
        start = time.ticks_ms()
        request = await asyncio.wait_for(reader.read(1024),2)
        if not request:
            return
        while b"\r\n\r\n" not in request:
            remaining = 2048 - len(request)
            elapsed = time.ticks_diff(time.ticks_ms(),start)
            if remaining <= 0 or elapsed > 2000:
                return
            chunk = await asyncio.wait_for(reader.read(remaining),2)
            if not chunk:
                return
            request += chunk

        parts = request.split(b"\r\n",1)[0].split() 
        # Sensor readings endpoint.
        if (
            len(parts) == 3
            and parts[:2] == [
                b"GET",
                b"/api/readings"
            ]
        ):
            status = "200 OK"
            body = json.dumps(latest).encode()
        # System diagnostics endpoint.
        elif (
            len(parts) == 3
            and parts[:2] == [b"GET",b"/api/status"]
        ):
            connected = (
                wifi is not None
                and wifi.isconnected()
            )
            system_status = {
                "version": VERSION,
                "board": "ESP32-S3 N16R8",
                "wifi_ssid": WIFI_NAME,
                "wifi_connected": connected,
                "ip_address": (
                    wifi.ifconfig()[0]
                    if connected else None
                ),
                "wifi_rssi": get_wifi_rssi(),
                "free_heap": gc.mem_free(),
                "sample_seconds": SAMPLE_SECONDS
            }
            status = "200 OK"
            body = json.dumps(system_status).encode()
        else:
            status = "404 Not Found"
            body = b'{"error":"Unknown endpoint"}'
        header = (
            "HTTP/1.1 {}\r\n"
            "Content-Type: application/json\r\n"
            "Content-Length: {}\r\n"
            "Connection: close\r\n"
            "\r\n"
        ).format(status, len(body))
        writer.write(header.encode())
        writer.write(body)
        await asyncio.wait_for(writer.drain(),2)
    except (OSError, asyncio.TimeoutError) as error:
        print("HTTP client error:", error)
        led_fault.on()
    finally:
        try:
            writer.close()
            await asyncio.wait_for(writer.wait_closed(),2)
        except (OSError, asyncio.TimeoutError):
            pass



# ==========================================
# HTTP Server Task
# ==========================================
async def HTTP_Server_Task():
    print("HTTP server waiting for Wi-Fi...")
    while True:
        server = None
        try:
            await wifi_ready.wait()
            server = await asyncio.start_server(
                handle_client,"0.0.0.0",HTTP_PORT,backlog=4)
            print("HTTP server started")
            print("HTTP port:", HTTP_PORT)
            while wifi_ready.is_set():
                await asyncio.sleep(1)
            print("HTTP server: Wi-Fi disconnected")
        except OSError as error:
            print("HTTP server error:", error)
            led_fault.on()
        finally:
            if server is not None:
                try:
                    server.close()
                    await server.wait_closed()
                except OSError as error:
                    print("HTTP shutdown error:", error)
                    led_fault.on()
        await asyncio.sleep(2)



# ==========================================
# Heartbeat Task
# ==========================================
async def HeartBeat():
    print("Heartbeat task started")
    try:
        while True:
            led_heartbeat.on()
            await asyncio.sleep_ms(HEARTBEAT_ON_MS)
            led_heartbeat.off()
            await asyncio.sleep_ms(HEARTBEAT_OFF_MS)
    finally:
        led_heartbeat.off()



# ==========================================
# Main Program
# ==========================================
async def main():
    print("=" * 50)
    print("ESP32-S3 Weather Station")
    print("MicroPython Asyncio")
    print("Software Version:", VERSION)
    print("Selected Wi-Fi:", WIFI_NAME)
    print("DHT22 GPIO:", DHT22_PIN)
    print("Heartbeat GPIO:", LED_HEARTBEAT_PIN)
    print("Sampling Interval:", SAMPLE_SECONDS)
    print("=" * 50)

    tasks = [
        asyncio.create_task(sample_sensors()),
        asyncio.create_task(keep_wifi_connected()),
        asyncio.create_task(HeartBeat()),
        asyncio.create_task(HTTP_Server_Task())
    ]

    print("All asynchronous tasks created")
    try:
        await asyncio.gather(*tasks)
    finally:
        for task in tasks:
            task.cancel()
        await asyncio.gather(
            *tasks,
            return_exceptions=True
        )



# ==========================================
# Program Entry Point
# ==========================================
if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("Program stopped by user")
    finally:
        led_heartbeat.off()
        if wifi is not None:
            try:
                wifi.disconnect()
            except OSError:
                pass
            try:
                wifi.active(False)
            except OSError:
                pass
        asyncio.new_event_loop()
        print("Program terminated")
