

# DHT11 + DHT22 Weather Station

The ESP32-S3 runs MicroPython and samples every five seconds. A FastAPI
service on the PC polls the board, stores each unique sample in SQLite, and
displays both sensors in a browser. SQLite records the PC's first receipt time
in UTC. Separate sensor errors let the other sensor keep reporting.

https://github.com/OlisBahari/Olis-Bahari-DL-ITAI-2376/blob/main/Final%20Weather%20Station%20Edge%20AI%20FastAPI/Picture/PC%20ESP32%20Weather%20Station.jpg


## 1. Wire the sensors with the board unplugged

Use the GPIO labels, which may differ from physical header positions.

| Sensor | VCC | Data | Ground |
| --- | --- | --- | --- |
| DHT11 | 3V3 | GPIO1 | GND |
| DHT22 | 3V3 | GPIO2 | GND |

Follow the labels on your sensor modules. For a bare sensor, check its pinout
and install a 4.7–10 kΩ pull-up between its data pin and 3V3. Modules often
include a pull-up. Use a separate pull-up on each bare sensor's data line.

## 2. Set up the ESP32-S3 in Thonny

1. Connect the ESP32-S3 with a USB data cable. With MicroPython already
   installed, select the MicroPython (ESP32) interpreter and the board's COM port.
2. Open esp32/main.py and edit WIFI_NAME and WIFI_PASSWORD for your 2.4 GHz network.
3. Save it as main.py on the MicroPython device. Back up any existing main.py first.
4. Reset the board. Copy the IPv4 address shown in the Thonny Shell after
   “Sensor API”. You can open that URL in a browser to check the raw JSON.

## 3. Run FastAPI and SQLite on Windows

Connect the PC and board to the same local network. In PowerShell, from
the extracted project folder, run these commands. Replace the example IP.

```powershell
cd pc
python -m pip install "fastapi>=0.115,<1" "uvicorn>=0.30,<1"
$env:WEATHER_ESP32_IP = "192.168.1.42"
python -m uvicorn weather_api:app --host 127.0.0.1 --port 8000
```

Open http://127.0.0.1:8000. The project automatically creates weather.sqlite3
in the pc folder. The history link shows recent rows. Stop the server with
Ctrl+C. Keep the PC running to collect new data. During a PC or network
outage, the board keeps sampling but only retains the latest sample in RAM.

## How the tasks run

The ESP32-S3 MicroPython port runs over ESP-IDF and FreeRTOS. At the
MicroPython level, this project uses asyncio to schedule sensor sampling,
Wi-Fi reconnection, and HTTP handling cooperatively. To observe the tasks,
disconnect and reconnect the local Wi-Fi. The board resumes serving its
latest sample when Wi-Fi returns. For direct FreeRTOS task creation,
priorities, and core pinning, use an ESP-IDF C/C++ exercise.

