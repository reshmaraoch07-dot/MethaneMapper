"""Nearest-city names, so a hotspot reads as '40 km NE of Patna'."""
import numpy as np

CITIES = {
    "Delhi": (28.61, 77.21), "Mumbai": (19.08, 72.88), "Kolkata": (22.57, 88.36), "Chennai": (13.08, 80.27),
    "Bengaluru": (12.97, 77.59), "Hyderabad": (17.39, 78.49), "Ahmedabad": (23.02, 72.57), "Pune": (18.52, 73.86),
    "Surat": (21.17, 72.83), "Jaipur": (26.91, 75.79), "Lucknow": (26.85, 80.95), "Kanpur": (26.45, 80.33),
    "Nagpur": (21.15, 79.09), "Indore": (22.72, 75.86), "Bhopal": (23.26, 77.41), "Patna": (25.59, 85.14),
    "Vadodara": (22.31, 73.18), "Ludhiana": (30.90, 75.86), "Agra": (27.18, 78.01), "Nashik": (20.00, 73.79),
    "Rajkot": (22.30, 70.80), "Varanasi": (25.32, 82.97), "Srinagar": (34.08, 74.80), "Dhanbad": (23.80, 86.43),
    "Amritsar": (31.63, 74.87), "Prayagraj": (25.44, 81.85), "Ranchi": (23.34, 85.31), "Gwalior": (26.22, 78.18),
    "Jabalpur": (23.18, 79.99), "Coimbatore": (11.02, 76.96), "Vijayawada": (16.51, 80.65), "Jodhpur": (26.24, 73.02),
    "Madurai": (9.93, 78.12), "Raipur": (21.25, 81.63), "Kota": (25.21, 75.86), "Guwahati": (26.14, 91.74),
    "Chandigarh": (30.73, 76.78), "Solapur": (17.66, 75.91), "Hubballi": (15.36, 75.12), "Bareilly": (28.37, 79.43),
    "Visakhapatnam": (17.69, 83.22), "Bhubaneswar": (20.30, 85.82), "Kochi": (9.93, 76.27), "Bikaner": (28.02, 73.31),
    "Jaisalmer": (26.91, 70.91), "Barmer": (25.75, 71.39), "Udaipur": (24.58, 73.71), "Bhuj": (23.24, 69.67),
    "Jamnagar": (22.47, 70.06), "Bhavnagar": (21.77, 72.15), "Gorakhpur": (26.76, 83.37), "Siliguri": (26.73, 88.40),
    "Asansol": (23.67, 86.95), "Korba": (22.36, 82.75), "Singrauli": (24.20, 82.67), "Bilaspur": (22.08, 82.14),
    "Rourkela": (22.26, 84.85), "Sambalpur": (21.47, 83.97), "Chandrapur": (19.96, 79.30), "Warangal": (17.98, 79.60),
    "Aurangabad": (19.88, 75.34), "Kolhapur": (16.70, 74.24), "Belagavi": (15.85, 74.50), "Ballari": (15.14, 76.92),
    "Kurnool": (15.83, 78.04), "Tirupati": (13.63, 79.42), "Nellore": (14.44, 79.99), "Salem": (11.66, 78.15),
    "Tiruchirappalli": (10.79, 78.70), "Mysuru": (12.30, 76.64), "Mangaluru": (12.91, 74.86), "Panaji": (15.49, 73.83),
    "Dehradun": (30.32, 78.03), "Shimla": (31.10, 77.17), "Jammu": (32.73, 74.86), "Leh": (34.15, 77.58),
    "Hisar": (29.15, 75.72), "Bathinda": (30.21, 74.95), "Ganganagar": (29.91, 73.88), "Ajmer": (26.45, 74.64),
    "Jhansi": (25.45, 78.57), "Sagar": (23.84, 78.74), "Rewa": (24.53, 81.30), "Gaya": (24.79, 85.00),
    "Bhagalpur": (25.24, 87.00), "Muzaffarpur": (26.12, 85.39), "Akola": (20.70, 77.00), "Nanded": (19.15, 77.31),
    "Kalaburagi": (17.33, 76.83), "Rajahmundry": (17.00, 81.80), "Berhampur": (19.31, 84.79), "Dibrugarh": (27.47, 94.91),
    "Silchar": (24.83, 92.78), "Agartala": (23.83, 91.29), "Imphal": (24.82, 93.94), "Itanagar": (27.08, 93.61),
    "Karachi (Pakistan)": (24.86, 67.01), "Hyderabad (Pakistan)": (25.40, 68.37), "Sukkur (Pakistan)": (27.71, 68.85),
    "Lahore (Pakistan)": (31.55, 74.34), "Multan (Pakistan)": (30.16, 71.52), "Faisalabad (Pakistan)": (31.45, 73.14),
    "Islamabad (Pakistan)": (33.68, 73.05), "Peshawar (Pakistan)": (34.01, 71.58), "Bahawalpur (Pakistan)": (29.40, 71.68),
    "Quetta (Pakistan)": (30.18, 67.00), "Dera Ghazi Khan (Pakistan)": (30.06, 70.64), "Kabul (Afghanistan)": (34.53, 69.17),
    "Kathmandu (Nepal)": (27.72, 85.32), "Biratnagar (Nepal)": (26.45, 87.27), "Nepalgunj (Nepal)": (28.05, 81.62),
    "Dhaka (Bangladesh)": (23.81, 90.41), "Rajshahi (Bangladesh)": (24.37, 88.60), "Khulna (Bangladesh)": (22.85, 89.54),
    "Chattogram (Bangladesh)": (22.36, 91.78), "Sylhet (Bangladesh)": (24.89, 91.87), "Rangpur (Bangladesh)": (25.74, 89.28),
    "Thimphu (Bhutan)": (27.47, 89.64), "Lhasa (Tibet)": (29.65, 91.14), "Shigatse (Tibet)": (29.27, 88.88),
    "Jaffna (Sri Lanka)": (9.66, 80.02), "Mandalay (Myanmar)": (21.96, 96.09), "Sittwe (Myanmar)": (20.15, 92.90),
    "Monywa (Myanmar)": (22.11, 95.13), "Myitkyina (Myanmar)": (25.38, 97.40), "Magway (Myanmar)": (20.15, 94.93),
}
NAMES = list(CITIES)
XY = np.array(list(CITIES.values()))


def distance_km(lat1, lon1, lat2, lon2):
    a, b, c, d = map(np.radians, (lat1, lon1, lat2, lon2))
    h = np.sin((c - a) / 2) ** 2 + np.cos(a) * np.cos(c) * np.sin((d - b) / 2) ** 2
    return 12742 * np.arcsin(np.sqrt(h))


def describe(lat, lon):
    dist = distance_km(lat, lon, XY[:, 0], XY[:, 1])
    i = int(np.argmin(dist))
    if dist[i] < 12:
        return f"Near {NAMES[i]}"
    east = (lon - XY[i, 1]) * np.cos(np.radians(lat))
    angle = np.degrees(np.arctan2(east, lat - XY[i, 0])) % 360
    way = ["N", "NE", "E", "SE", "S", "SW", "W", "NW"][int((angle + 22.5) // 45) % 8]
    return f"{dist[i]:.0f} km {way} of {NAMES[i]}"
