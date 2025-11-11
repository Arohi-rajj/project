import requests

# Optional: Add your real API keys here
OPENWEATHER_API_KEY = "your_openweather_key"
GOOGLE_MAPS_API_KEY = "your_googlemaps_key"

def get_weather_data(city):
    """Fetch weather data from OpenWeatherMap"""
    try:
        url = f"https://api.openweathermap.org/data/2.5/weather?q={city}&appid={OPENWEATHER_API_KEY}&units=metric"
        r = requests.get(url).json()
        return {
            "temperature": r["main"]["temp"],
            "conditions": r["weather"][0]["description"]
        }
    except:
        # fallback for demo
        return {"temperature": 25, "conditions": "clear"}

def get_route_data(origin, destination):
    """Fetch route distance from Google Maps"""
    try:
        url = (
            f"https://maps.googleapis.com/maps/api/directions/json?"
            f"origin={origin}&destination={destination}&key={GOOGLE_MAPS_API_KEY}"
        )
        r = requests.get(url).json()
        distance_m = r["routes"][0]["legs"][0]["distance"]["value"]
        return {"distance_km": distance_m / 1000}
    except:
        # fallback for demo
        return {"distance_km": 120.0}
