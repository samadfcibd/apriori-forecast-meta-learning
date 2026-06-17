import requests

url = "API_ENDPOINT_FROM_RAPIDAPI"

headers = {
    "x-rapidapi-key": "YOUR_RAPIDAPI_KEY",
    "x-rapidapi-host": "HOST_SHOWN_BY_RAPIDAPI"
}

response = requests.get(url, headers=headers, timeout=30)
response.raise_for_status()

data = response.json()
print(data)