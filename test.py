import requests

resp = requests.post("http://127.0.0.1:8000/predict", files={"file": 
                                    open("mnist0.png", "rb")})
print(resp.text)