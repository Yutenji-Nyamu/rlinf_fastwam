from urllib.request import urlopen
URL="https://raw.githubusercontent.com/MINT-SJTU/RoboScope-Kit/30158a77ae222701f5c31c327ebdc5085281b6fa/benchmarks/robodojo/patches/control-state.patch"
with urlopen(URL, timeout=30) as response:
    PATCH=response.read().decode()
